import numpy as np
import numpy.typing as nptyping
import os
from ..common import atm_physics
from ..common.phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro
from ..common.schmidt_appleman import calculate_critical_temperature

from .aerosol import aerosol
from .grid import grid_obj
from .history import history_data_obj
from .contrail_properties import contrail_init
from .met_arbitrary import met_obj, generate_layer

from warnings import warn
from time import time
import copy

# Use YAML for configuration storage
import ruamel.yaml

# Provide the option to force garbage collection
import gc

try:
    from tqdm import tqdm
except:
    # Implement a simple progress indicator
    from time import time
    class tqdm:
        def __init__(self,total,disable=False,**kwargs):
            self.total = total
            self.progress = 0
            self.update_pcg_freq = 10.0
            self.next_update_pcg = self.update_pcg_freq
            self.verbose = not disable
            # For update
            self.n_last_update = 0
            self.t = time()
        def __enter__(self):
            if self.verbose:
                print('Beginning simulation')
            self.t = time()
            self.n_last_update = 0
            return self
        def update(self,n):
            self.progress += n
            if self.verbose and (100.0*self.progress/self.total) >= self.next_update_pcg:
                self.t_last = self.t
                self.t = time()
                t_per_iter = (self.t - self.t_last)/(self.progress - self.n_last_update)
                self.n_last_update = self.progress
                self.next_update_pcg += self.update_pcg_freq
                print(f' --> {self.progress/self.total:10.2%} complete ({t_per_iter:10.6f} s per iter)')
        def __exit__(self,exception_type,exception_value,exception_traceback):
            if self.verbose:
                print('Simulation complete.')

def read_netcdf(filename,apcemm_shape=True,omega_var='w'):
    import xarray as xr
    from datetime import datetime, timedelta
    with xr.open_dataset(filename) as ds:
        p_met = ds['pressure'].values.astype(np.double) # hPa
        temperature_met = ds['temperature'].values # K
        shear_met = ds['shear'].values # m/s/m
        omega_met = ds[omega_var].values # Pa/s
        rhi_met = ds['relative_humidity_ice'].values / 100.0 # convert % to fraction
        if 'time' in ds.variables:
            if np.issubdtype(ds['time'],np.datetime64):
                t0 = ds['time'][0]
                one_second = np.timedelta64(1,'s')
                t_met = np.array([(x - t0)/one_second for x in ds['time'].values])
            elif isinstance(ds['time'][0],datetime):
                t0 = ds['time'].values[0]
                t_met = np.array([(x - t0).total_seconds() for x in ds['time'].values])
            else:
                t_met = ds['time'].values * 3600.0
                t_met -= t_met[0]
        else:
            if apcemm_shape:
                t_met = np.arange(rhi_met.shape[-1])
            else:
                t_met = np.arange(rhi_met.shape[0])
    
    # Force the first dimension to be time
    if apcemm_shape and temperature_met.ndim > 1:
        temperature_met = np.transpose(temperature_met)
    if apcemm_shape and omega_met.ndim > 1:
        omega_met = np.transpose(omega_met)
    if apcemm_shape and shear_met.ndim > 1:
        shear_met = np.transpose(shear_met)
    if apcemm_shape and rhi_met.ndim > 1:
        rhi_met = np.transpose(rhi_met)
    return t_met, p_met, temperature_met, rhi_met, shear_met, omega_met

# Function description taken from https://stackoverflow.com/a/7205107/2092484
# Careful! This can end up mutating b - use copies
def merge(a: dict, b: dict, path=[], clobber=False):
    # Recursively merge dictionaries
    for key in b:
        if key in a:
            if isinstance(a[key], dict) and isinstance(b[key], dict):
                merge(a[key], b[key], path + [str(key)], clobber)
            elif clobber:
                a[key] = b[key]
            elif a[key] != b[key]:
                raise Exception('Conflict at ' + '.'.join(path + [str(key)]))
        else:
            a[key] = b[key]
    return a

class early_plume_obj():
    def __init__(self, model: str, minimum_particle_ei: float=0.0, check_SAC: bool=True, verbose: bool=False):
        self.model = model.lower()
        self.check_SAC = check_SAC
        self.minimum_particle_ei = minimum_particle_ei
        self.verbose = verbose
    @property
    def name(self):
        return 'early_plume'
    @property
    def config(self):
        '''Returns configuration data necessary to rebuild the object.
        '''
        return {'model': self.model,
                'minimum_particle_ei': self.minimum_particle_ei,
                'check_SAC': self.check_SAC}
    
    def run_EPM(self, initial_particle_ei: float, local_rhi: float, local_temperature: float, efficiency: float, p_flight: float, ei_h2o: float = 1.32,
                LHV: float = 43.2e6):
        '''Calculates the number of surviving ice crystals after the jet phase
        initial_particle_ei -- number of soot particles per kg fuel, #/kg
        local_rhi -- RH with respect to ice, fraction
        local_temperature -- temperature, Kelvin
        efficiency -- aircraft overall efficiency
        p_flight -- pressure at which the flight occurred, hPa
        ei_h2o -- water vapour emissions index, kg H2O/kg fuel
        LHV -- fuel lower heating value, J/kg
        '''
        dT_SAC = self.calc_SAC(local_rhi,local_temperature,efficiency,p_flight,ei_h2o,LHV)
        if self.check_SAC and dT_SAC > 0.0:
            if self.verbose:
                schmidt_appleman_temperature = local_temperature + dT_SAC
                print(f'Schmidt-Appleman criterion not met: ambient temperature > SAC temperature ({local_temperature:.2f} > {schmidt_appleman_temperature:.2f} K)')
            return 0.0
        
        # Override soot EI if too low (optional). Teoh et al. (2022) uses 10^13 particles per kg fuel
        # DOI: 10.1021/acs.est.2c05781
        floored_particle_ei = max(initial_particle_ei,self.minimum_particle_ei)

        # Model the jet phase
        epm_choice = self.model
        if epm_choice == 'brauer_2021':
            # Activation from Bräuer et al. (2021) as implemented in
            # Eq. 2 of Teoh et al. (2022).
            # Bräuer et al. (2021): 10.1029/2020GL092166
            # Teoh et al. (2022)
            activation_fraction = -0.661 * np.exp(dT_SAC) + 1.0
            surviving_particle_ei = activation_fraction * floored_particle_ei
        elif epm_choice == 'fixed':
            # Use the fraction passed in earlier
            surviving_particle_ei = floored_particle_ei
        else:
            raise ValueError('Invalid choice of early plume model.')
        
        return surviving_particle_ei
        
    def calc_SAC(self, local_rhi: float, local_temperature: float, efficiency: float, p_flight: float, ei_h2o: float, LHV: float):
        # Calculate the Schmidt-Appleman temperature as described in Bräuer et al. (2021)
        # DOI: 10.1029/2020GL092166
        local_rhl = local_rhi * atm_physics.p_sat_ice(local_temperature) / atm_physics.p_sat_liq(local_temperature)
        schmidt_appleman_temperature = calculate_critical_temperature(p_flight*100.0,efficiency,local_rhl,ei_h2o,LHV,skip_newton_for_tlm=False)
        return local_temperature - schmidt_appleman_temperature

# CLAMP
# Contrail Layer Approximation using Multi-crystal Parcels
class simulator_obj:
    def __init__(self,grid_opts,met_opts,aerosol_opts,rng_seed=None,dt_default: float=60.0,
                 share_initial_water=True,init_lognormal: bool=True,lognorm_standard_deviation: float=1.5,
                 store_point_timeseries: bool=False, met_type: str='arbitrary', nx_max: int=300,
                 gridded_vars = ['iwc','rhi'],check_rhi=False,segment_length=1000.0,
                 vortex_loss_fraction: float=0.0, early_plume_model: early_plume_obj = None,
                 force_garbage_collection: bool=False, rf_lookup: bool=True, use_petsc: bool=True,
                 advection_method: str='semilag', verbose: bool=False):
        if met_type != 'arbitrary':
            raise ValueError('Met type not recognized')

        # List a stop condition if the simulation is over
        self.stop_condition = None

        if early_plume_model is None:
            early_plume_model = early_plume_obj(model='fixed',minimum_particle_ei=0.0,
                                                check_SAC=False,verbose=verbose)

        # Not actually used (yet), but helpful to have a reference to it
        self.early_plume_model = early_plume_model

        # Did not survive vortex sinking
        if vortex_loss_fraction >= 1.0:
            self.stop_condition = 'vortex_loss_100_percent'
            raise ValueError('Simulator initialized with 100% vortex losses.')

        # Multiple RNGs used. The seed is actually a sequence seed
        if np.issubdtype(np.asarray(rng_seed).dtype,np.integer) or rng_seed is None:
            self.rng_seed = rng_seed
            seed_sequence = np.random.SeedSequence(rng_seed)
            seed_list = seed_sequence.spawn(2)
            self.met_rng = np.random.default_rng(seed_list[0])
            self.aerosol_rng = np.random.default_rng(seed_list[1])
        elif isinstance(rng_seed,np.random.bit_generator.SeedSequence):
            # Undocumented - can pass a seed sequence (we do not know the original seed)
            # For example, pass np.random.SeedSequence(seed) as the rng_seed value.
            self.rng_seed = None
            seed_list = rng_seed.spawn(2)
            self.met_rng = np.random.default_rng(seed_list[0])
            self.aerosol_rng = np.random.default_rng(seed_list[1])
        elif isinstance(rng_seed,np.random.Generator):
            # Undocumented - can pass an rng directly to the simulator
            # Not advisable! Means that met and aerosol both draw from the same RNG
            self.aerosol_rng = rng_seed
            self.met_rng = rng_seed
            self.rng_seed = None
        else:
            raise ValueError(f'Invalid RNG seed {rng_seed} provided.')
        
        # Use PETSc-based solvers if available?
        if use_petsc:
            try:
                from petsc4py import PETSc
            except ImportError:
                warn('PETSc requested but not found - falling back to non-PETSc solver.')
                use_petsc = False
                if advection_method != 'semilag':
                    warn('Advection method reset to semilag for non-PETSc solver.')
                    advection_method = 'semilag'
        self.use_petsc = use_petsc
        self.advection_method = advection_method

        # To allow simulator to be stored and loaded,
        # save one-time configuration variables
        self.share_initial_water = share_initial_water
        # If SD is 1.0, the population is monodisperse
        self.init_lognormal = init_lognormal and (lognorm_standard_deviation > 1.0)
        self.lognorm_standard_deviation = lognorm_standard_deviation
        
        grid = grid_obj(**grid_opts)
        met = met_obj(grid,**met_opts,rng=self.met_rng,
                      use_petsc=self.use_petsc,advection_method=self.advection_method)
        aerosol_pop = aerosol(**aerosol_opts,rng=self.aerosol_rng)
        
        if not self.init_lognormal:
            # Apply vortex losses before equilibrium growth. If
            # a log-normal size distribution is used, the crystal
            # losses are applied there instead
            aerosol_pop.scale_crystal_count(1.0-vortex_loss_fraction)

        # Force all available water to be taken up.
        # Alternatively can request five minutes of growth.
        if share_initial_water:
            aerosol_pop.grow_equilibrium(met)
            #aerosol_pop.grow(met,600.0)
        if self.init_lognormal:
            # Vortex losses are used to truncate the distribution, removing
            # the smallest crystals
            aerosol_pop.init_lognormal(standard_deviation=lognorm_standard_deviation,
                                       vortex_loss_fraction=vortex_loss_fraction)
        
        self.met = met
        self.aerosol = aerosol_pop
        self.t = 0
        self.dt_default = dt_default # seconds
        
        # Next storage time (always store initial conditions)
        self.next_store = 0

        # Keep track of the total run time so far, in seconds
        self.runtime = 0.0
        
        # Storing the output - do not initialize yet
        self.history = None
        # Variables to be stored on the 2D grid
        self.gridded_vars = gridded_vars
        
        # Do we expand the domain to follow RHi loss? This can slow down the code substantially
        self.check_rhi = check_rhi
        
        # Do we use an adaptive grid?
        self.adaptive_grid = nx_max > 0
        self.nx_max = nx_max
        self.allow_shrinking = True
        
        # How long is the segment we are representing, and how quickly is that changing?
        self.segment_length = segment_length # assume 1 km
        self.segment_stretch_rate = 0.0 # meters per second
        
        # Use this during history object initialization
        self.store_point_timeseries = store_point_timeseries

        # Uncodumented option: if set to true, garbage collection is forced at the start of each time step
        self.force_garbage_collection = force_garbage_collection

        # In case we want to save the configuration used to initialize the simulator
        self.initial_config = copy.deepcopy(self.full_config)
        
        # Do we use different buffer region sizes on left and right?
        self.directional_buffering = True

        # Do we use a lookup table for radiative forcing calculations?
        self.rf_lookup = rf_lookup
        if self.rf_lookup:
            from .radiative_forcing import rf_lookup_obj
            self.rf_method = rf_lookup_obj()

        # Keep track of the contrail centroid position. In particular:
        #   centroid_x : x position, meters from the advected [0,0] point
        #   centroid_y : y position, meters from the advected [0,0] point
        #   centroid_p : pressure of the advected centroid point, hPa
        #self.update_centroid()
    
    @property
    def name(self):
        return 'simulator'
    
    @property
    def config(self):
        '''Returns configuration data necessary to rebuild the object.
        '''
        sim_data = {}
        for var in ['rng_seed','share_initial_water','init_lognormal','lognorm_standard_deviation',
                    'dt_default','nx_max','gridded_vars','segment_length','store_point_timeseries',
                    'force_garbage_collection','check_rhi','use_petsc','advection_method']:
            sim_data[var] = getattr(self,var)
        return sim_data
    
    @property
    def full_config(self):
        # Configuration including subcomponents
        config_data = {}
        for component in [self,self.met.grid,self.aerosol,self.history,self.early_plume_model]:
            if component is None:
                continue
            if component.name in config_data.keys():
                merge(config_data[component.name],component.config)
            else:
                config_data[component.name] = component.config
        return config_data

    @staticmethod
    def read_arbitrary_met(met_config):
        # Ensures that the met options dict contains all required data

        # All the variables expected to evolve over time
        var_list_evolving = ['temperature','rhi','shear','omega']

        # All the variables to be assigned
        var_list = ['time','pressure'] + var_list_evolving
        
        # Isolate the sub-dict which contains the arguments to be passed to the met object
        # for initialization
        met_args = met_config['arguments']
        if 'data' not in met_config.keys():
            met_config['data'] = {}
        met_data = met_config['data']

        # Are we reading from file?
        if 'filepath' in met_config and met_config['filepath'] is not None:
            (met_data['time'], met_data['pressure'], met_data['temperature'], 
             met_data['rhi'], met_data['shear'], met_data['omega']) = read_netcdf(met_config['filepath'])
        n_times = np.asarray(met_data['time']).size
        n_levels = np.asarray(met_data['pressure'].size)
        targ_shape = (n_times,n_levels)

        # Allow for no updraft
        if 'omega' not in met_data:
            met_data['omega'] = np.zeros(targ_shape)
        
        # Convert from Pa/s to cm/s (up = positive)
        # dz/dt up = -1 * (dp/dt) / (dp/dz) = -1 * (dp/dt) / (-1 * rho * g) = (dp/dt)/(rho*g)
        # Ideal gas law
        density = np.tile(met_data['pressure'][None,:],(n_times,1)) * 100.0 * molar_mass_air / (R_universal * met_data['temperature'])
        met_data['updraft_cm_s'] = 100.0 * met_data['omega']/(density*g0)

        # Make sure we have all the data we need
        missing_vars = []
        for var in var_list:
            if var not in met_data.keys():
                missing_vars.append(var)
        assert len(missing_vars) == 0, 'Missing required meteorological variable(s): ' + ', '.join(missing_vars)

        # Ensure that the meteorological data is in the form of numpy arrays
        met_data['time'] = np.asarray(met_data['time'])
        met_data['pressure'] = np.asarray(met_data['pressure'])

        # Make sure we have time- and pressure-resolved data for all variables
        misshaped_vars = []
        for var in var_list_evolving:
            met_data[var] = np.asarray(met_data[var])
            if met_data[var].ndim != 2 or met_data[var].shape != targ_shape:
                misshaped_vars.append(var)
        assert len(misshaped_vars) == 0, 'Meteorological variable(s) are incorrectly shaped: ' + ', '.join(misshaped_vars)

        # Assign data used in initializing the met object
        met_args['p_met'] = met_data['pressure']
        met_args['T_met'] = met_data['temperature'][0,:]
        met_args['rhi_met'] = met_data['rhi'][0,:]
        met_args['shear_met'] = met_data['shear'][0,:]

    def store_config(self,filename,clobber=True,from_init=False):
        '''Stores the configuration data of the simulator in a file (created if not found). Arguments:
        filename -- location to store the file (string). A .yaml extension is applied if not given.
        append -- whether to append to the file or start a new one (default: True).
        from_init -- use the configuration which was present at initialization
        '''
        if not filename.endswith('.yaml'):
            savename = filename + '.yaml'
        else:
            savename = filename
        
        yaml = ruamel.yaml.YAML()

        # Load the file if it already exists
        if os.path.isfile(savename):
            if not clobber:
                raise FileExistsError(f'File {savename} already exists.')
            # Appending causes too much confusion
            #with open(savename,'r') as f:
            #    config_data = yaml.load(f)
        
        yaml.default_flow_style = False

        if from_init:
            config_data = copy.deepcopy(self.initial_config)
        else:
            config_data = self.full_config
        
        # YAML dump routine can't handle numpy float64 values
        def convert_floats(d):
            for k, v in d.items():
                if isinstance(v,dict):
                    convert_floats(v)
                elif isinstance(v,np.float64):
                    d[k] = float(v)

        convert_floats(config_data)

        with open(savename,'w+') as f:
            yaml.dump(config_data,f)

    @staticmethod
    def read_config(filenames,allow_incomplete=False,suppress_warnings=True):
        '''Read one or more YAML configuration files into a single dictionary
        '''
        if isinstance(filenames, str):
            filenames = [filenames]

        config = {}

        for filename in filenames:
            if not filename.endswith('.yaml'):
                savename = filename + '.yaml'
            else:
                savename = filename

            yaml = ruamel.yaml.YAML()
            with open(savename,'r') as f:
                config_add = yaml.load(f)
            merge(config,config_add)

        # Check that we have all the major fields
        missing = []
        for field_check in ['flight','simulator','met','early_plume']:
            if field_check not in config.keys():
                missing.append(field_check)
        if len(missing) > 0:
            missing_msg = f'Missing the following field(s) from the configuration file(s): {", ".join(missing):s}'
            if allow_incomplete:
                if not suppress_warnings:
                    warn(missing_msg)
            else:
                raise ValueError(missing_msg)
        return config

    @classmethod
    def init_from_file(cls, filenames, **kwargs):
        '''Initalize a simulation using a simulator configuration stored in a YAML file - or
        multiple files, if desired. If you want to read in the arguments but programmatically
        make modifications before initializing the simulator, use read_config but then make
        edits before calling init_from_config.
        filenames -- path(s) to YAML file(s) containing the configuration data
        '''
        config = cls.read_config(filenames)

        return cls.init_from_config(config, **kwargs)
    
    @classmethod
    def init_from_config(cls, simulator_config: dict | list,
                         r_init: float = 1.0e-9, activation_fraction: float=1.0,
                         x_range=[-1500.0,1500.0], y_range=[-1500.0,200.0],
                         verbose=False):
        '''Initialize a simulation using a simulator configuration dictionary or list of dictionaries.
        simulator_config -- dictionary or list of dictionaries containing the configuration data
        r_init -- initial radius of the crystals, meters
        activation_fraction -- fraction of soot particles that activate into ice crystals
        x_range -- range of the x-axis, meters
        y_range -- range of the y-axis, meters
        verbose -- whether to print out information about the simulation
        '''
        original_rng_seed = None
        if isinstance(simulator_config, list):
            # Extract the original RNG seed before the deepcopy
            for config_add in simulator_config:
                if 'simulator' in config_add.keys() and 'rng_seed' in config_add['simulator'].keys():
                    original_rng_seed = config_add['simulator']['rng_seed']

            # Merge the list of configurations into a single dictionary
            simulator_config_list = copy.deepcopy(simulator_config)
            simulator_config = simulator_config_list[0]
            for config_add in simulator_config_list[1:]:
                merge(simulator_config, config_add)

        elif isinstance(simulator_config, dict):
            # Make a copy so that we do not modify the original (except the RNG!)
            if 'simulator' in simulator_config.keys() and 'rng_seed' in simulator_config['simulator'].keys():
                original_rng_seed = simulator_config['simulator']['rng_seed']
            simulator_config = copy.deepcopy(simulator_config)
        else:
            raise ValueError('Invalid simulator configuration provided. Must be a dictionary or a list of dictionaries.')
        
        # The RNG is special - we need the original element, because the user might pass a seed sequence or RNG directly
        simulator_config['simulator']['rng_seed'] = original_rng_seed

        # Unpack the options
        flight_opts = simulator_config['flight']
        met_opts    = simulator_config['met']['arguments']
        epm_opts    = simulator_config['early_plume']

        p_flight        = flight_opts['p_flight']
        flight_velocity = flight_opts['flight_velocity']
        fuel_rate       = flight_opts['fuel_rate']
        wing_span       = flight_opts['wing_span']
        ei_h2o          = flight_opts['ei_h2o']
        efficiency      = flight_opts['efficiency']

        brunt_vaisala = simulator_config['met']['brunt_vaisala'] if 'brunt_vaisala' in simulator_config['met'] else 0.0115

        # Fuel rate is kg/s
        fuel_water = ei_h2o * fuel_rate / flight_velocity

        # Retrieve local conditions
        convert_from_layer = simulator_config['met']['met_type'] == 'layer'
        if convert_from_layer:
            local_rhi = met_opts['layer_rhi']
            local_temperature = met_opts['reference_temperature']
        else:
            # This loads all the data into the config object
            simulator_obj.read_arbitrary_met(simulator_config['met'])
            # Flip fields so that pressure is INCREASING - otherwise interpolation fails
            local_rhi = np.interp(p_flight,np.flip(met_opts['p_met']),np.flip(met_opts['rhi_met'])) # RHi at emission point
            local_temperature = np.interp(p_flight,np.flip(met_opts['p_met']),np.flip(met_opts['T_met'])) # Temperature at emission point
        
        if convert_from_layer:
            layer_met = simulator_config['met']['arguments']
            lapse_rate = layer_met['lapse_rate']
            p_layer_base = atm_physics.dz_to_p(lapse_rate*1.0e-3,local_temperature,p_flight,-1.0 * layer_met['layer_depth'])
            layer_args = {'p_flight': p_flight,
                          'T_flight': local_temperature,
                          'p_layer_base': p_layer_base,
                          'layer_rhi': local_rhi,
                          'shear': layer_met['shear'] * 1000.0,
                          'lapse_rate': lapse_rate,
                          'subsat_rhi': layer_met['subsat_rhi'],
                          'brunt_vaisala': brunt_vaisala,
                          'updraft_cm_s': layer_met['updraft_cm_s'],
                        }
            old_met = copy.deepcopy(simulator_config['met'])
            simulator_config['met'] = generate_layer(**layer_args)
            met_data = simulator_config['met']['data']
            met_opts = simulator_config['met']['arguments']
            # Assign data used in initializing the met object
            met_opts['p_met'] = met_data['pressure']
            met_opts['T_met'] = met_data['temperature'][0,:]
            met_opts['rhi_met'] = met_data['rhi'][0,:]
            met_opts['shear_met'] = met_data['shear'][0,:]
            # Copy in the old parameters
            for key in ['updraft_cm_s','apply_gravity_waves','gw_mean_fluctuation','latitude','longitude','t_init']:
                if key in old_met['arguments']:
                    met_opts[key] = old_met['arguments'][key]
            simulator_config['met']['brunt_vaisala'] = brunt_vaisala

        # Run the early plume model
        LHV = flight_opts['lower_heating_value'] if 'lower_heating_value' in flight_opts else 43.2e6 # J/kg - default is for kerosene
        epm = early_plume_obj(verbose=verbose,**epm_opts)
        activated_particle_ei = epm.run_EPM(initial_particle_ei=flight_opts['soot_ei'],local_rhi=local_rhi,local_temperature=local_temperature,
                                            efficiency=efficiency,p_flight=p_flight,ei_h2o=ei_h2o,
                                            LHV=LHV)
        
        # Verify that we actually got some activation
        if activated_particle_ei <= 0.0:
            if verbose:
                print('Contrail did not survive jet phase.')
            return None
        elif verbose:
            print(f'Post-jet ice crystal number is {activated_particle_ei/flight_opts["soot_ei"]:.3%} of soot number.')
        
        # Use Lottermoser and Unterstrasser (2025) to determine the contrail dimensions and 
        # vortex sinking crystal losses
        f_survival, contrail_height, contrail_width = contrail_init(wingspan=wing_span, fuel_kg_s=fuel_rate,
                                                                    flight_speed=flight_velocity, temperature=local_temperature,
                                                                    rh_ice=local_rhi*100.0, EI_ice_eff=activated_particle_ei,
                                                                    brunt_vaisala=brunt_vaisala)
        
        n_crystals = activated_particle_ei * fuel_rate / flight_velocity # crystals/m
        if f_survival <= 0.0:
            # Contrail did not survive vortex sinking
            if verbose:
                print('Contrail did not survive vortex sinking.')
            return None
        elif verbose:
            print(f'{f_survival:.3%} of post-jet ice particles survived vortex sinking.')
            print(f'Initial soot EI of {flight_opts["soot_ei"]:.4e} particles per kg')
            print(f' -> Fuel burn of {fuel_rate*1.0e3:.2f} g/s')
            print(f' -> Flight velocity of {flight_velocity:.1f} m/s')
            print(f' --> Fuel rate of {1e3*fuel_rate/flight_velocity:.1f} kg/km')
            print(f' ---> {n_crystals:.4e} crystals per meter')
            print(f' ---> Contrail initial dimensions: {contrail_height:.1f} m x {contrail_width:.1f} m')
            print(f' ---> Contrail initial area: {contrail_height*contrail_width:.1f} m2')
        
        # Add fuel water and recompute r_init
        m_init = ((4.0/3.0) * np.pi * 997.0 * r_init * r_init * r_init) + (fuel_water/n_crystals)
        r_init_modified = np.cbrt(3.0*m_init/(4.0*np.pi*997.0))

        if verbose:
            print(f'Mass of initial contrail crystals: {m_init*n_crystals*1000.0:.3f} g/m --> radius: {r_init_modified*1e6:.3f} µm')

        aerosol_opts = {'r_init': r_init_modified, 'plume_width': contrail_width,
                        'plume_depth': contrail_height, 'n_crystals': n_crystals} | simulator_config['aerosol']
        grid_opts = {'dx': simulator_config['grid']['dx'], 'dy': simulator_config['grid']['dy'],
                     'x_range': x_range, 'y_range': y_range}
        
        instance = cls(grid_opts=grid_opts,aerosol_opts=aerosol_opts,met_type='arbitrary',
                       met_opts=met_opts | {'p_flight': p_flight}, vortex_loss_fraction=1.0-f_survival, **simulator_config['simulator'],
                       early_plume_model = epm)
        return instance
    
    def __repr__(self):
        return str(self.config)

    def advance(self,dt=None,subcycle=True,extension_factor=1.0):
        if self.force_garbage_collection:
            # Warning - incurs overhead! Useful however if on a system where
            # garbage collection is not triggered by OOM events
            gc.collect()
        if dt is None:
            dt = self.dt_default
        if self.aerosol.n_clusters > 0:
            dt_sum = 0.0
            dy = np.min(self.met.grid.dy_vec)
            n_subcycles = 0
            # Need to account for diffusion, if simulated
            if self.aerosol.diffuse_ice:
                diff_v_max = 4.0 * np.sqrt(2.0*self.met.eddy_diffusivity/dt)
            else:
                diff_v_max = 0.0
            while dt_sum < dt and self.aerosol.n_clusters > 0:
                dt_rem = dt - dt_sum
                # Safety valve - avoid tiny steps (also paranoid about
                # some kind of floating point nonsense here)
                if dt_rem < 1.0e-9:
                    break
                
                # Make sure that the aerosols do not transit a full
                # vertical grid layer
                self.aerosol.v = self.aerosol.calc_fall_speed(self.met)
                if subcycle:
                    max_v = np.max(self.aerosol.v)
                    dt_sub = min(dt_rem,dy/max_v)
                else:
                    dt_sub = dt
                
                self.aerosol.settle(self.met,dt_sub,recompute_v=False)
                # What is the furthest that a cluster could advect in one time step?
                #max_displacement = self.met.grid.dx * np.ceil(dt*np.max(np.abs(self.met.wind_sample(self.aerosol.y)))/self.met.grid.dx)
                dx = self.met.grid.dx
                left_displacement = max(5.0*dx,-1.0*dx*np.ceil(dt*(-diff_v_max + np.min(self.met.wind_sample_relative(self.aerosol.y)))/self.met.grid.dx))
                right_displacement = max(5.0*dx,dx*np.ceil(dt*(diff_v_max + np.max(self.met.wind_sample_relative(self.aerosol.y)))/self.met.grid.dx))
                if self.directional_buffering:
                    x_buffer = [left_displacement,right_displacement]
                else:
                    # Old-fashioned version
                    x_buffer = max(5000,np.abs(left_displacement),np.abs(right_displacement))
                # If the wind speed increases monotonically with depth, this can be simplified as follows:
                self.check_grid(x_buffer=x_buffer,extension_factor=extension_factor)
                
                # Force recomputation of triangulation
                self.aerosol.clear()
                self.aerosol.grow(self.met,dt_sub)
                dt_sum += dt_sub
                n_subcycles += 1
            # Horizontal advection (aerosol and water move together)
            # Includes diffusion
            self.aerosol.advect(self.met,dt)

            if np.abs(self.segment_stretch_rate) > 0.0:
                # By what factor has the segment length changed?
                stretch_factor = (self.segment_stretch_rate * dt / self.segment_length) + 1.0
                self.stretch_segment(stretch_factor)
            # Updrafts/subsidence
            if np.abs(self.met.omega) > 0:
                # Get p at aerosol
                p_before = self.met.pressure_sample(self.aerosol.y) * 100.0 # Pa
                delta_p = self.met.omega * dt
                self.met.apply_updraft(dt)
                self.aerosol.y = self.met.pressures_to_altitudes(p_before + delta_p)
            if self.adaptive_grid:
                self.adapt_grid()
            # Update the contrail centroid position
            self.update_centroid()
        self.t += dt

    def run_case(self,*args,**kwargs):
        warn("Use run_evolving or run_fixed instead",DeprecationWarning)
        self.run_fixed(*args,**kwargs)
    
    def run_evolving(self,dt_store: int=300,n_seconds: int=12*3600,verbose: bool=True,
                     t_met=None,rhi_met=None,T_met=None,shear_met=None,updraft_met=None,
                     segment_length=None,**kwargs):
        # It is assumed that the met is provided on a set of n_p fixed pressure levels, and 
        # the initial conditions were supplied at simulator initialization. The number n_p
        # must be constant.
        #   t_met           List or 1-D array of times (in seconds) since simulation start. Dimensions: [t]
        #   rhi_met         2-D array of RHi (fraction). Dimensions: [t x n_p]
        #   T_met           2-D array of temperature (K). Dimensions: [t x n_p]
        #   shear_met       1-D array of shear (m/s/m). Dimensions: [t]
        #   updraft_met     1-D array of updraft values (cm/s). Dimensions: [t]
        #   segment_length  1-D array of segment lengths (m). Dimensions: [t+1]
        # Any fields which are not supplied are simply left at their initial values. If segment stretching
        # is desired, we need the length at the end as well!
        t_start = self.t
        t_end = t_start + n_seconds
        
        if t_met is None:
            self.run_fixed(dt_store=dt_store,n_seconds=n_seconds,verbose=verbose,**kwargs)
            return
        
        prev_met = 0
        n_met = len(t_met)
        # Currently, changes in temperature manifest as a change in the relative
        # humidity at the boundary rather than a change in the grid temperatures.
        evolve_T = T_met is not None
        evolve_rhi = rhi_met is not None
        evolve_shear = shear_met is not None
        evolve_updraft = updraft_met is not None
        evolve_met = evolve_T or evolve_rhi or evolve_shear or evolve_updraft
        evolve_length = segment_length is not None
        
        if evolve_length:
            # Convert from segment lengths to stretch rates
            # This is the rate of change of the segment length
            # in meters per second (the rate at which the end
            # point separation changes)
            t_diff = np.zeros(t_met.size)
            t_diff[:-1] = np.diff(t_met)
            t_diff[-1] = t_end - t_met[-1]
            stretch_m_s = np.diff(segment_length) / t_diff
            #print(stretch_m_s)
        
        def gen_args(i_met):
            met_args = {}
            if evolve_T:
                met_args['T_met'] = T_met[i_met,...]
            if evolve_rhi:
                met_args['rhi_met'] = rhi_met[i_met,...]
            if evolve_shear:
                met_args['shear_met'] = shear_met[i_met]
            if evolve_updraft:
                if updraft_met.ndim > 1:
                    # Use the updraft velocity at the mean crystal altitude
                    y_mean = np.sum(self.aerosol.y * self.aerosol.crystals_per_cluster)/np.sum(self.aerosol.crystals_per_cluster)
                    i_altitude = np.searchsorted(self.met.y_met,y_mean) - 1
                    updraft_cm_s = updraft_met[i_met,i_altitude]
                else:
                    # Only one updraft given for all altitudes
                    updraft_cm_s = updraft_met[i_met]
                met_args['updraft_cm_s'] = updraft_cm_s
            return met_args
        
        # Check which meteorology period we are in
        i_met = prev_met
        while i_met < (n_met-1) and self.t > t_met[i_met+1]:
            i_met += 1
        
        force_update = True
        
        # Run without interpolation (do this externally!)
        with tqdm(total=int(n_seconds),disable=not verbose,unit='sim s') as pbar:
            for i_met in range(prev_met,n_met):
                # Terminate the simulation if complete
                if self.t > 0 and self.aerosol.n_clusters == 0:
                    break
                # Update meteorology
                if force_update or (i_met != prev_met):
                    if evolve_met:
                        self.met.set_profiles(**gen_args(i_met))
                    if evolve_length:
                        self.segment_stretch_rate = stretch_m_s[i_met]
                    prev_met = i_met
                    force_update = False
                # Run to the next met time
                if i_met == (n_met-1):
                    # Assume last condition is held constant until the end of the simulation
                    t_met_end = t_end
                else:
                    t_met_end = t_met[i_met+1]
                dt_section = t_met_end - self.t
                t_before = self.t
                self.run_fixed(dt_store=dt_store,n_seconds=dt_section,verbose=False,pbar=pbar,**kwargs)
                # Allow for the fact that the step may not have completed
                #pbar.update(int(self.t - t_before))
            # Make sure the progress bar shows completion
            pbar.update(int(t_end-self.t))
    
    def run_fixed(self,dt_store: int=300,n_seconds: int=12*3600,verbose: bool=True,max_runtime: float=np.inf,pbar=None):
        # Set up the storage object if it doesn't already exist
        if self.history is None:
            n_store = int(np.ceil(n_seconds/dt_store))
            self.history = history_data_obj(self.aerosol.n_clusters_max,store_point_timeseries=self.store_point_timeseries,
                                            gridded_vars=self.gridded_vars,n_t=n_store+1,rf_method=self.rf_method if self.rf_lookup else None)
            self.history.store(self.t,self.aerosol,self.met,self.segment_length)
            self.next_store += dt_store
        
        if self.aerosol.n_clusters == 0:
            if verbose:
                print('Contrail has evaporated.')
            self.stop_condition = 'all_evaporated'
            return
            
        run_end = n_seconds + self.t
        t_clock_start = time()
        #with tqdm(total=n_seconds,disable=not verbose,unit='sim s') as pbar:
        local_pbar = pbar is None
        if local_pbar:
            pbar = tqdm(total=int(n_seconds),disable=not verbose, unit='sim s')
        while self.t < run_end:
            t_prev = self.t
            self.advance()
            if self.t >= self.next_store:
                self.history.store(self.t,self.aerosol,self.met,self.segment_length)
                self.next_store += dt_store
            self.met.advance(self.t-t_prev)
            pbar.update(int(self.t-t_prev))
            # Check for possible end conditions
            if self.aerosol.n_clusters == 0:
                self.stop_condition = 'all_evaporated'
                break
            if np.max(self.met.relative_humidity_ice) > 1.6:
                if verbose:
                    print('RHi exceeded 160% (approximate homogeneous freezing threshold). Ending simulation.')
                self.stop_condition = 'rhi_exceeded_homogeneous_freezing'
                break
            t_clock = time()
            if (t_clock - t_clock_start) > max_runtime:
                break
        if local_pbar:
            pbar.update(int(run_end-self.t))
            pbar.close()
        
        # Keep track of total runtime
        self.runtime += (time() - t_clock_start)
    
    def stretch_segment(self,stretch_factor):
        # Stretching should manifest as:
        # - Horizontal contraction of the grid and particles
        # - Reduction in particle count (as this is per meter)
        # We assume stretch manifests in a narrowing of the contrail horizontally
        # rather than any change in the vertical extent. This is mostly for
        # convenience; any vertical change would imply work being done by the
        # fluid. As such, to ensure mass continuity the horizontal contraction
        # is just the inverse of the relative change in segment length.
        contraction_factor = 1.0 / stretch_factor
        self.aerosol.crystals_per_cluster *= contraction_factor
        self.aerosol.x *= contraction_factor
        self.met.grid.scale_x(contraction_factor)
        # Update the stored length
        self.segment_length *= stretch_factor
    
    def adapt_grid(self):
        # Degrade grid resolution to keep number of grid cells within
        # a target range
        # Assume for now that we will only deal with horizontal grid
        # resolution changes
        grid = self.met.grid
        n_reduce_x = 1
        while np.ceil(grid.nx/n_reduce_x) > self.nx_max:
            n_reduce_x *= 2
        
        # Skip if nothing needs to be done
        if n_reduce_x == 1:
            return
        
        # Let the meteorology object handle the grid change
        self.met.reduce_x(n_reduce_x)

    def check_grid(self,x_buffer=5.0e3,extension_factor=1,
                   base_buffer=250.0,ceil_buffer=100.0):
        # x_buffer: minimum distance between the grid edge and the contrail
        # extension_factor: multiple on x_buffer for the grid extension
        # For y, we just use the buffer
        if np.ndim(x_buffer) == 0:
            left_buffer = x_buffer
            right_buffer = x_buffer
        else:
            left_buffer, right_buffer = x_buffer
        
        xe = self.met.grid.x_edge
        # Have any aerosol particles reached the edge?
        x = self.aerosol.x
        x_min = np.min(x)
        x_max = np.max(x)
        # In the vertical too..
        ye = self.met.grid.y_edge
        y = self.aerosol.y
        y_min = np.min(y)
        y_max = np.max(y)
        if self.check_rhi:
            # Has any water perturbation reached the edge?
            rhi_delta = (np.sum(np.abs(self.met.h2o_molec_density - self.met.h2o_molec_density_background),axis=0)>1e10).nonzero()[0]
            if len(rhi_delta) > 0:
                rhi_x_max = xe[rhi_delta[-1]+1]
                rhi_x_min = xe[rhi_delta[0]]
                x_max = max(rhi_x_max,x_max)
                x_min = min(rhi_x_min,x_min)
        
        expand_right = x_max >= xe[-1] - right_buffer
        expand_left = x_min <= xe[0] + left_buffer
        expand_ceil = y_max >= ye[-1] - ceil_buffer
        expand_base = y_min <= ye[0] + base_buffer

        allow_shrinking = self.allow_shrinking
        shrink_ceil = allow_shrinking and ((not expand_ceil) and (y_max < ye[-1] - ceil_buffer))
        shrink_right = allow_shrinking and ((not expand_right) and (x_max < xe[-1] - right_buffer))
        shrink_left = allow_shrinking and ((not expand_left) and (x_min > xe[0] + left_buffer))

        expand_any = expand_right or expand_left or expand_ceil or expand_base
        shrink_any = shrink_left or shrink_right or shrink_ceil

        if not (expand_any or shrink_any):
            return
        
        # If we got here, we have some expanding to do!
        # Fortunately there's only one 2D field: water vapour
        # Vertical extension first
        if expand_ceil or expand_base or shrink_ceil:
            h2o_old = self.met.h2o_molec_density.copy()
            y_range = [ye[0],ye[-1]]
            dy = np.mean(np.diff(ye))
            old_ny = self.met.grid.ny
            new_ny = old_ny
            base_offset = 0
            ceil_offset = 0
            ny_copy = old_ny
            if expand_ceil:
                ceil_offset = int(np.ceil(ceil_buffer/dy))
                new_ny += ceil_offset
                y_range[1] += ceil_offset * dy
            elif shrink_ceil:
                new_ny = int(np.ceil((y_max + ceil_buffer - ye[0])/dy))
                y_range[1] = ye[0] + (new_ny*dy)
                ny_copy = new_ny # Don't copy all the old edges
            if expand_base:
                base_offset = int(np.ceil(base_buffer/dy))
                new_ny += base_offset
                y_range[0] -= base_offset * dy
            # Calculate new y-edges
            ye_new = np.zeros(new_ny+1)
            # We don't shrink from the base, so we'll always take data from the bottom-most level
            ye_new[base_offset:(base_offset+ny_copy+1)] = ye.copy()[:(ny_copy+1)]
            for i in range(base_offset):
                ye_new[i] = ye[0] - (base_offset - i)*dy
            for i in range(ceil_offset):
                ye_new[base_offset+ny_copy+1+i] = ye[-1] + (i+1)*dy
            # Midpoints will be overwritten during regeneration
            self.met.grid.update_y(ye_new,force_2d=True)
            self.met.regenerate_profiles()
            # Copy in the old H2O field
            h2o_new = self.met.h2o_molec_density_background.copy()
            # For now, just copy in everything
            #is_old = np.full(h2o_new.shape,False)
            #is_old[base_offset:(base_offset+old_ny),:] = True
            #h2o_new[is_old] = h2o_old.copy()
            h2o_new[base_offset:(base_offset+ny_copy),:] = h2o_old.copy()[:ny_copy]
            self.met.h2o_molec_density = h2o_new
        
        if expand_right or expand_left or shrink_left or shrink_right:
            h2o_old = self.met.h2o_molec_density.copy()
            x_range = [xe[0],xe[-1]]
            # How many more cells would the buffer be?
            # We need this to be an integer so that the old edges align
            dx = self.met.grid.dx
            # For operations on the right
            n_new = int(np.ceil(extension_factor*right_buffer/dx))
            right_buffer_rounded = dx * n_new
            # For operations on the left
            n_new = int(np.ceil(extension_factor*left_buffer/dx))
            left_buffer_rounded = dx * n_new
            old_nx = self.met.grid.nx
            # What columns should they be copied to?
            left_offset_from = 0
            left_offset_to = 0
            nx_copy = old_nx
            if expand_right:
                x_range[1] += right_buffer_rounded
            elif shrink_right:
                x_range[1] = xe[0] + dx*np.ceil((x_max + right_buffer - xe[0])/dx)
                nx_copy = int((x_range[1] - xe[0])/dx)
            if expand_left:
                x_range[0] -= left_buffer_rounded
                left_offset_to = n_new
            elif shrink_left:
                # Copy into a reduced domain
                n_lost = int(np.floor(((x_min - left_buffer) - xe[0])/dx))
                x_range[0] = xe[0] + dx*n_lost
                left_offset_from = n_lost
                nx_copy -= n_lost
            self.met.grid.update_x(x_range,dx,force_2d=True)
            new_nx = self.met.grid.nx
            h2o_new = np.tile(self.met.h2o_1D_initial[:,None],(1,new_nx))
            h2o_new[:,left_offset_to:left_offset_to+nx_copy] = h2o_old.copy()[:,left_offset_from:left_offset_from+nx_copy]
            self.met.h2o_molec_density = h2o_new.copy()
            # Regenerate the "background" H2O field
            self.met.h2o_molec_density_background = np.tile(self.met.h2o_1D_initial[:,None],(1,self.met.grid.nx))
            
        # Reset the advection arrays
        self.met.stored_dt = None
        self.met.reset_rhi()

    def update_centroid(self):
        # Update the contrail centroid position based on the mean cluster positions
        if self.aerosol.n_clusters > 0:
            x_mean = np.sum(self.aerosol.x * self.aerosol.crystals_per_cluster)/np.sum(self.aerosol.crystals_per_cluster)
            y_mean = np.sum(self.aerosol.y * self.aerosol.crystals_per_cluster)/np.sum(self.aerosol.crystals_per_cluster)
            self.centroid_x, self.centroid_y = (x_mean,y_mean)
            self.centroid_p = self.met.pressure_sample(np.asarray([y_mean]))[0]
            self.met.p_reference = self.centroid_p
        else:
            self.centroid_x, self.centroid_y = (np.nan,np.nan)
            self.centroid_p = np.nan

# DEPRECATED (2025-05-20)
def setup_case_layer(p_flight=200.0,shear=2.0e-3,dx=100,dy=10,nx_max=300,layer_depth=1000,rng_seed=None,
                     n_crystal_clusters: int=int(1e3),r_init: float=1.0e-9,
                     time_step: float=300.0, reference_temperature: float=200.0,
                     layer_rhi: float=1.1, subsat_rhi: float=0.4,
                     soot_ei: float=2.8e14, lapse_rate: float=-9.8,
                     share_initial_water: bool=True,
                     init_lognormal=True,
                     lognorm_standard_deviation=1.5,
                     flight_velocity: float=250.0,
                     fuel_rate: float=3.0, updraft_cm_s: float=0.0,
                     sanity_check: bool=True,
                     store_point_timeseries: bool=False,
                     aerosol_extra_opts={},
                     wing_span = 63.0, brunt_vaisala = 0.0115,
                     activation_fraction: float = 1.0, # Fraction of emitted soot which gets activated
                     **kwargs):
    raise ValueError('This routine is no longer suppoted. Use configuration reading instead.')
    x_range = [-1500,1500]
    y_range = [min(-1.2 * layer_depth,-1*(500+layer_depth)),200]
    #y_range = [-1500.0,200.0]
    ei_h2o = 1.25 # kg H2O/kg water
    # Fuel rate is kg/s
    fuel_water = ei_h2o * fuel_rate / flight_velocity
    activated_soot_ei = soot_ei*activation_fraction
    
    if sanity_check and (layer_rhi > 2 or subsat_rhi > 1):
        raise ValueError('Relative humidities must be expressed as fractions, not humidities')
    
    # Use Lottermoser and Unterstrasser (2025) to determine the contrail dimensions and 
    # vortex sinking crystal losses
    f_survival, contrail_height, contrail_width = contrail_init(wingspan=wing_span, fuel_kg_s=fuel_rate,
                                                                flight_speed=flight_velocity, temperature=reference_temperature,
                                                                rh_ice=layer_rhi*100.0, EI_ice_eff=activated_soot_ei,
                                                                brunt_vaisala=brunt_vaisala)
    
    n_crystals = activated_soot_ei * f_survival * fuel_rate / flight_velocity # crystals/m
    n_clusters = int(n_crystal_clusters) # Number of crystal clusters to track

    if n_crystals <= 0.0:
        # Contrail did not survive vortex sinking
        return None

    # Add fuel water and recompute r_init
    m_init = ((4.0/3.0) * np.pi * 997.0 * r_init * r_init * r_init) + (fuel_water/n_crystals)
    r_init_modified = np.cbrt(3.0*m_init/(4.0*np.pi*997.0))

    if sanity_check:
        assert lapse_rate <= 0, f'Positive lapse rate ({lapse_rate} K/km)'
        assert np.abs(lapse_rate) < 50, f'Lapse rate too large ({lapse_rate} K/km)'
    grid_opts = dict(x_range=x_range, dx=dx, y_range=y_range, dy=dy)
    met_opts = dict(p_flight=p_flight,reference_temperature=reference_temperature,lapse_rate=lapse_rate,
                  layer_depth=layer_depth,layer_rhi=layer_rhi,subsat_rhi=subsat_rhi,
                  shear=shear, updraft_cm_s=updraft_cm_s)
    aerosol_opts = dict(n_crystals=n_crystals,plume_width=contrail_width,plume_depth=contrail_height,
                        n_clusters=n_clusters,r_init=r_init_modified,y_boundary=-np.inf) | aerosol_extra_opts
    return simulator_obj(grid_opts,met_opts,aerosol_opts,rng_seed=rng_seed,dt_default=time_step,
                         share_initial_water=share_initial_water,init_lognormal=init_lognormal,
                         lognorm_standard_deviation=lognorm_standard_deviation,nx_max=nx_max,
                         store_point_timeseries=store_point_timeseries,**kwargs)

def setup_case_arbitrary(  p_flight=200.0,dx=100,dy=10,nx_max=300,rng_seed=None,
                           n_crystal_clusters: int=int(1e3),r_init: float=1.0e-9,
                           time_step: float=300.0, soot_ei: float=2.8e14,
                           share_initial_water: bool=True,
                           init_lognormal=True,
                           lognorm_standard_deviation=1.5,
                           flight_velocity: float=250.0,
                           fuel_rate: float=3.0, updraft_cm_s: float=0.0,
                           sanity_check: bool=True,
                           store_point_timeseries: bool=False,
                           p_met: nptyping.ArrayLike = [], # hPa
                           T_met: nptyping.ArrayLike = [], # K
                           rhi_met: nptyping.ArrayLike = [], # fraction
                           shear_met: nptyping.ArrayLike = [],
                           initial_y_depth=2000,
                           aerosol_extra_opts={}, 
                           wing_span = 63.0, brunt_vaisala = 0.0115,
                           activation_fraction: float = 1.0,
                           **kwargs):
    raise ValueError('This routine is no longer suppoted. Use configuration reading instead.')
    x_range = [-1500,1500]
    y_range = [-initial_y_depth,200]
    ei_h2o = 1.25 # kg H2O/kg water
    fuel_water = ei_h2o * fuel_rate / flight_velocity
    activated_soot_ei = soot_ei*activation_fraction
    
    if sanity_check and np.any(rhi_met > 2.0):
        raise ValueError('Relative humidities should be expressed as fractions, not percentages')
    
    # Use Lottermoser and Unterstrasser (2025) to determine the contrail dimensions and 
    # vortex sinking crystal losses
    T_init = np.interp(p_flight,p_met,T_met) # Temperature at emission point
    rhi_emit = np.interp(p_flight,p_met,rhi_met) # RHi at emission point
    f_survival, contrail_height, contrail_width = contrail_init(wingspan=wing_span, fuel_kg_s=fuel_rate,
                                                                flight_speed=flight_velocity, temperature=T_init,
                                                                rh_ice=rhi_emit*100.0, EI_ice_eff=activated_soot_ei,
                                                                brunt_vaisala=brunt_vaisala)
    
    n_crystals = activated_soot_ei * f_survival * fuel_rate / flight_velocity # crystals/m
    n_clusters = int(n_crystal_clusters) # Number of crystal clusters to track

    # Add fuel water and recompute r_init
    m_init = ((4.0/3.0) * np.pi * 997.0 * r_init * r_init * r_init) + (fuel_water/n_crystals)
    r_init_modified = np.cbrt(3.0*m_init/(4.0*np.pi*997.0))

    grid_opts = dict(x_range=x_range, dx=dx, y_range=y_range, dy=dy)
    met_opts = dict(p_flight=p_flight,p_met=p_met,T_met=T_met,rhi_met=rhi_met,
                    shear_met=shear_met,updraft_cm_s=updraft_cm_s)
    aerosol_opts = dict(n_crystals=n_crystals,plume_width=contrail_width,plume_depth=contrail_height,
                        n_clusters=n_clusters,r_init=r_init_modified,y_boundary=-np.inf) | aerosol_extra_opts
    return simulator_obj(grid_opts,met_opts,aerosol_opts,rng_seed=rng_seed,dt_default=time_step,
                         share_initial_water=share_initial_water,init_lognormal=init_lognormal,
                         lognorm_standard_deviation=lognorm_standard_deviation,nx_max=nx_max,
                         store_point_timeseries=store_point_timeseries,met_type='arbitrary',**kwargs)

def setup_case_apcemm(f_apcemm: str, **kwargs):
    # Generates a simulator based on APCEMM input data
    # To then run it:
    # simulator.run_case(n_hours=72,dt_store=300,verbose=True)
    # Merge the dictionaries, priority given to direct arguments
    clamp_opts = {**read_apcemm_file(f_apcemm),**kwargs}
    return setup_case_arbitrary(**clamp_opts)
    
def read_apcemm_file(f_path,run_dir=None):
    # f_path:  filepath of input.yaml for APCEMM
    # run_dir: location from which APCEMM will be run. Default: dirname(f_path)
    if run_dir is None:
        run_dir = os.path.dirname(f_path)
    
    yaml = ruamel.yaml.YAML()
    with open(f_path) as f:
        opts = yaml.load(f)

    # Modify the relevant options
    met_file = os.path.join(run_dir,opts['METEOROLOGY MENU']['METEOROLOGICAL INPUT SUBMENU']['Met input file path (string)'])
    p_emit = opts['PARAMETER MENU']['METEOROLOGICAL PARAMETERS SUBMENU']['Pressure [hPa] (double)'] # hPa
    soot_mass_ei = opts['PARAMETER MENU']['EMISSION INDICES SUBMENU']['Soot [g/kg_fuel] (double)'] # g/kg fuel
    init_radius = opts['PARAMETER MENU']['Soot Radius [m] (double)'] # m
    fuel_flow_rate = opts['PARAMETER MENU']['Total fuel flow [kg/s] (double)'] # kg/s
    flight_speed = opts['PARAMETER MENU']['Flight speed [m/s] (double)'] # m/s
    wing_span = opts['PARAMETER MENU']['Wingspan [m] (double)'] # m
    
    # Not currently used by CLAMP
    #ac_mass = opts['PARAMETER MENU']['Aircraft mass [kg] (double)'] # kg
    #engine_count = opts['PARAMETER MENU']['Num. of engines [2/4] (int)'] # number
    #core_exit_T = opts['PARAMETER MENU']['Core exit temp. [K] (double)'] # K
    #core_exit_area = opts['PARAMETER MENU']['Exit bypass area [m^2] (double)'] # m2
    
    soot_density = 2.0e3 # kg/m3, consistent with APCEMM
    soot_particle_mass = np.power(init_radius,3) * (4.0 * np.pi / 3.0) * soot_density # kg per particle
    soot_num_ei = soot_mass_ei * 1.0e-3 / soot_particle_mass # number emitted per kg fuel
    
    # Extract data from the met file
    t_met, p_met, T_met, rhi_met, shear_met, omega_met = read_netcdf(met_file,apcemm_shape=True)
    
    # For now, met is fixed in CLAMP
    if rhi_met.ndim > 1:
        rhi_met = rhi_met[0,:]
    if T_met.ndim > 1:
        T_met = T_met[0,:]
    if shear_met.ndim > 1:
        shear_met = shear_met[0,:]
    
    T_init = np.interp(p_emit,np.flip(p_met),np.flip(T_met))
    rhi_emit = np.interp(p_emit,np.flip(p_met),np.flip(rhi_met))
    
    #clamp_opts = dict(p_flight=p_emit,r_init=init_radius,soot_ei=soot_num_ei,
    #                  fuel_rate=fuel_flow_rate,flight_velocity=flight_speed,
    #                  p_met=p_met,T_met=T_met,shear_met=shear_met,rhi_met=rhi_met)
    met_args = {'horizontal_eddy_diffusivity': 10.0,
                'latitude': 60.0,
                'apply_gravity_waves': False,
                'gw_mean_fluctuation': 0.1}

    met_opts = {'met_type': 'arbitrary',
                'brunt_vaisala': opts['PARAMETER MENU']['METEOROLOGICAL PARAMETERS SUBMENU']['Brunt-Vaisala Frequency [s^-1] (double)'],
                'arguments': met_args,
                'filepath': met_file,}
    
    # Read in and sanitize data from the met file
    simulator_obj.read_arbitrary_met(met_opts)
    
    flight_opts = {'soot_ei': soot_num_ei,
                   'fuel_rate': fuel_flow_rate,
                   'flight_velocity': flight_speed,
                   'wing_span': wing_span,
                   'p_flight': p_emit,
                   'ei_h2o': 1.25, # kg H2O/kg water,
                   'efficiency': 0.3, # 30% efficiency
                    }
    
    config = {'met': met_opts, 'flight': flight_opts}
    
    return config
