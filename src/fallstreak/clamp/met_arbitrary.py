import numpy as np
from ..common import atm_physics
from ..common.phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro, cp_air
from .grid import grid_obj
from ..common import atmos_isa_mini as isa # International Standard Atmosphere
from datetime import datetime, timedelta
import scipy.stats

try:
    import petsc4py
    from petsc4py import PETSc
    PETSC_AVAILABLE = True
except ImportError:
    PETSC_AVAILABLE = False

# Ratio of heat constants
gamma_dry_air = 1.4
gamma_minus_one_over_gamma = (gamma_dry_air-1.0)/gamma_dry_air

class met_obj:
    # Assume we are being given a vertical profile, with quantities defined at a series of pressures
    def __init__(self,grid: grid_obj,p_flight,p_met,T_met,rhi_met,shear_met=None,wind_met=None,
                 updraft_cm_s=0.0, t_init: datetime=None, horizontal_eddy_diffusivity: float=10.0,
                 latitude: float=60.0, longitude: float=0.0, brunt_vaisala_frequency: float=0.015, apply_gravity_waves: bool=True,
                 gw_std_fluctuation: float=0.1, rng=None, use_petsc: bool=False, advection_method: str='semilag', **kwargs):
        if 'gw_mean_fluctuation' in kwargs:
            raise ValueError(
                "Parameter 'gw_mean_fluctuation' has been replaced by 'gw_std_fluctuation' "
                "(gravity-wave vertical velocity standard deviation sigma_w in m/s; "
                "Laplace scale b = sigma_w / sqrt(2))."
            )
        if kwargs:
            raise TypeError(f"Unexpected keyword argument(s) for met_obj: {', '.join(kwargs.keys())}")
        
        if isinstance(rng,int) or rng is None:
            self.rng = np.random.default_rng(rng)
        else:
            self.rng = rng

        # Offset in Kelvin due to gravity wave-induced motions
        self.T_offset_gravity_waves = 0.0 # KF
        self.T_tendency_gravity_waves = 0.0 # K/s

        # Allocate an altitude to each met data point
        # p_reference is the pressure at the reference point for the contrail.
        # Initially this is just the flight pressure, but synoptic-scale 
        # vertical motions will cause it to move. It can also be updated
        # externally.
        self.p_reference = p_flight # hPa
        self.initial_reference_altitude = isa.pressure_to_altitude([p_flight*100.0])[0]
        self.y_reference = 0.0 # This is always true by definition
        self.eddy_diffusivity = horizontal_eddy_diffusivity # m/s2, for diffusion of water and ice
        
        self.grid = grid
        
        # Set vertical profiles
        self.set_profiles(p_met,T_met,rhi_met,shear_met,wind_met,updraft_cm_s,first_call=True)
        
        if t_init is None:
            t_init = datetime(2019,1,1,0,0,0)
        elif isinstance(t_init,str):
            t_init = datetime.fromisoformat(t_init)
        self.t_init = t_init
        self.t_current = t_init

        # Parameterize the effect of gravity waves?
        # This is implemented as a temperature offset which is only
        # used during the "aerosol growth" step.
        self.apply_gravity_waves = apply_gravity_waves
        self.latitude = latitude
        self.longitude = longitude
        self.brunt_vaisala_frequency = brunt_vaisala_frequency
        self.gw_std_fluctuation = gw_std_fluctuation
        if apply_gravity_waves:
            # Initialize underlying representation
            self.gw_temperature_tendency = 0.0
            # Per Kärcher and Corcos (2025, corrected Apr 2026; Section 3.2.2), the autocorrelation
            # time of gravity wave-induced temperature fluctuations is half the buoyancy period:
            # t_auto = 0.5 * (2*pi / N) = pi / N.
            self.gw_autocorrelation_time = np.pi / brunt_vaisala_frequency
            # The Laplacian (double-sided exponential) distribution is parameterized by its
            # standard deviation sigma_w = gw_std_fluctuation, so the Laplace scale parameter
            # (mean absolute deviation w_bar) is sigma_w / sqrt(2).
            self.gw_laplace_scale = gw_std_fluctuation / np.sqrt(2.0)
            self.gw_forcing_function = self.stochastic_gw_forcing
            if self.gw_laplace_scale > 0.0:
                self.gw_source = lambda: scipy.stats.laplace.rvs(0.0, self.gw_laplace_scale, random_state=self.rng)
            else:
                self.gw_source = lambda: 0.0
            self.fluctuation_magnitude = None
        else:
            self.gw_forcing_function = lambda *args: None
        
        # Initialize the temperature offset
        self.last_gw_update = t_init
        self.last_gw_call = None
        self.last_gw_draw = t_init
        self.gw_forcing_function(t_init)

        self.use_petsc = use_petsc and PETSC_AVAILABLE

        if self.use_petsc:
            x0 = self.grid.x_edge[0]
            y0 = self.grid.y_edge[0]
            x_scale = 8  # 60*8=480 cells (more conservative)
            y_scale = 2  # 170*2=340 cells
            # Diagnostic
            print(f"Initializing 2D advection-diffusion solver with eddy diffusivity {self.eddy_diffusivity} m2/s")
            print(f"Grid size: {self.grid.nx} x {self.grid.ny}, with max size {self.grid.nx * x_scale} x {self.grid.ny * y_scale}")
            print(f"Grid resolution: {self.grid.dx} m x {self.grid.dy} m")
            from ..advect2d.petsc_2d_split_solver import SplitAdvectionDiffusion2D as ADSolver  # type: ignore
            adsolver = ADSolver(
                nx=grid.nx,
                ny=grid.ny,
                nx_max=grid.nx * x_scale,
                ny_max=grid.ny * y_scale,
                Lx=grid.nx * grid.dx,
                Ly=grid.ny * grid.dy,
                Dx=self.eddy_diffusivity,
                Dy=0.0, # No vertical diffusion
                u_face=np.zeros((grid.nx * x_scale + 1,grid.ny * y_scale)),
                v_face=np.zeros((grid.nx * x_scale,grid.ny * y_scale + 1)),
                bc_value=0.0,
                x0=x0,
                y0=y0,
                advection_method=advection_method,
                y_edges=self.grid.y_edge.copy()  # Pass non-uniform vertical grid
            )

            self.advect_diff_solver = adsolver
            # Keep track of time spent in advection
            self.t_advection = 0.0
            # Get full y-coordinate data so that we can determine the boundary conditions from the met
            y_mid_full = adsolver.y_centers_full
            # The quantity to be advected is the mixing ratio of water vapour
            p_at_y = self.y_to_pressure(y_mid_full) * 100.0 # Pa
            T_at_y = self.y_to_temperature(y_mid_full, include_gw_offset=False)
            p_sat_ice_at_y = atm_physics.p_sat_ice(T_at_y) # Pa
            rhi_at_y = np.interp(y_mid_full, self.y_boundary, self.rhi_boundary)
            p_h2o_Pa = p_sat_ice_at_y * rhi_at_y
            h2o_vmr_full = (p_h2o_Pa / p_at_y) # mol/mol
            adsolver.update_boundary_condition(h2o_vmr_full)
            h2o_vmr_active = h2o_vmr_full[adsolver.j_offset:adsolver.j_offset+adsolver.ny_active]
            adsolver.set_initial_condition(h2o_vmr_active[None,:] * np.ones((adsolver.nx_active,1)))
        else:
            self.advect_diff_solver = None

    @property
    def latitude(self):
        return self.__latitude

    @latitude.setter
    def latitude(self, val):
        # Expects latitude to be in degrees
        self.__latitude = val
        # f = |2 * Omega * sin(latitude)| (magnitude used for low-frequency GW damping)
        # Omega = 7.2921e-5 rad/s
        self.coriolis_frequency = 2.0 * 7.2921e-5 * np.abs(np.sin(np.radians(val)))

    @property
    def name(self):
        # Used for storage of configuration data
        return 'met'
    
    @property
    def config(self):
        # Met object is not designed to be stored, other than indicating what
        # flavour of object it is.
        config = {'met_type': 'arbitrary'}
        return config
    
    def y_to_temperature(self,y,include_gw_offset=False):
        # If the entire domain has travelled upwards by (say) 100 m, and we are using
        # the approach where temperature is fixed with altitude relative to the emission
        # point but changed by adiabatic compression, we need to keep track of this offset.
        # This takes two parts:
        # 1. We remove the vertical travel distance. This gives us the original altitude relative to the emission point.
        # 2. We add the temperature offset due to vertical advection.
        # The adjustment for gravity waves should be included when (eg) modifying growth rates of ice crystals, but not
        # when calculating state variables like density and viscosity. This is because we haven't included treatment
        # to deal with the relationship between GW-induced temperature changes and pressure.
        if include_gw_offset:
            return np.interp(y,self.y_boundary,self.T_boundary + self.T_offset_gravity_waves)
        else:
            return np.interp(y,self.y_boundary,self.T_boundary)

    def stochastic_gw_forcing(self, t: datetime):
        # Kärcher and Podglajen (2019) stochastic representation
        # https://doi.org/10.1029/2019JD030680
        if self.last_gw_call is None:
            # First call! Draw an initial value
            self.draw_stochastic_gw_forcing(t)
            self.last_gw_call = t
        
        dt_gw = timedelta(seconds=self.gw_autocorrelation_time)
        while self.last_gw_call < t:
            # Advance to:
            # --> Next time we need to re-draw the stochastic forcing (last_gw_update + dt_gw)
            # --> End of the requested time interval (t)
            if (self.last_gw_update + dt_gw) < t:
                # Advance to the end of the autocorrelation interval, then draw a 
                # new value of the stochastic forcing
                t_target = self.last_gw_update + dt_gw
                new_draw = True
            else:
                # Just advance to the target time directly
                t_target = t
                new_draw = False
            dt_sub = (t_target - self.last_gw_call).total_seconds()
            self.T_offset_gravity_waves += self.T_tendency_gravity_waves * dt_sub
            self.last_gw_call = t_target
            if new_draw:
                self.draw_stochastic_gw_forcing(t_target)

    def draw_stochastic_gw_forcing(self, t: datetime):
        self.fluctuation_magnitude = self.gw_source()
        gamma_dry = g0 / cp_air # Dry adiabatic lapse rate, K/m (~9.77e-3 K/m)
        self.T_tendency_gravity_waves = -1.0 * ((self.coriolis_frequency * self.T_offset_gravity_waves + gamma_dry * self.fluctuation_magnitude)/
                                                (1.0 + self.coriolis_frequency*self.gw_autocorrelation_time))
        self.last_gw_update = t

    def update_time(self,dt: float):
        self.t_current += timedelta(seconds=dt)
    
    def advance(self,dt: float):
        self.update_time(dt)
        self.gw_forcing_function(self.t_current)

    def set_profiles(self,p_met=None,T_met=None,rhi_met=None,shear_met=None,
                     wind_met=None,updraft_cm_s=0.0,first_call=False,met_temperature_override=False):
        # Set vertical profiles for meteorological data - the boundary condition
        
        # New T or RHi vectors need to be interpreted, as the vertical temperature profile
        # is fixed after model initialization (see notes below). Changes in temperature after
        # that point will only affect how the meteorological boundary conition RHi is
        # interpreted.
        new_T = T_met is not None
        new_rhi = rhi_met is not None
        
        # Updating the pressures on which met data are interpreted is theoretically fine, but for
        # now we want to avoid this - it will cause all sorts of headaches when considering how
        # temperature and RHi are considered.
        new_p = p_met is not None
        assert not (new_p and (not first_call)), 'Met pressure vector must not change after model initialization'
        
        # Shear and updraft are more straightforward.
        update_shear = (wind_met is not None) or (shear_met is not None)
        update_updraft = updraft_cm_s is not None
        
        if first_call and not (new_p and new_T and new_rhi and update_shear):
            raise ValueError('Insufficient information to initialize simulation. Please provide full meteorological data (minimum: p, T, RHi, shear).')
        elif not (new_p or new_T or new_rhi or update_shear or update_updraft):
            return
        
        # Met data altitudes change if either pressure or temperature are updated, in theory
        # In practice we only allow pressure and temperature to be set at initialization
        # (except for the effect of changing temperature on boundary RHi)
        update_z = first_call
        
        if new_p and first_call:
            self.p_met = p_met # hPa
            self.p_boundary = p_met.copy()
        else:
            # Pressure levels on which met is defined must remain the same throughout the simulation
            p_met = self.p_met
        
        # The temperature profile can only be set at 
        # simulation start. After initialization, it
        # is assumed that temperature is fixed.
        if new_T and (first_call or met_temperature_override):
            self.T_met = T_met # K
            self.T_boundary = T_met.copy()
        
        if (first_call and rhi_met is not None) or new_rhi:
            # We always use the RHi at the boundary. This is a little unintuitive; you would
            # expect that we would use specific humidity as the boundary condition, since
            # this is the conserved quantity. However, in reality both temperature (heat) and
            # water vapour should be conserved. This would result in the RHi being preserved
            # as air advects across the domain. Since we can't actually advect the temperature
            # profile (it's fixed after initialization), we instead treat the RHi as the boundary
            # condition since this has the desired effect - ensuring that crystals which settle
            # into new air encounter the right relative humidity.
            self.rhi_met = rhi_met
            self.__q_met = None # Reset cached specific humidity
            self.rhi_boundary = rhi_met.copy()
        
        # Estimate the altitude of each pressure mid-point in the met data
        if update_z:
            self.estimate_met_data_altitudes(first_run=first_call, update_lapse=first_call)
            self.y_boundary = self.y_met.copy()
        
        # Set the wind velocities according to the meteorology
        if update_shear or update_z:
            n_met = p_met.size
            if wind_met is None:
                assert shear_met is not None, 'Either shear or wind must be provided'
                # If this is a constant shear field, that's straight-forward
                if np.isscalar(shear_met):
                    self.wind_edge_met = self.y_edge_met * shear_met
                else:
                    assert shear_met.size == n_met, 'Must have one shear value per altitude'
                    delta_wind = shear_met * np.diff(self.y_edge_met)
                    self.wind_edge_met = np.zeros(n_met+1)
                    self.wind_edge_met[1:] = np.cumsum(delta_wind)
            else:
                # Simple interpolation is fine
                self.wind_edge_met = np.interp(self.y_edge_met,self.y_met,wind_met)

            # Make it so that wind velocities are zero at the emission (reference) altitude
            self.wind_edge_met -= self.y_to_wind(0)
        
        # Calculate properties on the model grid now that the meteorology has been updated
        if update_updraft:
            self.updraft_cm_s = updraft_cm_s
        
        self.regenerate_profiles(update_p=first_call,update_T=first_call,update_rhi=(new_T or new_rhi or first_call))

        if first_call:
            self.h2o_molec_density = self.h2o_molec_density_background.copy()
        self.reset_rhi()
    
    def regenerate_profiles(self,update_p=True,update_T=True,update_rhi=True):
        # Recalculate the vertical profiles
        # Assume that at this point y-edge is set
        if update_p or update_T:
            self.set_pressures() # creates self.p_edge in hPa
            self.set_temperatures()
            self.set_densities() # creates air mass and number densities per grid cell in kg/m3 and molec/cm3 respectively
            self.grid.y_mid = self.p_to_y(self.p_mid * 1.0e2)

            # Get the water vapor saturation pressure in each grid cell
            self.p_sat_ice = atm_physics.p_sat_ice(self.T_mean) # Pa
        
        if update_rhi or update_p or update_T:
            # Store a copy of the vertical profile so that we can expand the grid
            # without recalculating everything
            new_h2o_1D = self.h2o_1D_initial.copy()
            self.h2o_1D = new_h2o_1D
            self.h2o_molec_density_background = np.tile(new_h2o_1D[:,None],
                                                        (1,self.grid.nx))
        
        # Convert from cm/s (updraft) to Pa/s
        self.omega = self.updraft_to_omega(self.updraft_cm_s)
        #print(f'Pressure velocity: {self.omega*36.0:.6f} hPa/hr for updraft of {self.updraft_cm_s:.2f} cm/s')
    
    @property
    def h2o_1D_initial(self):
        # Uses the initial data to calculate H2O as a function of altitude, no matter
        # how much the previously-simulated contrail has moved
        rhi_profile = np.interp(self.grid.y_mid,self.y_boundary,self.rhi_boundary)
        p_h2o_Pa = self.p_sat_ice * rhi_profile
        return self.air_molec_density*p_h2o_Pa/(self.p_mid * 100.0)
    
    @staticmethod
    def oneshot_pressures_to_altitudes(p_met, p_reference, T_met, p_edge_met=None, lapse_met=None):
        altitude_emit = isa.pressure_to_altitude([p_reference])[0] # m, from ISA only
        n_met = p_met.size

        assert (p_reference < p_met[0] and p_reference > p_met[-1]), f'Reference pressure {p_reference:10.3f} Pa not found within met data range of {p_met[0]:10.3f} to {p_met[-1]:10.3f}'

        # Only update pressures on first run
        if p_edge_met is None:
            assert np.all(np.diff(p_met) < 0), 'Pressures must decrease monotonically in met data'
            # Don't allow the target pressure to be in the extrapolated region above and below..
            p_edge_met = np.zeros(n_met + 1)
            
            # Set edge pressures as mean values, and extrapolate to +/- dp/2
            p_edge_met[1:-1] = (p_met[:-1] + p_met[1:])/2.0
            p_edge_met[0]  = p_edge_met[ 1] - (p_edge_met[ 1]-p_met[0])
            p_edge_met[-1] = max(0,p_edge_met[-2] + (p_met[-1]-p_edge_met[-2]))
            p_edge_met_hPa = p_edge_met / 100.0 # hPa
        
        if lapse_met is None:
            # Estimate the altitudes (really the delta from the emission altitude) at the edges in the met data
            # Use the approach taken in APCEMM: https://github.com/sdeastham/APCEMM/blob/main/Code.v05-00/src/Core/Meteorology.cpp
            const_factor = (R_universal/molar_mass_air)/g0
            
            # lapse_met is the lapse rate between mid-points. First is below the first mid-point,
            # last is above the last mid-point - hence we need N+2
            lapse_met = np.zeros(n_met+2)
            for i in range(n_met-1):
                T0 = T_met[i]
                T1 = T_met[i+1]
                dT = T1 - T0
                if np.abs(dT) > 1.0e-10:
                    temperature_factor = dT/np.log(T1/T0)
                else:
                    temperature_factor = T0
                # Difference in altitude between met mid-points
                dy = np.log(p_met[i]/p_met[i+1]) * const_factor * temperature_factor
                lapse_met[i+1] = dT/dy
            
            # Extrapolate above and below
            lapse_met[0] = lapse_met[1]
            lapse_met[-1] = lapse_met[-2]
        
        lower_edge = 0.0
        y_offset = 0.0
        y_emit_found = False
        p_ceil = p_edge_met[0]
        y_met = np.zeros(n_met)
        y_edge_met = np.zeros(n_met+1)
        y_edge_met[0] = lower_edge
        
        for i in range(n_met):
            p_base = p_ceil
            p_ceil = p_edge_met[i+1]
            p_mid = p_met[i]
            T_mid = T_met[i]
            # For each cell, we need to use two lapse rates: below 
            # and above the cell mid-point
            lapse_lower = lapse_met[i]
            lapse_upper = lapse_met[i+1]
            dy_lower = atm_physics.hydrostatic_delta_z(lapse_lower,T_mid,p_mid,p_base)
            dy_upper = -1.0*atm_physics.hydrostatic_delta_z(lapse_upper,T_mid,p_mid,p_ceil)
            y_met[i] = lower_edge + dy_lower
            if (not y_emit_found) and (p_base >= p_reference) and (p_ceil < p_reference):
                if p_reference > p_mid:
                    y_offset = lower_edge + atm_physics.hydrostatic_delta_z(lapse_lower,T_mid,p_mid,p_reference)
                else:
                    y_offset = lower_edge + dy_lower - atm_physics.hydrostatic_delta_z(lapse_upper,T_mid,p_mid,p_reference)
                y_emit_found = True
            lower_edge += (dy_lower + dy_upper)
            y_edge_met[i+1] = lower_edge
        # Subtract the distance from the lower edge of the met to the emission point
        y_met[:] -= y_offset
        y_edge_met[:] -= y_offset        
        altitude_met = y_met + altitude_emit # m from "surface"
        altitude_edge_met = y_edge_met + altitude_emit # m from "surface"

        # lapse_met is K/m
        return p_edge_met_hPa, y_met, y_edge_met, altitude_met, altitude_edge_met, lapse_met

    def estimate_met_data_altitudes(self, first_run=True, update_lapse=True):
        # This is strictly calculating the altitude of each met data point relative to the reference altitude.
        p_met = self.p_met * 100.0 # Need Pa
        T_met = self.T_met # K
        p_reference = self.p_reference * 100.0 # Need Pa
        altitude_emit = isa.pressure_to_altitude([p_reference])[0] # m, from ISA only
        n_met = p_met.size

        assert (p_reference < p_met[0] and p_reference > p_met[-1]), f'Reference pressure {p_reference:10.3f} Pa not found within met data range of {p_met[0]:10.3f} to {p_met[-1]:10.3f}'

        # Only update pressures on first run
        if first_run:
            assert np.all(np.diff(p_met) < 0), 'Pressures must decrease monotonically in met data'
            # Don't allow the target pressure to be in the extrapolated region above and below..
            p_edge_met = np.zeros(n_met + 1)
            
            # Set edge pressures as mean values, and extrapolate to +/- dp/2
            p_edge_met[1:-1] = (p_met[:-1] + p_met[1:])/2.0
            p_edge_met[0]  = p_edge_met[ 1] - (p_edge_met[ 1]-p_met[0])
            p_edge_met[-1] = max(0,p_edge_met[-2] + (p_met[-1]-p_edge_met[-2]))
            self.p_edge_met = p_edge_met / 100.0 # hPa
        else:
            p_edge_met = self.p_edge_met * 100.0 # Pa
        
        if update_lapse:
            # Estimate the altitudes (really the delta from the emission altitude) at the edges in the met data
            # Use the approach taken in APCEMM: https://github.com/sdeastham/APCEMM/blob/main/Code.v05-00/src/Core/Meteorology.cpp
            const_factor = (R_universal/molar_mass_air)/g0
            
            # lapse_met is the lapse rate between mid-points. First is below the first mid-point,
            # last is above the last mid-point - hence we need N+2
            lapse_met = np.zeros(n_met+2)
            for i in range(n_met-1):
                T0 = T_met[i]
                T1 = T_met[i+1]
                dT = T1 - T0
                if np.abs(dT) > 1.0e-10:
                    temperature_factor = dT/np.log(T1/T0)
                else:
                    temperature_factor = T0
                # Difference in altitude between met mid-points
                dy = np.log(p_met[i]/p_met[i+1]) * const_factor * temperature_factor
                lapse_met[i+1] = dT/dy
            
            # Extrapolate above and below
            lapse_met[0] = lapse_met[1]
            lapse_met[-1] = lapse_met[-2]
        else:
            # This could actually be updated, but generally assume it isn't
            lapse_met = self.lapse_met
        
        lower_edge = 0.0
        y_offset = 0.0
        y_emit_found = False
        p_ceil = p_edge_met[0]
        y_met = np.zeros(n_met)
        y_edge_met = np.zeros(n_met+1)
        y_edge_met[0] = lower_edge
        
        for i in range(n_met):
            p_base = p_ceil
            p_ceil = p_edge_met[i+1]
            p_mid = p_met[i]
            T_mid = T_met[i]
            # For each cell, we need to use two lapse rates: below 
            # and above the cell mid-point
            lapse_lower = lapse_met[i]
            lapse_upper = lapse_met[i+1]
            dy_lower = atm_physics.hydrostatic_delta_z(lapse_lower,T_mid,p_mid,p_base)
            dy_upper = -1.0*atm_physics.hydrostatic_delta_z(lapse_upper,T_mid,p_mid,p_ceil)
            y_met[i] = lower_edge + dy_lower
            if (not y_emit_found) and (p_base >= p_reference) and (p_ceil < p_reference):
                if p_reference > p_mid:
                    y_offset = lower_edge + atm_physics.hydrostatic_delta_z(lapse_lower,T_mid,p_mid,p_reference)
                else:
                    y_offset = lower_edge + dy_lower - atm_physics.hydrostatic_delta_z(lapse_upper,T_mid,p_mid,p_reference)
                y_emit_found = True
            lower_edge += (dy_lower + dy_upper)
            y_edge_met[i+1] = lower_edge
        # Subtract the distance from the lower edge of the met to the emission point
        y_met[:] -= y_offset
        y_edge_met[:] -= y_offset
        
        # Store the results
        self.y_met = y_met # m from reference point
        self.y_edge_met = y_edge_met # m from reference point
        self.altitude_met = y_met + altitude_emit # m from "surface"
        self.altitude_edge_met = y_edge_met + altitude_emit # m from "surface"
        self.lapse_met = lapse_met # K/m
    
    def reset_rhi(self):
        self.__rhi = None

    @property
    def q_met(self):
        if self.__q_met is None:
            self.__q_met = self.rhi_met * (atm_physics.p_sat_ice(self.T_met) / self.p_met)
        return self.__q_met
    
    @property
    def altitude_mid(self):
        return self.grid.y_mid + self.initial_reference_altitude + self.y_met_reference

    def apply_updraft(self,dt):
        # Apply the updraft as a change in temperature and pressure on the existing grid
        old_molec_density = self.air_molec_density_2D.copy()
        # Total pressure change in Pa
        dp = self.omega * dt
        dp_hPa = dp * 0.01
        self.p_edge += dp_hPa
        self.p_mid += dp_hPa

        # Vertical motions do not change the relative spacing of the grid, so
        # we don't need to modify y_mid or y_edge. However, it does change
        # where the meteorological data is located relative to the grid.
        p_met_before = self.p_boundary.copy()
        self.p_boundary += dp_hPa
        self.p_reference += dp_hPa
        # Calculate the effect of adiabatic compression/expansion on temperature
        self.T_boundary *= (np.power(1.0 + (dp_hPa/p_met_before),gamma_minus_one_over_gamma))

        # Re-determine the altitudes of the met data points
        self.estimate_met_data_altitudes(first_run=False, update_lapse=False)

        # We don't change y_boundary, because the distance of the boundary conditions
        # from the reference point remains the same. However the temperature and
        # RHi at the boundary will change due to adiabatic compression/expansion.
        
        # Now figure out how much temperature change is expected due to that vertical travel
        self.set_temperatures()
        self.set_densities()
        # We maintain the specific humidity of the met data as the air advects
        self.rhi_boundary = self.q_met * (self.p_boundary / atm_physics.p_sat_ice(self.T_boundary))
        self.p_sat_ice = atm_physics.p_sat_ice(self.T_mean) # Pa
        self.h2o_1D = self.h2o_1D * (self.air_molec_density / old_molec_density[:,0])
        self.h2o_molec_density_background = np.tile(self.h2o_1D[:,None],(1,self.grid.nx))
        # VMR should be conserved
        molec_density_ratio = self.air_molec_density_2D/old_molec_density
        self.h2o_molec_density *= molec_density_ratio
        # Force recomputation of RHi on next request
        self.reset_rhi()

    def set_temperatures(self):
        # T_mid is the temperature at the cell (pressure) mid-points
        # T_mean is the mass-weighted mean temperature in each cell
        # In practice these are nearly identical. For now, we treat
        # them as actually identical.
        self.T_mid = self.y_to_temperature(self.grid.y_mid,include_gw_offset=False)
        self.T_mean = self.T_mid
    
    # Initialization functions
    def set_pressures(self):
        # p_edge will be in hPa
        self.p_edge = self.y_to_pressure(self.grid.y_edge)
        self.p_mid = (self.p_edge[1:] + self.p_edge[:-1])/2.0
        
    def set_densities(self):
        # No need to use temperature data
        self.air_mass_density = np.zeros(self.grid.shape) # kg/m3
        # Include conversion of pressures from hPa to Pa
        self.air_mass_density = 100.0 * (self.p_edge[:-1] - self.p_edge[1:])/(
            self.grid.dy_vec * g0)
        self.air_molec_density = (self.air_mass_density / molar_mass_air) * avogadro * 1.0e-6 # molec/cm3
    
    def p_to_y(self,p, extrapolate: bool=False):
        # Expects pressure to be in Pa. Returns distance in meters from y=0
        y_met = self.y_met
        p_met = self.p_met * 100.0
        T_met = self.T_met
        #y_edge_met = self.y_edge_met # Not needed
        p_edge_met = self.p_edge_met * 100.0
        lapse_met = self.lapse_met
        
        sort_order = np.argsort(p)[::-1] # Order to sort from max to min
        y_out = np.zeros(p.size)
        i_out = 0
        i_met = 0
        p_base = p_edge_met[0]
        p_ceil = p_edge_met[1]

        for i_out in range(y_out.size):
            p_targ = p[sort_order[i_out]]
            # Find which met data point contains the target pressure
            # This will extrapolate above and below the met data as needed
            while p_targ < p_ceil and i_met < (p_met.size - 1):
                i_met += 1
                p_ceil = p_edge_met[i_met+1]
            if (not extrapolate) and (i_met == p_met.size - 1 and p_targ < p_ceil):
                raise ValueError(f'Target pressure {p_targ:10.3f} Pa outside of met data range of {p_met[-1]:10.3f} to {p_met[0]:10.3f} Pa')
            p_mid = p_met[i_met]
            T_mid = T_met[i_met]

            # dz is the distance DOWN from the reference point
            if p_targ > p_mid:
                # We are in the lower half
                lapse = lapse_met[i_met]
            else:
                # We are in the upper half
                lapse = lapse_met[i_met+1]
            dz = atm_physics.hydrostatic_delta_z(lapse,T_mid,p_mid,p_targ)
            y = y_met[i_met] - dz
            y_out[sort_order[i_out]] = y
        return y_out

    # Sanity checks
    def check_altitudes(self):
        # Test to verify that the altitudes transform correctly back to pressures
        return self.p_to_y(self.p_edge * 100.0)
    
    # Ways to get properties at given altitudes
    # y_to_pressure == altitudes_to_pressures
    # Must return hPa
    def y_to_pressure(self,y):
        y_met = self.y_met
        p_met = self.p_met
        T_met = self.T_met
        lapse_met = self.lapse_met
        
        # Basic logic: for a fixed lapse rate, you can use the hydrostatic assumption
        # with ideal gas laws to calculate the pressure difference between point A
        # (the met data point beneath the target) and point B (the location being
        # requested). Need to also handle cases where lapse goes to zero. In this
        # case we are explicitly assuming a constant lapse rate between each pair of
        # met data mid-points, so we index off that.
        # Find which met data point is immediately below the target points.
        # searchsorted will return the index for insertion, so we subtract 1
        i_met = np.searchsorted(y_met,y) - 1
        p_vec = p_met[i_met]
        T_vec = T_met[i_met]
        lapse = lapse_met[i_met+1] # First value is BELOW the first met point
        y_vec = y_met[i_met]
        # Use exclusively vectorised calculations
        # Much faster than if/else for everything
        y_delta = y - y_vec
        # Where y is close to a y edge, just return that. The other calculations
        # all scale off p in any case so this is a good starting point
        p_out = p_vec.copy()
        is_close = np.abs(y_delta) < 1.0e-6
        # Where lapse rate is almost zero, need to use limiting form of pressure calculation
        zero_lapse = np.logical_and(np.logical_not(is_close),np.abs(lapse) < 1.0e-10)
        # Elsewhere use the full form
        other = np.logical_not(np.logical_or(zero_lapse,is_close))
        p_out[zero_lapse] *= np.exp(-1.0 * g0 * molar_mass_air * y_delta[zero_lapse] / (R_universal * T_vec[zero_lapse]))
        T_other = T_vec[other]
        lapse_other = lapse[other]
        p_out[other] *= np.power(T_other/(T_other+lapse_other*y_delta[other]),g0*molar_mass_air/(R_universal*lapse_other))
        return p_out

    def y_to_temperature_from_met(self,y):
        # Temperature as a function of altitude
        # We are internally assuming constant lapse rate between mid-points
        # of the met data, so we need to interpolate against altitude
        return np.interp(y,self.y_met,self.T_met)
    
    def y_to_density(self,y,T=None,p=None):
        if T is None:
            T = self.y_to_temperature(y,include_gw_offset=False)
        if p is None:
            p = self.y_to_pressure(y)*100.0 # hPa -> Pa
        return p*molar_mass_air/(R_universal*T)
    
    def y_to_viscosity(self,y,T=None):
        if T is None:
            T = self.y_to_temperature(y,include_gw_offset=False)
        return atm_physics.estimate_dynamic_viscosity(T)

    def y_to_wind(self,y):
        return np.interp(y,self.y_edge_met,self.wind_edge_met)
    
    @property
    def y_met_reference(self):
        # Altitude of the reference pressure level in the coordinate system of the meteorological data
        return self.p_to_y(np.array([self.p_reference * 100.0]))[0]

    def y_to_wind_relative(self,y):
        return self.y_to_wind(y) - self.y_to_wind(self.y_met_reference)
    
    @property
    def air_molec_density_2D(self):
        return np.tile(self.air_molec_density[:,None],(1,self.grid.nx))
    
    @property
    def p_mid_2D(self):
        # Returns hPa
        return np.tile(self.p_mid[:,None],(1,self.grid.nx))
    
    @property
    def relative_humidity_ice(self):
        # Returns RHi as a fraction
        if self.__rhi is None:
            p_h2o = (self.h2o_molec_density / self.air_molec_density_2D) * self.p_mid_2D * 100.0 # Pa
            self.__rhi = p_h2o / np.tile(self.p_sat_ice[:,None],(1,self.grid.nx))
        return self.__rhi
    
    @property
    def h2o_mass(self):
        # Returns kg/cell
        # molec/cm3 -> molec/m3 -> molec -> mol -> kg
        return (self.h2o_molec_density * 1e6 * self.grid.area / avogadro) * molar_mass_water
    
    @property
    def available_water_mass(self):
        # Return the mass of water available in each grid cell (i.e. the supersaturation)
        # Returns kg/cell
        rhi = self.relative_humidity_ice
        return (rhi - 1.0) * self.h2o_mass / rhi
    
    @property
    def T_reference(self):
        # The temperature at the altitude corresponding to the emissions but advected vertically
        return self.y_to_temperature(0,include_gw_offset=False)

    def updraft_to_omega(self,updraft_cm_s):
        # Convert an updraft (in cm/s) at the reference
        # pressure into a pressure velocity (in Pa/s)
        # dp/dt = dp/dz * dz/dt = -rho * g * dz/dt
        rho = 100.0 * self.p_reference * molar_mass_air / (R_universal * self.T_reference)
        return -1.0 * rho * g0 * (0.01 * updraft_cm_s) # Convert to m/s, then Pa/s

    def advect_h2o(self,dt,apply_diffusion=True):
        if PETSC_AVAILABLE and self.advect_diff_solver is not None:
            # Use the PETSc-based solver
            adsolver = self.advect_diff_solver
            # Check if the grid has changed size
            if adsolver.ny_active != self.grid.ny or adsolver.nx_active != self.grid.nx or \
               adsolver.x0 != self.grid.x_edge[0] or adsolver.y0 != self.grid.y_edge[0] or \
               adsolver.x1 != self.grid.x_edge[-1] or adsolver.y1 != self.grid.y_edge[-1]: # type: ignore
                x0 = self.grid.x_edge[0]
                y0 = self.grid.y_edge[0]
                x1 = self.grid.x_edge[-1]
                y1 = self.grid.y_edge[-1]
                # Pass exact grid dimensions to ensure consistency
                # Also pass y_edges for non-uniform grid support (after updrafts)
                domain_valid = adsolver.extend_to_domain(
                    [x0, x1], [y0, y1],
                    nx_target=self.grid.nx,
                    ny_target=self.grid.ny,
                    y_edges=self.grid.y_edge.copy()
                )
                if not domain_valid:
                    print('WARNING: Advection-diffusion solver encountered issue during domain extension')
                    # Solver will auto-reinitialize if needed, so this shouldn't fail
            # Update the boundary condition
            # Need to interpolate BC to the full y-grid (ny_max points)
            y_full = adsolver.y_centers_full
            rhi_profile_full = np.interp(y_full, self.y_boundary, self.rhi_boundary)
            T_full = self.y_to_temperature(y_full)
            p_sat_ice_full = atm_physics.p_sat_ice(T_full)  # Pa
            p_mid_full = np.interp(y_full, self.grid.y_mid, self.p_mid)  # hPa
            air_molec_density_full = np.interp(y_full, self.grid.y_mid, self.air_molec_density)
            p_h2o_Pa_full = p_sat_ice_full * rhi_profile_full
            h2o_molec_density_bc = air_molec_density_full * p_h2o_Pa_full / (p_mid_full * 100.0)
            h2o_vmr_bc = h2o_molec_density_bc / air_molec_density_full
            adsolver.update_boundary_condition(h2o_vmr_bc)
            # Update values in active region (other processes modify H2O between advection steps)
            # Use update_active_region to preserve mass that has diffused outside the active region
            total_water_before = np.sum(self.h2o_molec_density * self.grid.area) # molec per unit length
            adsolver.update_active_region((self.h2o_molec_density / self.air_molec_density_2D).T)
            # Set the velocity field
            wind_speed = self.y_to_wind_relative(adsolver.y_centers_full)
            adsolver.update_velocity(u_face = wind_speed[None,:] * np.ones((adsolver.nx_max+1,1)))
            # Diagnose CFL number
            u_max = np.max(np.abs(wind_speed))
            dx = self.grid.dx
            cfl = u_max * dt / dx
            #print(f'PETSc advection: u_max={u_max:.2f} m/s, dx={dx:.1f}m, dt={dt:.1f}s → CFL={cfl:.3f}')
            # Update the diffusivities
            adsolver.Dx = self.eddy_diffusivity
            adsolver.Dy = 0.0 # No vertical diffusion
            # Use adaptive time-stepping with relaxed tolerances and smaller initial dt
            dt_init = min(dt, 1.0)  # Start with max 1 second timestep
            _, h2o_vmr_new = adsolver.solve(
                t0=0, tf=dt, dt=dt_init, 
                adaptive=True, rtol=1e-2, atol=1e-5,
                dt_min=0.01, dt_max=dt
            )
            self.h2o_molec_density = h2o_vmr_new.T * self.air_molec_density_2D
            # Check mass conservation accounting for boundary fluxes
            total_water_after = np.sum(self.h2o_molec_density * self.grid.area) # molec per unit length
            
            # Get boundary flux from solver (mass that flowed in/out through Dirichlet BCs)
            # We need to convert from VMR units to molecular density units
            # The solver tracks boundary flux in VMR*cell units, convert to molec/length
            boundary_flux_vmr = adsolver.last_boundary_flux  # VMR integrated over cells
            # Estimate average air density for conversion (use mean of active region)
            avg_air_density = np.mean(self.air_molec_density_2D)
            # Cell volume per unit length: dx * dy
            dx_solver = self.grid.dx
            dy_solver = self.grid.dy 
            cell_area = dx_solver * dy_solver
            boundary_flux_molec = boundary_flux_vmr * avg_air_density * cell_area
            
            # Mass difference accounting for boundary flux. This is tricky, because we don't
            # have a good way of knowing what the "correct" mass change should be due to
            # boundary fluxes. Keep in mind that we do allow loss/gain of water vapour
            # through the boundaries. For now, we just check internal mass conservation.
            enforce_mass_cons = False
            if enforce_mass_cons:
                mass_diff = total_water_after - total_water_before
                mass_diff_excluding_bc = mass_diff - boundary_flux_molec
                
                if np.abs(mass_diff_excluding_bc) > 1.0e-4 * total_water_before:
                    print(f'WARNING: PETSc advection-diffusion solver did not conserve mass!')
                    print(f'  Total Δmass={mass_diff:.3e} molec/length ({mass_diff/total_water_before*100:.3f}%)')
                    print(f'  Boundary flux={boundary_flux_molec:.3e} molec/length ({boundary_flux_molec/total_water_before*100:.3f}%)')
                    print(f'  Internal Δmass={mass_diff_excluding_bc:.3e} molec/length ({mass_diff_excluding_bc/total_water_before*100:.3f}%)')
                    raise ValueError('PETSc advection-diffusion solver did not conserve mass')
                elif np.abs(mass_diff_excluding_bc) > 1.0e-6 * total_water_before:
                    # Informational warning for small deviations
                    print(f'INFO: Small mass conservation deviation: Δmass={mass_diff:.3e} molec per unit length ({mass_diff/total_water_before*100:.4f}%)')
                    if abs(boundary_flux_molec) > 1.0e-6 * total_water_before:
                        print(f'      (Boundary flux: {boundary_flux_molec:.3e}, {boundary_flux_molec/total_water_before*100:.4f}%)')
            # Force recomputation of RHi on next request
            self.reset_rhi()
            return
        #wind_speed = self.shear * self.grid.y_mid
        wind_speed = self.y_to_wind_relative(self.grid.y_mid)
        dx = self.grid.dx        
        nx = self.grid.nx
        # How many cells are traversed in a single step?
        total_travel = wind_speed * dt / dx
        # fix rounds towards zero regardless of sign
        n_offset = np.fix(total_travel).astype(int)
        # What's the remainder?
        x_frac = total_travel - n_offset
        if apply_diffusion:
            expanded = np.zeros(nx+2)
            beta_param = self.eddy_diffusivity * dt / (dx*dx)
            n_diffusion_substeps = 1
            if beta_param >= 0.5:
                n_diffusion_substeps = int(np.ceil(beta_param / 0.5))
                beta_param /= n_diffusion_substeps
            #assert beta_param < 0.5, f'Diffusion not numerically stable (K*dt/(dx*dx) = {beta:0.3f} >= 0.5). Increase dx or decrease dt.'
        h2o_bc = self.h2o_1D_initial
        for i_y in range(self.grid.ny):
            local_bc = h2o_bc[i_y]
            old_h2o = self.h2o_molec_density[i_y,:]
            new_h2o = np.zeros(nx)
            n = n_offset[i_y]
            x_rem = x_frac[i_y]
            flip_adv = total_travel[i_y] < 0
            # To handle negatives, flip the input
            if flip_adv:
                old_h2o = np.flip(old_h2o)
                n *= -1
                x_rem *= -1
            # Bulk advection
            # Apply boundary condition
            chi_imn = np.roll(old_h2o,n)
            chi_imnp1 = np.roll(old_h2o,n+1)
            chi_imn[:n] = local_bc
            chi_imnp1[:(n+1)] = local_bc
            new_h2o = chi_imn * (1.0 - x_rem) + chi_imnp1 * x_rem
            if apply_diffusion:
                for i_substep in range(n_diffusion_substeps):
                    # Set boundary condition at the edges
                    expanded[0]  = local_bc
                    expanded[-1] = local_bc
                    expanded[1:-1] = new_h2o
                    # Use FCTS scheme
                    new_h2o += beta_param * (expanded[:-2] + expanded[2:] - 2.0 * new_h2o)
            if flip_adv:
                self.h2o_molec_density[i_y,:] = np.flip(new_h2o).copy()
            else:
                self.h2o_molec_density[i_y,:] = new_h2o.copy()
        # Force recomputation of RHi on next request
        self.reset_rhi()

    def reduce_x(self, n_reduce_x: int):
        # Unlikely that we have a power-of-two number of cells
        grid = self.grid
        nx_old = grid.nx
        dx_old = grid.dx
        dx_new = dx_old * n_reduce_x
        nx_new = int(np.ceil(nx_old/n_reduce_x))
        
        # Pad the array
        h2o_old = np.zeros((grid.ny,nx_new*n_reduce_x))
        h2o_old[:,:nx_old] = self.h2o_molec_density.copy()
        for ix in range(nx_old,nx_new*n_reduce_x):
            h2o_old[:,ix] = self.h2o_1D_initial[:]
        # Take the average of every n_reduce_x columns
        h2o_new = np.mean(h2o_old.reshape(grid.ny,nx_new,n_reduce_x),axis=-1)
        
        # Now assign and update the grid
        x_range = [grid.x_edge[0],dx_new*nx_new+grid.x_edge[0]]
        self.grid.update_x(x_range,dx_new,force_2d=True)
        self.h2o_molec_density_background = np.tile(self.h2o_1D_initial[:,None],
                                                         (1,grid.nx))
        self.h2o_molec_density = h2o_new

        if PETSC_AVAILABLE and self.advect_diff_solver is not None:
            # Update the advection-diffusion solver to match the new CLAMP grid
            # Convert h2o to VMR and pass to solver
            h2o_vmr_coarse = (self.h2o_molec_density / self.air_molec_density_2D).T
            self.advect_diff_solver.degrade_x_resolution(n_reduce_x, u_coarse=h2o_vmr_coarse)
            
            # Also update the solver's domain to match CLAMP's new extent
            self.advect_diff_solver.Lx = grid.dx * grid.nx
            self.advect_diff_solver.x0 = grid.x_edge[0]
            self.advect_diff_solver.x1 = grid.x_edge[-1]
            self.advect_diff_solver._update_grid_spacing()

        # Reset the advection arrays
        self.stored_dt = None
        self.reset_rhi()

def generate_layer(p_flight: float, T_flight: float, p_layer_base: float, layer_rhi: float,shear: float,
                   p_limits=None,lapse_rate:float=-9.8+0.667*2.5,
                   subsat_rhi:float=0.4,dt_met:float=3600.0,brunt_vaisala:float=0.0115,
                   n_met:int=100,n_hours:int=24,rhi_fade_time:float=np.inf,
                   updraft_cm_s:float=0.0,updraft_halt_time:float=np.inf,
                   updraft_halt_abs_dT:float=np.inf,p_layer_ceil:float=0.0,
                   transition_depth=0.0):
    '''Generate a representation of a single-layer ISSR.
    p_flight: pressure at flight altitude, hPa
    T_flight: temperature at flight altitude, K
    p_layer_base -- pressure of the transition below the layer from supersaturated to subsaturated, hPa
    layer_rhi -- relative humidity w.r.t. ice within the layer initially, fraction
    shear -- vertical wind shear throughout the domain, m/s/km
    p_limits -- upper and lower pressure boundaries, hPa [default calculated from given data]
    lapse_rate -- temperature change with altitude, K/km
    subsat_rhi -- relative humidity w.r.t. ice outside the layer, fraction [default 0.4]
    dt_met -- time step between met data samples, seconds [default 3600.0]
    brunt_vaisala -- Brunt-Väisälä frequency, s-1 [default 0.0115]
    n_met -- number of points to interpolate the met to [default 100]
    n_hours -- number of hours of data to calculate [default 24]
    fade_time -- number of hours before RHi in layer falls to 1.0 [default infinite - no fade]
    updraft_cm_s -- updraft speed, cm/s [default 0.0]
    updraft_halt_time -- time at which to halt the updraft, seconds [default infinite - persists forever]
    updraft_halt_abs_dT -- maximum absolute temperature change before halting the updraft, K [default infinite - no halt]
    p_layer_ceil -- pressure of the transition above the layer, hPa [default is 0, i.e. no upper transition]
    transition_depth -- depth of the transition from subsaturated to supersaturated, m [default 0, i.e. step change]
    '''
    # Make sure the pressure limits capture the flight and the layer base
    p_base = max([p_limits[0] if p_limits is not None else 0.0,p_layer_base * 1.2,p_flight * 1.2])
    p_ceil = min([p_limits[1] if p_limits is not None else np.inf,p_layer_ceil * 0.5 if p_layer_ceil > 0.0 else np.inf,p_flight * 0.5])

    t_met = np.arange(0,n_hours*3600.0 + 1.0e-6,dt_met)
    n_times = t_met.size
    #print(f'Generating layer met data from {p_ceil:.2f} hPa to {p_base:.2f} hPa over {n_times} time steps')
    p_met = np.flip(np.logspace(np.log10(p_ceil),np.log10(p_base),n_met))
    y_met = -1.0 * atm_physics.hydrostatic_delta_z(lapse_rate/1000.0,T_flight,p_flight*100.0,p_met*100.0)
    y_base = -1.0 * atm_physics.hydrostatic_delta_z(lapse_rate/1000.0,T_flight,p_flight*100.0,p_layer_base*100.0)
    rhi_weights = np.zeros_like(y_met)
    T_met = np.zeros((n_times,n_met)) # Placeholder
    pressure_velocity = np.zeros((n_times,n_met)) # Placeholder
    updraft_cm_s_vec = np.zeros(n_times)
    rhi_met = np.zeros((n_times,n_met)) + subsat_rhi
    #in_layer = np.logical_and(p_met > p_layer_ceil,p_met < p_layer_base)
    # Avoid divide by zero
    if np.abs(transition_depth) < 1.0e-6:
        transition_depth = 1.0e-6
    rhi_weights = np.clip((y_met - y_base + transition_depth) / transition_depth, 0.0, 1.0)
    updraft_dT = 0.0
    T_flight_new = T_flight
    p_flight_new = p_flight
    for i_time in range(n_times):
        if not np.isinf(rhi_fade_time):
            current_layer_rhi = max(subsat_rhi,layer_rhi + (1.0 - layer_rhi) * t_met[i_time] / (3600.0*rhi_fade_time))
        else:
            current_layer_rhi = layer_rhi
        rhi_met[i_time,:] += (current_layer_rhi-subsat_rhi) * rhi_weights
        T_met[i_time,:] = T_flight + y_met * (lapse_rate/1000.0)
        # How much has the temperature changed at the reference pressure level due to the updraft?
        updraft_dT = T_flight_new - T_flight
        # Convert m/s to Pa/s using ideal gas law and hydrostatic relation
        if t_met[i_time] < updraft_halt_time and np.abs(updraft_dT) < updraft_halt_abs_dT:
            updraft_cm_s_vec[i_time] = updraft_cm_s
            density = (p_met * 100.0) * molar_mass_air / (R_universal * T_met[i_time,...])
            pressure_velocity[i_time,:] = (updraft_cm_s * 1.0e-2) * density * g0 # Convert cm/s to m/s, then to Pa/s
            p_flight_new += pressure_velocity[i_time,0] * dt_met * 0.01 # Convert to hPa
            # Adiabatic temperature change with compression/expansion: T2 = T1 * (p2/p1)^(R/cp) = T1 * (p2/p1)^((gamma-1)/gamma))
            T_flight_new = T_flight * np.power(p_flight_new/p_flight, gamma_minus_one_over_gamma)
    
    # Convert m/s/km to m/s/m
    shear_met = np.zeros((n_times,n_met)) + shear * 1.0e-3

    met = {}
    met['met_type'] = 'arbitrary'
    met['arguments'] = {'horizontal_eddy_diffusivity': 10.0}
    met['data'] = {'time': t_met, 'pressure': p_met, 'temperature': T_met, 'rhi': rhi_met, 'shear': shear_met, 'omega': pressure_velocity, 'updraft_cm_s': updraft_cm_s_vec}
    met['brunt_vaisala'] = brunt_vaisala
    return met
