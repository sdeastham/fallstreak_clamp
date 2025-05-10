import numpy as np
import os
import scipy.sparse
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro
from clamp.grid import grid_obj
from datetime import datetime, timedelta

class met_obj:
    # MET ASSUMPTION: Constant lapse rate, constant shear, RHi profile...
    def __init__(self,grid: grid_obj,reference_temperature,lapse_rate,layer_depth,layer_rhi,subsat_rhi,p_flight,shear,updraft_cm_s=0.0,t_init: datetime=None,horizontal_eddy_diffusivity: float=10.0):
        # Fixed layer assumption
        self.T_ref = reference_temperature # K
        self.p_ref = p_flight # hPa
        self.grid = grid
        
        # Initialise all met data
        self.set_profiles(lapse_rate,layer_depth,layer_rhi,subsat_rhi,p_flight,shear,updraft_cm_s,first_call=True)
        self.eddy_diffusivity = horizontal_eddy_diffusivity # m/s2, horizontal only
        
        # Don't care about the time
        if t_init is None:
            t_init = datetime(2019,1,1,0,0,0)
        self.t_init = t_init
        self.t_current = t_init
    
    @property
    def name(self):
        return 'met'
    
    @property
    def config(self):
        '''Returns configuration data necessary to rebuild the object.
        '''
        # Met object is not designed to be stored, other than indicating what
        # flavour of object it is.
        config = {'met_type': 'layer'}
        return config
    
    def update_time(self,dt_seconds: float):
        self.t_current += timedelta(seconds=dt_seconds)
    
    def set_profiles(self,lapse,layer_depth,layer_rhi,subsat_rhi,p_ref,shear,updraft_cm_s=0.0,first_call=False):
        # Lapse rate and RHi profiles can only be set on the first call. More complex scenarios should
        # use met_arbitrary
        if first_call:
            self.lapse_m = lapse * 1.0e-3 # K/m, positive = up (i.e. this should be negative in most cases)
            self.layer_depth = layer_depth # m
            self.layer_rhi = layer_rhi # fraction
            self.subsat_rhi = subsat_rhi # fraction
        self.shear = shear # m/s/m
        self.updraft_cm_s = updraft_cm_s
        self.regenerate_profiles()
        
        if first_call:
            self.h2o_molec_density = self.h2o_molec_density_background.copy()
            self.reset_rhi()
    
    def regenerate_profiles(self):
        # Recalculate the vertical profiles for a new y-grid
        # Assume that at this point y-edge is set
        self.set_pressures() # creates self.p_edge in hPa
        self.set_temperatures()
        self.set_densities() # creates air mass and number densities per grid cell in kg/m3 and molec/cm3 respectively
        self.grid.y_mid = self.pressures_to_altitudes(self.p_mid * 1.0e2)

        # Get the water vapor saturation pressure in each grid cell
        self.p_sat_ice = atm_physics.p_sat_ice(self.T_mean) # Pa
        
        # Store a copy of the vertical profile so that we can expand the grid
        # without recalculating everything
        new_h2o_1D = self.h2o_1D_initial.copy()
        self.h2o_1D = new_h2o_1D
        self.h2o_molec_density_background = np.tile(new_h2o_1D[:,None],
                                                    (1,self.grid.nx))
        
        # Convert from cm/s (updraft) to Pa/s
        # Need reference pressure and temperature to have been set
        self.omega = self.updraft_to_omega(self.updraft_cm_s)
    
    @property
    def h2o_1D_initial(self):
        # Uses the initial layer definition to calculate water vapor as a function of altitude, no matter
        # how much the previously-simulated contrail has moved
        rhi_profile = np.where(self.grid.y_mid>(-1.0*self.layer_depth),self.layer_rhi,self.subsat_rhi)
        p_h2o_Pa = self.p_sat_ice * rhi_profile
        return self.air_molec_density*p_h2o_Pa/(self.p_mid * 100.0)
    
    def reset_rhi(self):
        self.__rhi = None

    def apply_updraft(self,dt):
        # For now, we assume that when the updraft velocity is
        # applied the temperature is changed according to the lapse
        # rate. This is not the only option - we could also
        # assume the updraft manifests as an adiabatic expansion
        # of the air.
        old_molec_density = self.air_molec_density_2D.copy()
        # Total pressure change in Pa
        dp = self.omega * dt
        self.p_edge += dp * 0.01
        self.p_mid += dp * 0.01
        y_edge = self.pressures_to_altitudes(self.p_edge*100.0)
        y_mid = self.pressures_to_altitudes(self.p_mid*100.0)
        self.grid.update_y(y_edge,y_mid)
        self.set_temperatures()
        self.set_densities()
        self.p_sat_ice = atm_physics.p_sat_ice(self.T_mean) # Pa
        self.h2o_1D = self.h2o_1D * (self.air_molec_density / old_molec_density[:,0])
        self.h2o_molec_density_background = np.tile(self.h2o_1D[:,None],(1,self.grid.nx))
        # VMR should be conserved
        molec_density_ratio = self.air_molec_density_2D/old_molec_density
        self.h2o_molec_density *= molec_density_ratio
        # Force recomputation of RHi on next request
        self.reset_rhi()

    # MET ASSUMPTION: Constant lapse rate
    def set_temperatures(self):
        # T_mid is the temperature at the cell (pressure) mid-points
        # T_mean is the mass-weighted mean temperature in each cell
        # In practice these are nearly identical
        self.T_mid = self.grid.y_mid * self.lapse_m + self.T_ref
        p_edge_Pa = self.p_edge * 1.0e2
        p_ref_Pa = self.p_ref * 1.0e2
        power = -1.0 * R_universal * self.lapse_m / (molar_mass_air * g0)
        dp = np.diff(p_edge_Pa) * -1.0
        denom = 1.0 + power
        p_ratio_a = p_edge_Pa[:-1]/p_ref_Pa
        p_ratio_b = p_edge_Pa[1:]/p_ref_Pa
        bracket = (p_edge_Pa[:-1] * np.power(p_ratio_a,power) - 
                   p_edge_Pa[1:] * np.power(p_ratio_b,power))/denom
        self.T_mean = (self.T_ref/dp) * bracket
    
    # Initialization functions
    def set_pressures(self):
        # Whatever p_ref is, that's at y = 0
        # Since we are simulating a constant lapse rate, we can get the
        # pressure of each altitude edge from the hydrostatic relation
        # p_edge will be in hPa
        self.p_edge = self.pressure_sample(self.grid.y_edge)
        self.p_mid = (self.p_edge[1:] + self.p_edge[:-1])/2.0
        
    def set_densities(self):
        # Again, we can use the hydrostatic equation
        self.air_mass_density = np.zeros(self.grid.shape) # kg/m3
        # Include conversion of pressures from hPa to Pa
        self.air_mass_density = 100.0 * (self.p_edge[:-1] - self.p_edge[1:])/(
            self.grid.dy_vec * g0)
        self.air_molec_density = (self.air_mass_density / molar_mass_air) * avogadro * 1.0e-6 # molec/cm3
    
    def pressures_to_altitudes(self,p):
        # Expects pressure to be in Pa
        return -1.0 * atm_physics.hydrostatic_delta_z(self.lapse_m,self.T_ref,self.p_ref*100.0,p)
        #return (self.T_ref/self.lapse_m) * (np.power(
        #        p/(100.0*self.p_ref),-1.0*R_universal*self.lapse_m/
        #        (molar_mass_air * g0)) - 1)

    # Sanity checks
    def check_altitudes(self):
        # Test to verify that the altitudes transform correctly back to pressures
        return self.pressures_to_altitudes(self.p_edge * 100.0)
    
    # Ways to get properties at given altitudes    
    def pressure_sample(self,y):
        # Returns pressures in hPa
        # Where lapse rate is almost zero, need to use limiting form of pressure calculation
        if np.abs(self.lapse_m) < 1.0e-10:
            return self.p_ref * np.exp(-1.0 * g0 * molar_mass_air * y / (R_universal * self.T_ref))
        else:
            return self.p_ref * np.power(1.0 + (self.lapse_m * y / self.T_ref),
                                         -1.0 * molar_mass_air * g0 /
                                         (R_universal * self.lapse_m))

    def temperature_sample(self,y):
        # Temperature as a function of altitude
        return self.T_ref + (self.lapse_m * y)
    
    def density_sample(self,y,T=None,p=None):
        if T is None:
            T = self.temperature_sample(y)
        if p is None:
            p = self.pressure_sample(y) * 100.0
        return p*molar_mass_air/(R_universal*T)
    
    def viscosity_sample(self,y,T=None):
        if T is None:
            T = self.temperature_sample(y)
        return atm_physics.estimate_dynamic_viscosity(T)

    # MET ASSUMPTION: Constant shear
    def wind_sample(self,y):
        return y * self.shear
    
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
    
    def updraft_to_omega(self,updraft_cm_s):
        # Convert an updraft (in cm/s) at the reference
        # pressure into a pressure velocity (in Pa/s)
        # dp/dt = dp/dz * dz/dt = -rho * g * dz/dt
        rho = 100.0 * self.p_ref * molar_mass_air / (R_universal * self.T_ref)
        return -1.0 * rho * g0 * (0.01 * updraft_cm_s) # Convert to m/s

    def advect_h2o(self,dt,apply_diffusion=True):
        # Eddy diffusivity is in m2/s
        wind_speed = self.wind_sample(self.grid.y_mid)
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
        for i_y in range(self.grid.ny):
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
            chi_imn[:n] = old_h2o[0]
            chi_imnp1[:(n+1)] = old_h2o[0]            
            new_h2o = chi_imn * (1.0 - x_rem) + chi_imnp1 * x_rem
            if apply_diffusion:
                for i_substep in range(n_diffusion_substeps):
                    # Set boundary condition at the edges
                    expanded[0]  = old_h2o[0]
                    expanded[-1] = old_h2o[-1]
                    expanded[1:-1] = new_h2o
                    # Use FCTS scheme
                    new_h2o += beta_param * (expanded[:-2] + expanded[2:] - 2.0 * new_h2o)
            if flip_adv:
                self.h2o_molec_density[i_y,:] = np.flip(new_h2o).copy()
            else:
                self.h2o_molec_density[i_y,:] = new_h2o.copy()
        # Force recomputation of RHi on next request
        self.reset_rhi()