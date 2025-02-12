import numpy as np
import os
import scipy.sparse
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro
from clamp.grid import grid_obj

class met_obj:
    # MET ASSUMPTION: Constant lapse rate, constant shear, RHi profile...
    def __init__(self,grid: grid_obj,T_ref,lapse,layer_depth,layer_rhi,subsat_rhi,p_ref,shear,updraft_cm_s=0.0):
        # Fixed layer assumption
        self.T_ref = T_ref # K
        self.lapse = lapse # K/km, positive = up (i.e. this should be negative in most cases)
        self.lapse_m = lapse * 1.0e-3 # K/m
        self.layer_depth = layer_depth # m
        self.layer_rhi = layer_rhi # %
        self.subsat_rhi = subsat_rhi # %
        self.p_ref = p_ref # hPa
        self.grid = grid
        self.set_pressures() # creates self.p_edge in hPa
        self.set_temperatures()
        self.set_densities() # creates air mass and number densities per grid cell in kg/m3 and molec/cm3 respectively
        p_mid_Pa = self.p_mid * 1.0e2
        self.grid.y_mid = self.pressures_to_altitudes(self.p_mid * 100.0)
        self.shear = shear # m/s/m
        # Convert from cm/s (updraft) to Pa/s
        self.omega = self.updraft_to_omega(updraft_cm_s)

        # Get the water vapor saturation pressure in each grid cell
        rhi_profile = np.where(self.grid.y_mid>(-1.0*layer_depth),layer_rhi/100.0,subsat_rhi/100.0)
        self.p_sat_ice = atm_physics.p_sat_ice(self.T_mean) # Pa
        # Very crude approach to p_h2o
        p_h2o_Pa = self.p_sat_ice * rhi_profile
        # Store a copy of the vertical profile so that we can expand the grid
        # without recalculating everything
        self.h2o_1D = self.air_molec_density*p_h2o_Pa/p_mid_Pa
        # 2D FIELD
        self.h2o_molec_density = np.tile(self.h2o_1D[:,None],
                                         (1,self.grid.nx))
        self.h2o_molec_density_background = self.h2o_molec_density.copy()
        self.reset_rhi()
    
    def reset_rhi(self):
        self.__rhi = None

    def apply_updraft(self,dt):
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
        #p_h2o_Pa = self.p_sat_ice * np.where(self.grid.y_mid>(-1.0*self.layer_depth),
        #                                     self.layer_rhi/100.0,self.subsat_rhi/100.0)
        #self.h2o_1D = self.air_molec_density*p_h2o_Pa/(self.p_mid * 100.0)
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
        return (self.T_ref/self.lapse_m) * (np.power(
                p/(100.0*self.p_ref),-1.0*R_universal*self.lapse_m/
                (molar_mass_air * g0)) - 1)

    # Sanity checks
    def check_altitudes(self):
        # Test to verify that the altitudes transform correctly back to pressures
        return self.pressures_to_altitudes(self.p_edge * 100.0)
    
    # Ways to get properties at given altitudes    
    # MET ASSUMPTION: Constant shear
    def pressure_sample(self,y):
        # Returns pressures in hPa
        return self.p_ref * np.power(1.0 + (self.lapse_m * y / self.T_ref),
                                     -1.0 * molar_mass_air * g0 /
                                     (R_universal * self.lapse_m))

    # MET ASSUMPTION: Fixed lapse rate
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

    def advect_h2o(self,dt):
        #wind_speed = self.shear * self.grid.y_mid
        wind_speed = self.wind_sample(self.grid.y_mid)
        dx = self.grid.dx        
        nx = self.grid.nx
        # How many cells are traversed in a single step?
        total_travel = wind_speed * dt / dx
        # fix rounds towards zero regardless of sign
        n_offset = np.fix(total_travel).astype(int)
        # What's the remainder?
        x_frac = total_travel - n_offset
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
            if flip_adv:
                self.h2o_molec_density[i_y,:] = np.flip(new_h2o).copy()
            else:
                self.h2o_molec_density[i_y,:] = new_h2o.copy()
        # Force recomputation of RHi on next request
        self.reset_rhi()

class file_met_obj(met_obj):
    import xarray as xr
    def __init__(self, grid: grid_obj, p_ref: float, f_netcdf: str):
        self.load_netcdf(f_netcdf)
        self.p_ref = p_ref # hPa
        self.grid = grid
        self.set_pressures() # creates self.p_edge in hPa
        self.set_temperatures()
        self.set_densities() # creates air mass and number densities per grid cell in kg/m3 and molec/cm3 respectively
        p_mid_Pa = self.p_mid * 1.0e2
        self.grid.y_mid = self.pressures_to_altitudes(self.p_mid * 100.0)
        
        # Get the water vapor saturation pressure in each grid cell
        self.p_sat_ice = atm_physics.p_sat_ice(self.T_mean) # Pa
        # Very crude approach to p_h2o
        p_h2o_Pa = self.p_sat_ice * np.where(self.grid.y_mid>(-1.0*layer_depth),
                                             layer_rhi/100.0,subsat_rhi/100.0)
        # Store a copy of the vertical profile so that we can expand the grid
        # without recalculating everything
        self.h2o_1D = self.air_molec_density*p_h2o_Pa/p_mid_Pa
        # 2D FIELD
        self.h2o_molec_density = np.tile(self.h2o_1D[:,None],
                                         (1,self.grid.nx))
        self.h2o_molec_density_background = self.h2o_molec_density.copy()
        self.reset_rhi()
    
    def load_netcdf(self,f_netcdf: str, apcemm_format: bool=True):
        self.nc = xr.open_netcdf(f_netcdf)
        nc = self.nc
        t_vec = nc['time'].values
        pressure = nc['pressure'].values
        rhi = nc['relative_humidity_ice'].values
        temperature = nc['temperature'].values
        if apcemm_format:
            self.t_file = (t_vec - t[0]) * 3600.0 # seconds since start
            self.pressure_file = pressure * 100.0 # hPa -> Pa
            # APCEMM-format files are [altitude x time]
            # Change to [time x altitude]
            self.rhi_file = rhi.transpose() * 0.01 # percentage -> fraction
            self.temperature_file = temperature.transpose() # K
            self.shear = nc['shear'].values.transpose() # m/s/m
        else:
            self.t_file = (t_vec - t[0])/np.timedelta64(1,'s')
            self.pressure_file = pressure # Pa
            self.rhi_file = rhi # Fraction
            self.temperature_file = temperature # K
            self.shear = nc['shear'].values # m/s/m
        # Derive altitudes