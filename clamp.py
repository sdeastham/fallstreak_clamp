import numpy as np
import os
import contrail

R_universal = 8.314 # J/mol/K
g0 = 9.81 # m/s2
molar_mass_air = 28.97e-3 # dry, kg/mol
avogadro = 6.022e23 # molec/mol

class grid_obj:
    def __init__(self,x_range,dx,y_range,dy):
        # x_mid, y_mid, etc
        self.update_x(x_range,dx)
        self.update_y(y_range,dy)
        self.update_2d()
        
    def update_x(self,x_range,dx,force_2d=False):
        x_edge = np.arange(x_range[0],x_range[1]+dx/10,dx)
        self.dx = x_edge[1] - x_edge[0]
        self.x_edge = x_edge
        self.x_mid = (x_edge[1:] + x_edge[:-1])/2.0
        self.nx = self.x_mid.size
        if force_2d:
            self.update_2d()
            
    def update_y(self,y_range,dy):
        y_edge = np.arange(y_range[0],y_range[1]+dy/10,dy)
        self.dy = y_edge[1] - y_edge[0]
        self.y_edge = y_edge
        self.y_mid = (y_edge[1:] + y_edge[:-1])/2.0
        self.ny = self.y_mid.size
        
    def update_2d(self):
        self.area = np.zeros((self.ny,self.nx)) + (self.dx * self.dy)
        self.shape = [self.ny,self.nx]

class met_obj:
    def __init__(self,grid,T_ref,lapse,layer_depth,layer_rhi,subsat_rhi,p_ref,shear):
        self.T_ref = T_ref # K
        self.lapse = lapse # K/km, positive = up
        self.lapse_m = lapse * 1.0e-3 # K/m
        self.layer_depth = layer_depth # m
        self.layer_rhi = layer_rhi # %
        self.subsat_rhi = subsat_rhi # %
        self.p_ref = p_ref # hPa
        self.grid = grid
        self.set_pressures() # creates self.p_edge in hPa
        self.set_temperatures()
        self.set_densities() # creates air mass and number densities per grid cell in kg/m3 and molec/cm3 respectively
        # Get the water vapor saturation pressure in each grid cell
        self.p_sat_ice = contrail.p_sat_ice(self.T_mean)
        # Very crude approach to p_h2o
        p_h2o = self.p_sat_ice * np.where(self.grid.y_mid>(-1.0*layer_depth),
                                          layer_rhi,subsat_rhi)
        p_mid_Pa = self.p_mid * 1.0e2
        # Store a copy of the vertical profile so that we can expand the grid
        # without recalculating everything
        self.h2o_1D = self.air_molec_density*p_h2o/p_mid_Pa
        # 2D FIELD
        self.h2o_molec_density = np.tile(self.h2o_1D[:,None],
                                         (1,self.grid.nx))
        self.shear = shear # m/s/m
    
    def set_temperatures(self):
        # T_mid is the temperature at the cell mid-points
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
            self.grid.dy * g0)
        self.air_molec_density = (self.air_mass_density / molar_mass_air) * avogadro * 1.0e-6 # molec/cm3
    
    # Sanity checks
    def check_altitudes(self):
        # Test to verify that the altitudes transform correctly back to pressures
        z = (self.T_ref/self.lapse_m) * (np.power(
            self.p_edge/self.p_ref,-1.0*R_universal*self.lapse_m/
            (molar_mass_air * g0)) - 1)
        return z
    
    # Ways to get properties at given altitudes    
    def pressure_sample(self,y):
        # Returns pressures in hPa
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
            p = self.pressure_sample(y)
        return p*molar_mass_air/(R_universal*T)
    
    def viscosity_sample(self,y,T=None):
        if T is None:
            T = self.temperature_sample(y)
        return met_obj.estimate_dynamic_viscosity(T)
    
    # Helper functions
    @staticmethod
    def estimate_dynamic_viscosity(T: float) -> float:
        return 1.458e-6 * np.power(T, 1.5) / (T + 110.4)

# This would emulate APCEMM - hold off for now
class aerosol_grid:
    def __init__(self,grid,n_crystals,plume_width,plume_depth,r_init=1.0e-9):
        self.n_per_m3 = np.zeros(grid.shape)
        self.radius = np.zeros(grid.shape)
        plume_right = plume_width/2.0
        plume_left = -1.0 * plume_right
        plume_top = 0.0
        plume_base = -plume_depth
        plume_x = np.logical_and(grid.x > plume_left, grid.x < plume_right)
        plume_y = np.logical_and(grid.y > plume_base, grid.y < plume_top)
        in_plume = np.logical_and(plume_x,plume_y)
        plume_area = np.sum(grid.area[in_plume])
        crystals_per_cell = n_crystals / plume_area
        self.n_per_m3[in_plume] = crystals_per_cell
        self.radius[in_plume] = r_init # 1.0 nm initial crystal size

# Explicitly simulate crystal clusters
class aerosol:
    density = 997.0 # kg/m3
    __mass_factor = density * np.pi * 4.0 / 3.0
    def __init__(self,n_crystals,plume_width,plume_depth,n_clusters=1e3,r_init=1.0e-9):
        cluster_size = n_crystals/n_clusters
        n_clusters_int = int(n_clusters)
        self.n_clusters = n_clusters_int
        self.crystals_per_cluster = cluster_size
        self.radius = np.zeros(n_clusters_int) + r_init # 1 nm initial size
        self.x = (np.random.rand(n_clusters_int) - 0.5) * plume_width
        self.y = (np.random.rand(n_clusters_int) - 1.0) * plume_depth
        self.x_init = self.x.copy()
        self.y_init = self.y.copy()
    @property
    def mass(self):
        # mass per CRYSTAL in a cluster
        r = self.radius
        return self.density * r * r * r * self.__mass_factor
    @property
    def cluster_mass(self):
        # mass per CLUSTER of crystals
        return self.mass * self.crystals_per_cluster
    
    def calc_fall_speed(self,met):
        T = met.temperature_sample(self.y)
        rho = met.density_sample(self.y,T=T,p=None)
        dyn_visc = met.viscosity_sample(self.y,T)
        v = (2.0 * self.radius * self.radius * (self.density - rho) * g0 /
             (9.0 * dyn_visc))
        return v
    
    # Methods
    def settle(self,met,dt):
        v = self.calc_fall_speed(met)
        self.y -= v*dt
    
    def advect(self,met,dt):
        v = self.y * met.shear
        self.x += v*dt
    
    def grow(self,met,dt):
        return

class simulator_obj:
    def __init__(self,met,aerosol_pop):
        self.met = met
        self.aerosol = aerosol_pop
        self.t = 0
        self.dt_default = 60.0 # seconds
    
    def advance(self,dt=None):
        if dt is None:
            dt = self.dt_default
        self.aerosol.settle(self.met,dt)
        self.aerosol.advect(self.met,dt)
        # Are any of our particles outside the grid boundaries?
        self.check_grid()
        self.aerosol.grow(self.met,dt)
        self.t += dt
        
    def check_grid(self,x_buffer=1.0e3):
        # Assume that we are OK in the vertical - only check horizontal
        x = self.aerosol.x
        x_min = np.min(x)
        x_max = np.max(x)
        expand_right = x_max >= self.met.grid.x_edge[-1]
        expand_left = x_min <= self.met.grid.x_edge[0]
        if not (expand_right or expand_left):
            return
        # If we got here, we have some expanding to do!
        # Fortunately there's only one 2D field
        h2o_old = self.met.h2o_molec_density.copy()
        x_range = [self.met.grid.x_edge[0],self.met.grid.x_edge[-1]]
        # How many more cells would the buffer be?
        # We need this to be an integer so that the old edges align
        dx = self.met.grid.dx
        n_new = int(np.ceil(x_buffer/dx))
        x_buffer_rounded = dx * n_new
        if expand_right:
            x_range[1] += x_buffer_rounded
        if expand_left:
            x_range[0] -= x_buffer_rounded
        old_nx = self.met.grid.nx
        self.met.grid.update_x(x_range,dx,force_2d=True)
        h2o_new = np.tile(self.met.h2o_1D[:,None],(1,self.met.grid.nx))
        h2o_new[:,n_new:(n_new+old_nx)] = h2o_old.copy()
        self.met.h2o_molec_density = h2o_new.copy()
    
def resize_grid(met,grid,h2o,x_range,y_range,x_buffer,y_buffer):
    # Change grid in place, also changing h2o
    # Try to accommodate new size reqs
    return

def run_case(p_flight=200.0,shear=2.0e-3):
    dx = 100 # m
    dy = 10 # m
    x_range = [-1000,1000]
    y_range = [-2000,200]
    layer_depth = 1000.0
    plume_width = 100
    plume_depth = 500
    soot_ei = 2.8e14 # particles/kg
    flight_velocity = 250.0 # m/s
    fuel_rate = 3.0 # kg/s
    loss_factor = 0.0 # Loss due to vortex sinking
    n_crystals = soot_ei * (1.0-loss_factor) * fuel_rate / flight_velocity # crystals/m
    n_clusters = int(1e3) # Number of crystal clusters to track

    grid = grid_obj(x_range,dx,y_range,dy)
    # From here on out, let the met object handle the grid
    met = met_obj(grid,p_ref=p_flight,T_ref=200.0,lapse=-9.8,
                  layer_depth=layer_depth,layer_rhi=110,subsat_rhi=40,
                  shear=shear)
    # APCEMM equivalent
    #aerosol_gridded = aerosol_grid(grid,n_crystals,plume_width,plume_depth)
    aerosol_pop = aerosol(n_crystals,plume_width,plume_depth,n_clusters)
    
    simulator = simulator_obj(met,aerosol_pop)
    
    
    return simulator
    #h2o = establish_h2o(met,grid)

    #resize_grid(met,grid,h2o,[np.min(x_particles),np.max(x_particles)],
    #            [np.min(y_particles),np.max(y_particles)],1000,500)