import numpy as np
import os
import scipy.sparse
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro

# CLAMP
# Contrail Layer Approximation using Multi-crystal Parcels

class grid_obj:
    def __init__(self,x_range,dx,y_range,dy):
        # x_mid, y_mid, etc
        self.update_x(x_range,dx)
        self.initialize_y(y_range,dy)
        self.update_2d()
        
    def update_x(self,x_range,dx,force_2d=False):
        x_edge = np.arange(x_range[0],x_range[1]+dx/10,dx)
        self.dx = x_edge[1] - x_edge[0]
        self.x_edge = x_edge
        self.x_mid = (x_edge[1:] + x_edge[:-1])/2.0
        self.nx = self.x_mid.size
        # This is expected to be the same throughout
        self.dx_vec = np.zeros(self.nx) + self.dx
        if force_2d:
            self.update_2d()
            
    def initialize_y(self,y_range,dy):
        # Start with uniform y spacing
        y_edge = np.arange(y_range[0],y_range[1]+dy/10,dy)
        self.update_y(y_edge)

    def update_y(self,y_edge,y_mid=None):
        self.dy = y_edge[1] - y_edge[0]
        self.y_edge = y_edge
        # For consistency we would like y_mid to be based
        # on p_mid, but that may not be possible
        if y_mid is None:
            y_mid = (y_edge[1:] + y_edge[:-1])/2.0
        self.y_mid = y_mid
        self.ny = self.y_mid.size
        self.dy_vec = np.diff(self.y_edge)
        
    def update_2d(self):
        self.shape = [self.ny,self.nx]
        # Allow for non-uniform y spacing
        self.area = np.zeros(self.shape)
        for i_y in range(self.ny):
            self.area[i_y,:] = self.dx * self.dy_vec[i_y]

class met_obj:
    def __init__(self,grid,T_ref,lapse,layer_depth,layer_rhi,subsat_rhi,p_ref,shear,updraft_cm_s=0.0):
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
        # Indicate that advection matrices will need to be set up
        self.stored_dt = None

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
        # Advection matrices need to be recomputed (horizontal velocities changed)
        self.stored_dt = None
        # Force recomputation of RHi on next request
        self.reset_rhi()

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
        return atm_physics.estimate_dynamic_viscosity(T)
    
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

    def prep_advection(self,dt):
        # Semi-Lagrangian, first-order
        #print('Generating regridders')
        # Generate regridding matrices
        self.stored_dt = dt
        # We will need one regridder per row
        regridders = []
        self.regridders = regridders
        dx = self.grid.dx
        nx = self.grid.nx
        
        # Reduced number of clip operations (slow!)
        for i_y in range(self.grid.ny):
            wind_speed = self.shear * self.grid.y_mid[i_y]
            # How far will we move in one time step, in grid cells?
            n_travel = wind_speed * dt / dx
            offset = int(np.floor(n_travel))
            # Fraction that comes from 
            rem = n_travel - offset
            # Set up sparse matrix for this row
            row = []
            column = []
            value = []
            # Semi-Lagrangian scheme with fixed boundary
            # conditions. For each destination ("to") cell,
            # the 1-2 contributing upwind ("from") cells
            # are identified.
            for to_x in range(nx):
                # Fixed BC
                from_x = to_x - offset
                if wind_speed > 0:
                    prev_x = from_x+1
                else:
                    prev_x = from_x-1
                #prev_x = np.clip(prev_x,0,nx-1)
                # If the source cell is not at the boundary,
                # then we should take the appropriate fraction
                # from each of the two upwind cells. Otherwise
                # just use the boundary condition (i.e. the edge
                # cell) with a weight of 1.0 (i.e. take its value)
                if prev_x > -1 and prev_x < nx:
                    row.append(from_x)
                    column.append(to_x)
                    value.append(1.0 - rem)
                    row.append(prev_x)
                    column.append(to_x)
                    value.append(rem)
                else:
                    row.append(from_x)
                    column.append(to_x)
                    value.append(1.0)
            # Store as a sparse matrix
            row = np.asarray(row)
            row.clip(0,nx-1,out=row)
            csr = scipy.sparse.csr_matrix((value,(row,column)),
                                         shape=(nx,nx))
            regridders.append(csr)
    
    def advect_h2o(self,dt):
        wind_speed = self.shear * self.grid.y_mid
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

    def advect_h2o_sparse(self,dt):
        if self.stored_dt is None or self.stored_dt != dt:
            self.prep_advection(dt)
        for i_y in range(self.grid.ny):
            self.h2o_molec_density[i_y,:] = self.h2o_molec_density[i_y,:] * self.regridders[i_y]
        # Force recomputation of RHi on next request
        self.reset_rhi()

# Explicitly simulate crystal clusters
class aerosol:
    density = 997.0 # kg/m3
    __mass_factor = density * np.pi * 4.0 / 3.0
    def __init__(self,n_crystals,plume_width,plume_depth,n_clusters=1e3,r_init=1.0e-9,
                 diffusion_limited=True,use_predictor_corrector_for_growth=True,
                 y_boundary=-np.inf,rng=None):
        # Create an RNG if one is not suppled
        if rng is None or isinstance(rng,int):
            rng = np.random.default_rng(rng)
        
        cluster_size = n_crystals/n_clusters
        n_clusters_int = int(n_clusters)
        self.crystals_per_cluster = cluster_size
        
        # These will need to be updated
        self.n_clusters = n_clusters_int
        self.cluster_ids = np.arange(n_clusters_int)
        self.radius = np.zeros(n_clusters_int) + r_init # 1 nm initial size
        self.x = (rng.random(n_clusters_int) - 0.5) * plume_width
        self.y = (rng.random(n_clusters_int) - 1.0) * plume_depth
        
        # Aerosol which goes below this point is treated as instantly evaporated
        self.y_boundary = y_boundary

        # Keep these for future reference
        self.n_clusters_initial = n_clusters_int
        self.x_init = self.x.copy()
        self.y_init = self.y.copy()
        self.diffusion_limited = diffusion_limited
        self.pc_growth = use_predictor_corrector_for_growth
        
    @property
    def mass(self):
        # mass per CRYSTAL in a cluster
        r = self.radius
        return r * r * r * self.__mass_factor
    
    @property
    def cluster_mass(self):
        # mass per CLUSTER of crystals
        return self.mass * self.crystals_per_cluster
    
    @property
    def surface_area(self):
        # total surface area of crystals in m2
        r = self.radius
        return 4.0 * np.pi * np.sum(r*r) * self.crystals_per_cluster
    
    # Methods
    def calc_fall_speed(self,met):
        T = met.temperature_sample(self.y)
        rho = met.density_sample(self.y,T=T,p=None)
        dyn_visc = met.viscosity_sample(self.y,T)
        #v = (2.0 * self.radius * self.radius * (self.density - rho) * g0 /
        #     (9.0 * dyn_visc))
        v = atm_physics.stokes_fall_speed(T,dyn_visc,self.radius,rho,self.density)
        return v
    
    def settle(self,met,dt,recompute_v=True):
        if self.n_clusters <= 0:
            return
        if recompute_v:
            self.v = self.calc_fall_speed(met)
        self.y -= self.v*dt
    
    def advect(self,met,dt):
        if self.n_clusters <= 0:
            return
        v = self.y * met.shear
        self.x += v*dt
        # Also need to advect water vapor (!)
        met.advect_h2o(dt)

    def init_lognormal(self,standard_deviation=1.2):
        # Apply a log-normal distribution to the aerosol population.
        # Take the current total mass, crystal count, and cluster count
        # to define the distribution. Each cluster will still have
        # the same number of crystals, but the radii will be defined
        # to ensure that the log-normal distribution is respected.
        import scipy.special
        total_mass = np.sum(self.cluster_mass)
        # Properties of the number distribution
        sigma = np.log(standard_deviation)
        # Properties of the volume distribution
        sigma_v = sigma
        # Precalculated factors
        offset = sigma * 3 / np.sqrt(2)
        # Need this so that we have the "lower" value of the first bin
        upper_erf = -1.0 # erf(ln(0)) --> -1
        for i_cluster in range(self.n_clusters):
            lower_erf = upper_erf
            frac_next = (i_cluster+1)/self.n_clusters
            arg = scipy.special.erfinv(2.0*frac_next - 1)
            upper_erf = scipy.special.erf(arg-offset)
            volume_fraction = 0.5*(upper_erf - lower_erf)
            mass_per_crystal = total_mass * volume_fraction / self.crystals_per_cluster
            self.radius[i_cluster] = np.cbrt(mass_per_crystal / self.__mass_factor)
    
    @staticmethod
    def compute_water_change(grid,old_cluster_mass,water_uptake,y_idx,x_idx):
        water_change = np.zeros(grid.shape)
        new_cluster_mass = old_cluster_mass.copy()
        n_clusters = new_cluster_mass.size
        for i_cluster in range(n_clusters):
            i_y = y_idx[i_cluster]
            i_x = x_idx[i_cluster]
            ice_delta = water_uptake[i_cluster] 
            
            # Make very sure that we don't go negative
            # We have to change ice_delta rather than
            previous_mass = old_cluster_mass[i_cluster]
            if ice_delta < (-1.0 * previous_mass):
                ice_delta = -1.0 * previous_mass
                new_cluster_mass[i_cluster] = 0.0
            else:
                new_cluster_mass[i_cluster] = old_cluster_mass[i_cluster] + ice_delta
            # Positive means water went to the cluster, so we take it from the field
            water_change[i_y,i_x] -= ice_delta
        # New water mass by cluster, change in gridded water mass (both in kg)
        return new_cluster_mass, water_change
    
    def grow(self,met,dt,share_saturation=True):
        if self.n_clusters <= 0:
            return
        if not self.diffusion_limited:
            self.grow_unlimited(met,dt)
            return
        
        # Map the clusters to the grid boxes
        x_idx = self.x_idx(met.grid)
        y_idx = self.y_idx(met.grid)
        cluster_mass0 = self.cluster_mass # kg per cluster

        if share_saturation:
            available_h2o = met.available_water_mass
            n_gridded = np.zeros(met.grid.shape)
            for i_cluster in range(self.n_clusters):
                n_gridded[y_idx[i_cluster],x_idx[i_cluster]] += 1
            max_uptake = np.zeros(self.n_clusters)
            h2o_limit = met.available_water_mass / np.maximum(n_gridded,1.0)
            for i_cluster in range(self.n_clusters):
                max_uptake[i_cluster] = h2o_limit[y_idx[i_cluster],x_idx[i_cluster]]
            # Need to limit this to zero. Otherwise the particle will always
            # immediately give up whatever water is necessary to bring RHi back
            # to 1.0 if it enters a subsaturated cell
            max_loss = np.minimum(max_uptake,0.0)
            max_uptake = np.maximum(max_uptake,0.0)
        else:
            n_gridded = None
            max_uptake = np.inf
        
        # Use RHi from the met data
        h2o0 = met.h2o_mass.copy() # kg of water in each cell before uptake
        rhi0 = met.relative_humidity_ice.copy() # RHi as a fraction before uptake
        water_uptake0 = self.diffusion_limited_growth(met,rhi_gridded=rhi0,radius=self.radius) * dt * self.crystals_per_cluster
        if share_saturation:
            water_uptake0 = np.maximum(max_loss,np.minimum(water_uptake0,max_uptake))
        inter_cluster_mass, water_change1 = self.compute_water_change(met.grid,cluster_mass0,water_uptake0,y_idx,x_idx)
        
        if self.pc_growth:
            # Get the end-of-step RHi based on forward Euler only
            h2o1 = h2o0 + water_change1
            rhi1 = rhi0 * (h2o1/h2o0)
            
            # Recompute uptake rates based on the end-of-step RHi
            inter_radius = np.cbrt((inter_cluster_mass/self.crystals_per_cluster)/self.__mass_factor)
            water_uptake1 = self.diffusion_limited_growth(met,rhi_gridded=rhi1,radius=inter_radius) * dt * self.crystals_per_cluster
            if share_saturation:
                water_uptake1 = np.maximum(max_loss,np.minimum(water_uptake1,max_uptake))

            # Now use the mean
            water_uptake = (water_uptake1 + water_uptake0) * 0.5
            new_cluster_mass, water_change = self.compute_water_change(met.grid,cluster_mass0,water_uptake,y_idx,x_idx)
        else:
            # Don't use predictor corrector
            water_change = water_change1
            new_cluster_mass = inter_cluster_mass

        # Change kg to instead be molec/cm3
        # kg -> mol -> mol/m3 -> molec/m3 -> molec/cm3
        water_change *= avogadro * 1.0e-6 / (molar_mass_water * met.grid.area)
        
        # We only really track the radius - mass is just calculated based on radius so
        # don't need to update that
        self.radius = np.cbrt((new_cluster_mass/self.crystals_per_cluster)/self.__mass_factor)
        
        # Make sure that the water uptake is propagated back to the met field!
        # Change from kg -> mol -> molec -> molec/m3 -> molec/cm3 (NB: always unit depth)
        met.h2o_molec_density += water_change
        
        # Force recomputation of RHi on next request
        met.reset_rhi()

        # Get rid of any particles which have hit a radius of zero
        self.cull_evaporated()
    
    def grow_unlimited(self,met,dt):
        if self.n_clusters <= 0:
            return
        
        # Map the clusters to the grid boxes
        x_idx = self.x_idx(met.grid)
        y_idx = self.y_idx(met.grid)
        h2o_local = met.available_water_mass
        water_change = np.zeros(met.grid.shape)
        old_cluster_mass = self.cluster_mass
        new_cluster_mass = self.cluster_mass.copy()
        
        # We need to see which grid cells are being shared between clusters so that
        # available water is shared
        n_gridded = np.zeros(met.grid.shape)
        for i_cluster in range(self.n_clusters):
            n_gridded[y_idx[i_cluster],x_idx[i_cluster]] += 1
            
        for i_cluster in range(self.n_clusters):
            i_y = y_idx[i_cluster]
            i_x = x_idx[i_cluster]
            
            n_local = n_gridded[i_y,i_x]
            ice_delta = h2o_local[i_y,i_x]/n_local
            
            # Make very sure that we don't go negative
            # We have to change ice_delta rather than
            previous_mass = old_cluster_mass[i_cluster]
            if ice_delta < (-1.0 * previous_mass):
                ice_delta = -1.0 * previous_mass
                new_cluster_mass[i_cluster] = 0.0
            else:
                new_cluster_mass[i_cluster] = old_cluster_mass[i_cluster] + ice_delta
            # Positive means water went to the cluster, so we take it from the field
            water_change[i_y,i_x] -= ice_delta
        # We only really track the radius - mass is just calculated based on radius so
        # don't need to update that
        self.radius = np.cbrt((new_cluster_mass/self.crystals_per_cluster)/self.__mass_factor)
        # Make sure that the water uptake is propagated back to the met field!
        # Change from kg -> mol -> molec -> molec/m3 -> molec/cm3 (NB: always unit depth)
        water_change *= avogadro * 1.0e-6 / (molar_mass_water * met.grid.area)
        met.h2o_molec_density += water_change
        # Force recomputation of RHi on next request
        met.reset_rhi()
        # Get rid of any particles which have hit a radius of zero
        self.cull_evaporated()
    
    def diffusion_limited_growth(self,met,alpha=0.5,rhi_gridded=None,radius=None):
        # Total kg of ice taken up by each particle
        R_water = R_universal / molar_mass_water
        if radius is None:
            radius = self.radius
        capacitance = radius
        T = met.temperature_sample(self.y)
        T_C = T-273.15
        # Thermal conductivity of air, W/m/K
        K = 2.4058e-2 * (1.0 + 0.00317*T_C - 2.1e-6*T_C*T_C)
        # Using Pruppacher and Klett 1997, with p0 = 1e5 Pa = 1e3 hPa
        h2o_diffusivity = 1.0e-4 * 0.211 * (1e3/met.pressure_sample(self.y)) * np.power(T/273.15,1.94) #cm2/s -> m2/s
        y_idx = self.y_idx(met.grid)
        x_idx = self.x_idx(met.grid)
        e_sat = met.p_sat_ice[y_idx] # Only varies with altitude; is in Pa, not hPa (!)
        # Lohmann, Lüönd, and Mahrt eq 8.11 (2022 edition)
        fdi = R_water * T / (h2o_diffusivity * e_sat)
        Ls = atm_physics.latent_heat_sublimation(T)
        fki = (Ls/(K*T)) * ((Ls/(R_water*T))-1.0)
        if rhi_gridded is None:
            rhi_gridded = met.relative_humidity_ice
        supersaturation_grid = rhi_gridded - 1.0 # fraction
        supersaturation = np.zeros(T.size)
        max_uptake = np.zeros(T.size)
        for i in range(T.size):
            supersaturation[i] = supersaturation_grid[y_idx[i],x_idx[i]]
        return alpha * 4.0 * np.pi * capacitance * supersaturation / (fki + fdi)
    
    # Vectors of the x and y indices corresponding to the current cluster centroid locations
    def x_idx(self,grid):
        return np.floor((self.x - grid.x_edge[0])/grid.dx).astype(int)
    
    def y_idx(self,grid):
        # Vertical spacing can be non-uniform
        #return np.floor((self.y - grid.y_edge[0])/grid.dy).astype(int)
        return (np.searchsorted(grid.y_edge,self.y)-1).astype(int)
    
    def cull_evaporated(self):
        live = np.logical_and(self.radius > 0.0,self.y > self.y_boundary)
        self.radius = self.radius[live]
        self.x = self.x[live]
        self.y = self.y[live]
        self.n_clusters = len(self.x)
        self.cluster_ids = self.cluster_ids[live]
        
    def map_to_iwc(self,grid):
        # Returns ice water content, gridded, in kg/m3
        iwc = np.zeros(grid.shape)
        x_idx = self.x_idx(grid)
        y_idx = self.y_idx(grid)
        m_vec = self.cluster_mass
        for x,y,m in zip(x_idx,y_idx,m_vec):
            iwc[y,x] += m
        return iwc/grid.area # kg -> kg/m3

class history_data_obj:
    # Object to store data
    def __init__(self,aerosol_pop: aerosol, store_point_timeseries: bool, n_t: int=1000):
        # Store the dimensions of arrays which might be extended over time
        self.i_store = 0
        self.n_max = n_t
        n_pts = aerosol_pop.n_clusters
        # Registries of variables with different dimensionalities
        self.vars_1d_variable = [] # 1D vectors which change size over time
        self.vars_2d_variable = [] # 2D arrays which change size over time
        self.vars_0d = [] # Scalar - e.g. time
        self.vars_p = [] # Variables with a size of N (points)
        
        self.vars_0d += ['t','n_total','mass','area']
        self.vars_1d_variable += ['x_edge','y_edge']
        #self.vars_2d_variable += ['iwc_grid','rhi_grid']
        self.vars_2d_variable += ['rhi_grid']
        self.store_point_timeseries = store_point_timeseries
        if self.store_point_timeseries:
            self.vars_p += ['x','y','radius','rhi']
            self.vars_0d += ['crystals_per_cluster']
        
        for var in self.vars_0d:
            setattr(self,var,np.zeros(n_t) + np.nan)
        for var in self.vars_1d_variable + self.vars_2d_variable:
            setattr(self,var,[])
        for var in self.vars_p:
            setattr(self,var,np.zeros((n_t,n_pts)) + np.nan)
            
        self.store_iwc = 'iwc_grid' in self.vars_2d_variable
        self.store_rhi = 'rhi_grid' in self.vars_2d_variable
    
    # Define a special property which only returns
    # time (t) up to the latest stored value
    @property
    def t_vec(self):
        return self.t[:self.i_store]
    
    def store(self,t: float,aerosol_pop: aerosol,met: met_obj):
        # Store all relevant data
        i = self.i_store
        if i >= self.n_max:
            for var in self.vars_0d + self.vars_p:
                self.extend(var,i*2)
            self.n_max = i*2
        
        # 0D variables
        self.t[i] = t
        self.mass[i] = np.sum(aerosol_pop.cluster_mass) # kg ice/m
        self.n_total[i] = aerosol_pop.n_clusters*aerosol_pop.crystals_per_cluster # #/m
        self.area[i] = aerosol_pop.surface_area # m2
        
        # Variable-size 1D variables
        if self.store_iwc or self.store_rhi:
            self.x_edge.append(met.grid.x_edge.copy())
            self.y_edge.append(met.grid.y_edge.copy())
        
        # Variable-size 2D variables
        if self.store_iwc:
            self.iwc_grid.append(aerosol_pop.map_to_iwc(met.grid))
        if self.store_rhi:
            self.rhi_grid.append(met.relative_humidity_ice.copy())
            
        # Point-size variables
        if self.store_point_timeseries:
            self.store_point_data(t,aerosol_pop,met)
            
        # The next storage time..
        self.i_store += 1
    
    def store_point_data(self,t,aerosol_pop: aerosol,met: met_obj):
        # Append data to the array
        i = self.i_store
        self.t[i] = t
        self.crystals_per_cluster[i] = aerosol_pop.crystals_per_cluster
        x = aerosol_pop.x
        y = aerosol_pop.y
        self.x[i,aerosol_pop.cluster_ids] = x
        self.y[i,aerosol_pop.cluster_ids] = y
        self.radius[i,aerosol_pop.cluster_ids] = aerosol_pop.radius
        x_idx = aerosol_pop.x_idx(met.grid)
        y_idx = aerosol_pop.y_idx(met.grid)
        self.rhi[i,aerosol_pop.cluster_ids] = met.relative_humidity_ice[(y_idx,x_idx)]
    
    def extend(self,var,n_new):
        # Use this to extend either a 1D or a point-sized variable
        n_old = self.n_max
        old_data = getattr(self,var)
        new_shape = list(old_data.shape)
        new_shape[0] = n_new
        new_data = np.zeros(new_shape) + np.nan
        new_data[:n_old,...] = old_data[:,...]
        setattr(self,var,new_data)
        
    def clip_all(self):
        # Clips off the unused elements of the arrays
        # Only bother if there is actually some dead
        # wood
        if self.i_store <= self.n_max:
            assert np.any(np.isnan(self.t),'i_store <= n_max but no NaN values in time')
            for var in self.vars_0d + self.vars_p:
                self.clip(var)
            self.n_max = self.i_store-1
    
    def clip(self,var):
        # Trunacte the data to just the most recent value
        n_old = self.i_store - 1
        old_data = getattr(self,var)
        new_shape = list(old_data.shape)
        new_shape[0] = n_old
        new_data = np.zeros(new_shape) + np.nan
        new_data[...] = old_data[:n_old,...]
        setattr(self,var,new_data)
    
    # Derived quantities
    @property
    def integrated_surface_area(self):
        # This assumes a constant storage time step
        return np.sum(np.asarray(self.area[:self.i_store]) * np.median(np.diff(np.asarray(self.t[:self.i_store]))))
    
    @property
    def cluster_mass(self):
        # Return the total ice mass in each cluster, in kg/cluster
        r = self.radius
        mass = r * r * r * np.pi * (4.0/3.0) * 997.0 # t x N
        return np.einsum('i,ij->ij',self.crystals_per_cluster,mass)
    
    # Methods
    #def save(self,fname):
    #    t = np.asarray(self.t_stored)
    #    # We cannot store jagged arrays in a .npz file, so...
    #    data_dict = {}
    #    for i, data in enumerate(self.iwc_stored):
    #        data_dict[f'iwc_{i:d}'] = data
    #    for i, data in enumerate(self.rhi_stored):
    #        data_dict[f'rhi_{i:d}'] = data
    #    data_dict['n_ice'] = np.asarray(self.n_stored)
    #    x = np.asarray(self.x_stored)
    #    y_e = np.asarray(self.met.grid.y_edge)
    #    dx = self.met.grid.dx
    #    mass = np.asarray(self.mass_stored)
    #    np.savez(fname,t=t,x=x,y_e=y_e,dx=dx,mass=mass,**data_dict)
    #    return
        
    def animate_rhi(self,*args,**kwargs):
        return self.animate_gridded('RHi',*args,**kwargs)
    
    def animate_iwc(self,*args,**kwargs):
        return self.animate_gridded('IWC',*args,**kwargs)
    
    def animate_gridded(self,quantity='IWC',clim=None,cmap=None,xlim=None,ylim=None,log_color=False,x_blur=None,y_blur=None,show_hull=False):
        import matplotlib.pyplot as plt
        import matplotlib.animation
        if x_blur is not None or y_blur is not None:
            import scipy.ndimage
        if show_hull:
            import scipy.spatial
        if quantity.lower() == 'iwc':
            clim_min = 0
            data = self.iwc_grid
            mult = 1.0e-3 # kg/m3 -> g/cm3
            label = 'IWC, g/cm$^3$'
        elif quantity.lower() == 'rhi':
            clim_min = 90
            data = self.rhi_grid
            mult = 100.0
            label = 'RH$_i$, %'
        if x_blur is not None:
            # Does not change the underlying data structure
            data_new = []
            for unwrapped_data in data:
                data_new.append(scipy.ndimage.gaussian_filter1d(unwrapped_data.copy(),sigma=x_blur,axis=1,order=0,mode='reflect'))
            data = data_new
        if y_blur is not None:
            # Does not change the underlying data structure
            data_new = []
            for unwrapped_data in data:
                data_new.append(scipy.ndimage.gaussian_filter1d(unwrapped_data.copy(),sigma=y_blur,axis=0,order=0,mode='reflect'))
            data = data_new
        im_args = {}
        if clim is None:
            clim = [clim_min,mult*max([np.max(i) for i in data])]
            if log_color:
                clim[0] = 1.0e-10
        if log_color:
            from matplotlib.colors import LogNorm
            im_args = {'norm': LogNorm(vmin=clim[0], vmax=clim[1])}
        f, ax = plt.subplots()
        #current_data = np.zeros(self.met.grid.shape)
        # Fill with a default value for columns which aren't yet initialized
        default_column = data[0][:,0] * mult
        current_data = np.tile(default_column[:,None],(1,self.met.grid.nx))
        xe = self.x_edge[-1]
        dx = self.x_edge[1] - self.x_edge[0]
        ye = self.y_edge[-1]
        im = ax.pcolormesh(xe,ye,current_data,**im_args)
        cb = plt.colorbar(im,ax=ax,orientation='vertical')
        cb.set_label(label)
        im.set_clim(clim)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if cmap is not None:
            im.set_cmap(cmap)
        n_hull_failures = 0
        def animate(i):
            unwrapped_data = data[i]
            i_first = int((self.x_edge[i][0] - xe[0])/dx)
            n = unwrapped_data.shape[1]
            current_data[:,i_first:(i_first+n)] = mult*unwrapped_data
            im.set_array(current_data.ravel())
            t = self.t[i]
            n_hours = np.floor(t/3600.0)
            n_min = np.floor((t - (n_hours*3600.0))/60.0)
            ax.set_title(f'Time: {n_hours:2.0f}h{n_min:2.0f}m')
            if show_hull:
                for line in ax.get_lines():
                    line.remove()
                y_idx, x_idx = np.nonzero(unwrapped_data)
                x = self.x_mid[i][x_idx]
                y = self.y_mid[i][y_idx]
                n_points = len(y)
                if n_points > 2:
                    points = np.zeros((n_points,2))
                    points[:,0] = np.asarray(x)
                    points[:,1] = np.asarray(y)
                    try:
                        hull = scipy.spatial.ConvexHull(points)
                        for simplex in hull.simplices:
                            ax.plot(x[simplex],y[simplex],'--k')
                    except:
                        n_hull_failures += 1
        ani = matplotlib.animation.FuncAnimation(f,animate,frames=len(data))
        # Write the following two lines to then actually show the animation
        # from IPython.display import HTML
        # HTML(ani.to_jshtml())
        plt.close(f)
        if n_hull_failures > 0:
            print(f'Failed to generate a convex hull {n_hull_failures:d} of {len(data):d} frames')
            if (n_hull_failures/len(data) > 0.1):
                print('WARNING: Failure rate is anomalously high')
        return ani
    
    def animate_meshed(self,quantity='IWC',clim=None,cmap=None,xlim=None,ylim=None,log_color=False):
        import matplotlib.pyplot as plt
        import matplotlib.animation
        from matplotlib.tri import Triangulation, TriAnalyzer, UniformTriRefiner
        if quantity.lower() == 'iwc':
            clim_min = 0
            data = self.iwc_grid
            mult = 1.0e-3 # kg/m3 -> g/cm3
            label = 'IWC, g/cm$^3$'
        elif quantity.lower() == 'rhi':
            clim_min = 90
            data = self.rhi_grid
            mult = 100.0
            label = 'RH$_i$, %'
        im_args = {}
        if clim is None:
            clim = [clim_min,1.05*mult*max([np.max(i) for i in data])]
            if log_color:
                clim[0] = 1.0e-10
        if log_color:
            from matplotlib.colors import LogNorm
            im_args = {'norm': LogNorm(vmin=clim[0], vmax=clim[1])}
            #n_levels = 101
            pow_lo = np.fix(np.log10(clim[0]))
            pow_hi = np.ceil(np.log10(clim[-1]))
            increment = 0.1
            levels_exp = np.arange(pow_lo,pow_hi+(increment/2),increment)
            levels = np.power(10.0,levels_exp)
        else:
            n_levels = 101
            levels = np.linspace(clim[0],clim[-1],n_levels)
        subdiv = 0 # Larger will give a smoother plot, but at the expense of 
        
        f, ax = plt.subplots()
        ax.set_facecolor(plt.colormaps[cmap](0))
        
        # Fill with a default value for columns which aren't yet initialized
        if xlim is None:
            xe = self.x_edge[-1]
            xlim = [xe[0],xe[-1]]
        if ylim is None:
            ye = self.y_edge[-1]
            ylim = [ye[0],ye[-1]]
        
        contour_container = []
        n_failures = 0
        use_refined = False
        
        def generate_contours(i):
            unwrapped_data = data[i] * mult
            #n = unwrapped_data.shape[1]
            t = self.t[i]
            n_hours = np.floor(t/3600.0)
            n_min = np.floor((t - (n_hours*3600.0))/60.0)
            ax.set_title(f'Time: {n_hours:2.0f}h{n_min:2.0f}m')
            
            for C in contour_container:
                for coll in C.collections: 
                    coll.remove()
            for i_container in range(len(contour_container)):
                contour_container.pop()
                
            y_idx, x_idx = np.nonzero(unwrapped_data)
            dx = self.x_edge[i][1] - self.x_edge[i][0]
            xe = self.x_edge[i]
            ye = self.y_edge[i]
            xm = (xe[:-1] + xe[1:])/2.0
            ym = (ye[:-1] + ye[1:])/2.0
            x = xm[x_idx]
            y = ym[y_idx]
            n_points = len(x)
            if n_points < 3:
                return
            
            try:
                vals = unwrapped_data[(y_idx,x_idx)]

                if use_refined:
                    tri = Triangulation(x, y)
                    #ntri = tri.triangles.shape[0]
                    #ax.triplot(tri,color='0.7')

                    refiner = UniformTriRefiner(tri)
                    tri_refi, z_test_refi = refiner.refine_field(vals, subdiv=subdiv)
                    z_test_refi[z_test_refi<clim[0]] = clim[0]*0.1

                    #levels = np.linspace(0,30,8)
                    C = ax.tricontourf(tri_refi, z_test_refi, levels=levels, cmap=cmap, **im_args)
                else:
                    C = ax.tricontourf(x,y,vals,levels=levels,cmap=cmap,**im_args)
                contour_container.append(C)
            except:
                n_failures += 1
            return C
        
        im = generate_contours(0)
        #im = ax.pcolormesh(xe,self.met.grid.y_edge,current_data,**im_args)
        cb = plt.colorbar(im,ax=ax,orientation='vertical')
        cb.set_label(label)
        im.set_clim(clim)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ye[0],ye[-1])
        if cmap is not None:
            im.set_cmap(cmap)
        
        ani = matplotlib.animation.FuncAnimation(f,generate_contours,frames=len(data))
        
        plt.close(f)
        if n_failures > 0:
            print(f'{n_failures} of {len(data)} frames could not be plotted')
        # Write the following two lines to then actually show the animation
        # from IPython.display import HTML
        # HTML(ani.to_jshtml())
        
        return ani
    
    @staticmethod
    def create_voronoi(x,y):
        # Answer based on https://stackoverflow.com/a/30408825/2092484
        def PolyArea(x,y):
            return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))

        import scipy.spatial
        import matplotlib.path
        # Create a Voronoi mesh from point data
        # Add auxiliary data:
        # --> Area of each point
        # --> List of 
        n = len(x)
        points = np.zeros((n,2))
        points[:,0] = x
        points[:,1] = y
        voronoi = scipy.spatial.Voronoi(points,incremental=False)
        hull = scipy.spatial.ConvexHull(points,incremental=False)
        x_hull = points[hull.vertices,0]
        y_hull = points[hull.vertices,1]
        xy_hull = np.zeros((len(x_hull),2))
        xy_hull[:,0] = x_hull
        xy_hull[:,1] = y_hull
        hullpath = matplotlib.path.Path(xy_hull)
        area = np.zeros(n) + np.nan
        patch_vertices = []
        for i_point in range(n):
            i_region = voronoi.point_region[i_point]
            if i_region < 0:
                patch_vertices.append([])
                continue
            vtx_list = np.array(voronoi.regions[i_region])
            if np.any(vtx_list < 0):
                # Uses a vertex outside the diagram
                patch_vertices.append([])
                continue
            # Check if any of the vertices are outside the convex hull
            n_vtx = len(vtx_list)
            xy = voronoi.vertices[vtx_list,:]
            is_ok = np.all(hullpath.contains_points(xy))
            if not is_ok:
                patch_vertices.append([])
                continue
            area[i_point] = PolyArea(xy[:,0],xy[:,1])
            patch_vertices.append(xy)
        return voronoi, area, patch_vertices, xy_hull
    
    def animate_voronoi(self,quantity='IWC',clim=None,cmap=None,xlim=None,ylim=None,log_color=False):
        import matplotlib.pyplot as plt
        import matplotlib.animation
        from matplotlib import collections
        if quantity.lower() == 'iwc':
            clim_min = 0
            data = self.cluster_mass # kg/m depth/cluster; will need to divide by area in m2 to get kg/m3
            mult = 1.0e-3 # kg/m3 -> g/cm3
            label = 'IWC, g/cm$^3$'
            divide_by_area = True
        elif quantity.lower() == 'radius':
            clim_min = 0
            data = self.radius
            mult = 1.0e6 # m -> um
            label = 'Radius, µm'
            divide_by_area=False
        else:
            raise ValueError(f'Voronoi animation not available for quantity {quantity}')
        im_args = {}
        if clim is None:
            clim = [clim_min,1.05*mult*max([np.max(i) for i in data])]
            if divide_by_area:
                # Total guess!
                scaling = 1e4
                clim = [clim[0]/scaling,clim[1]/scaling]
            if log_color:
                clim[0] = 1.0e-10
        if log_color:
            from matplotlib.colors import LogNorm
            im_args = {'norm': LogNorm(vmin=clim[0], vmax=clim[1])}
            #n_levels = 101
            pow_lo = np.fix(np.log10(clim[0]))
            pow_hi = np.ceil(np.log10(clim[-1]))
            increment = 0.1
            levels_exp = np.arange(pow_lo,pow_hi+(increment/2),increment)
            levels = np.power(10.0,levels_exp)
        else:
            n_levels = 101
            levels = np.linspace(clim[0],clim[-1],n_levels)
        
        f, ax = plt.subplots()
        ax.set_facecolor(plt.colormaps[cmap](0))
        
        if xlim is None:
            xe = self.x_edge[-1]
            xlim = [xe[0],xe[-1]]
        if ylim is None:
            ye = self.y_edge[-1]
            ylim = [ye[0],ye[-1]]
        
        n_failures = 0
        im_container = []
        
        def animate(i):
            unwrapped_data = data[i,:] * mult
            x = self.x[i,:]
            y = self.y[i,:]
            keep_data = np.logical_not(np.isnan(x))
            x = x[keep_data]
            y = y[keep_data]
            unwrapped_data = unwrapped_data[keep_data]
            t = self.t[i]
            n_hours = np.floor(t/3600.0)
            n_min = np.floor((t - (n_hours*3600.0))/60.0)
            ax.set_title(f'Time: {n_hours:2.0f}h{n_min:2.0f}m')
            
            # Delete existing patches
            for im in im_container:
                im.remove()
            for i_container in range(len(im_container)):
                im_container.pop()
                
            # Need at least 4 points to generate a meaningful diagram
            n_points = len(x)
            if n_points < 4:
                return
            
            try:
                voronoi, area, patch_vertices, xy_hull = self.create_voronoi(x,y)
                if divide_by_area:
                    vals = unwrapped_data / area
                else:
                    vals = unwrapped_data
                
                vtx_list = []
                val_list = []
                for i_pt in range(n_points):
                    pvi = patch_vertices[i_pt]
                    if len(pvi) == 0 or np.isnan(vals[i_pt]):
                        continue
                    vtx_list.append(pvi)
                    val_list.append(vals[i_pt])
                # This sets up the actual polygons, but does not assign values
                pc = collections.PolyCollection(vtx_list,linewidth=0)
                # This assigns the values
                pc.set_array(val_list)
                im = ax.add_collection(pc)
                im.set_clim(clim)
                im_container.append(im)
            except:
                n_failures += 1
            return im
            
        
        im = animate(0)
        cb = plt.colorbar(im,ax=ax,orientation='vertical')
        cb.set_label(label)
        im.set_clim(clim)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ye[0],ye[-1])
        if cmap is not None:
            im.set_cmap(cmap)
        
        ani = matplotlib.animation.FuncAnimation(f,animate,frames=len(data))
        
        plt.close(f)
        if n_failures > 0:
            print(f'{n_failures} of {len(data)} frames could not be plotted')
        # Write the following two lines to then actually show the animation
        # from IPython.display import HTML
        # HTML(ani.to_jshtml())
        
        return ani
    
    def animate_meshed_points(self,quantity='IWC',clim=None,cmap=None,xlim=None,ylim=None,log_color=False):
        import matplotlib.pyplot as plt
        import matplotlib.animation
        from matplotlib import collections
        if quantity.lower() == 'radius':
            clim_min = 0
            data = self.radius
            mult = 1.0e6 # m -> um
            label = 'Radius, µm'
        else:
            raise ValueError(f'Point-mesh animation not available for quantity {quantity}')
        im_args = {}
        if clim is None:
            clim = [clim_min,1.05*mult*max([np.max(i) for i in data])]
            if divide_by_area:
                # Total guess!
                scaling = 1e4
                clim = [clim[0]/scaling,clim[1]/scaling]
            if log_color:
                clim[0] = 1.0e-10
        if log_color:
            from matplotlib.colors import LogNorm
            im_args = {'norm': LogNorm(vmin=clim[0], vmax=clim[1])}
            #n_levels = 101
            pow_lo = np.fix(np.log10(clim[0]))
            pow_hi = np.ceil(np.log10(clim[-1]))
            increment = 0.1
            levels_exp = np.arange(pow_lo,pow_hi+(increment/2),increment)
            levels = np.power(10.0,levels_exp)
        else:
            n_levels = 101
            levels = np.linspace(clim[0],clim[-1],n_levels)
        
        f, ax = plt.subplots()
        ax.set_facecolor(plt.colormaps[cmap](0))
        
        if xlim is None:
            xe = self.x_edge[-1]
            xlim = [xe[0],xe[-1]]
        if ylim is None:
            ye = self.y_edge[-1]
            ylim = [ye[0],ye[-1]]
        
        contour_container = []
        n_failures = 0
        
        def generate_contours(i):
            unwrapped_data = data[i,:] * mult
            x = self.x[i,:]
            y = self.y[i,:]
            keep_data = np.logical_not(np.isnan(x))
            x = x[keep_data]
            y = y[keep_data]
            unwrapped_data = unwrapped_data[keep_data]
            t = self.t[i]
            n_hours = np.floor(t/3600.0)
            n_min = np.floor((t - (n_hours*3600.0))/60.0)
            ax.set_title(f'Time: {n_hours:2.0f}h{n_min:2.0f}m')
            
            for C in contour_container:
                for coll in C.collections: 
                    coll.remove()
            for i_container in range(len(contour_container)):
                contour_container.pop()
            
            n_points = len(x)
            if n_points < 3:
                return
            
            try:
                vals = unwrapped_data
                C = ax.tricontourf(x,y,vals,levels=levels,cmap=cmap,**im_args)
                contour_container.append(C)
            except:
                n_failures += 1
            return C
        
        im = generate_contours(0)
        #im = ax.pcolormesh(xe,self.met.grid.y_edge,current_data,**im_args)
        cb = plt.colorbar(im,ax=ax,orientation='vertical')
        cb.set_label(label)
        im.set_clim(clim)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ye[0],ye[-1])
        if cmap is not None:
            im.set_cmap(cmap)
        
        ani = matplotlib.animation.FuncAnimation(f,generate_contours,frames=len(data))
        
        plt.close(f)
        if n_failures > 0:
            print(f'{n_failures} of {len(data)} frames could not be plotted')
        # Write the following two lines to then actually show the animation
        # from IPython.display import HTML
        # HTML(ani.to_jshtml())
        
        return ani
    
class simulator_obj:
    def __init__(self,grid_opts,met_opts,aerosol_opts,rng_seed=None,dt_default=60.0,
                 share_initial_water=True,init_lognormal=True,lognorm_standard_deviation=1.5,
                 store_point_timeseries: bool=False):
        # Need this to establish the aerosol population
        self.rng = np.random.default_rng(rng_seed)
        
        grid = grid_obj(**grid_opts)
        met = met_obj(grid,**met_opts)
        aerosol_pop = aerosol(**aerosol_opts,rng=self.rng)
        
        # Force all available water to be taken up by just simulating a full hour of growth
        # without allowing the aerosol to settle
        if share_initial_water:
            aerosol_pop.grow(met,3600.0)
        if init_lognormal:
            aerosol_pop.init_lognormal(standard_deviation=lognorm_standard_deviation)
        
        self.met = met
        self.aerosol = aerosol_pop
        self.t = 0
        self.dt_default = dt_default # seconds
        
        # Storing the output - do not initialize yet
        self.history = None
    
    def advance(self,dt=None,subcycle=True,extension_factor=10.0):
        if dt is None:
            dt = self.dt_default
        if self.aerosol.n_clusters > 0:
            dt_sum = 0.0
            dy = np.min(self.met.grid.dy_vec)
            n_subcycles = 0
            while dt_sum < dt and self.aerosol.n_clusters > 0:
                self.aerosol.v = self.aerosol.calc_fall_speed(self.met)
                if subcycle:
                    max_v = np.max(self.aerosol.v)
                    dt_sub = min(dt - dt_sum,dy/max_v)
                else:
                    dt_sub = dt
                # Safety valve - avoid tiny steps (also paranoid about
                # some kind of floating point nonsense here)
                if dt_sub < 1.0e-9:
                    break
                self.aerosol.settle(self.met,dt_sub,recompute_v=False)
                self.check_grid(extension_factor=extension_factor)
                self.aerosol.grow(self.met,dt_sub)
                dt_sum += dt_sub
                n_subcycles += 1
            # Horizontal advection (aerosol and water move together)
            self.aerosol.advect(self.met,dt)
            # Updrafts/subsidence
            if np.abs(self.met.omega) > 0:
                # Get p at aerosol
                p_before = self.met.pressure_sample(self.aerosol.y) * 100.0 # Pa
                delta_p = self.met.omega * dt
                self.met.apply_updraft(dt)
                self.aerosol.y = self.met.pressures_to_altitudes(p_before + delta_p)
            #TODO: Diffusion and turbulent dispersion
        self.t += dt
    
    def run_case(self,dt_store=300,n_hours=12,n_bins=100,verbose=True,store_iwc=True,store_rhi=True,extension_factor=10.0):
        try:
            from tqdm import tqdm
        except:
            # Implement a simple progress indicator
            from time import time
            class tqdm:
                def __init__(self,total,disable=False):
                    self.total = total
                    self.progress = 0
                    self.update_pcg_freq = 10.0
                    self.next_update_pcg = self.update_pcg_freq
                    self.verbose = not disable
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
                
        # Set up the storage object if it doesn't already exist
        next_store = 0
        n_store = int(np.ceil(n_hours * 3600/ dt_store))
        if self.history is None:
            self.history = history_data_obj(self.aerosol,store_point_timeseries=True,n_t=n_store+1)

        with tqdm(total=n_hours*3600,disable=not verbose) as pbar:
            while self.t < 3600 * n_hours:
                t_prev = self.t
                self.advance(extension_factor=extension_factor)
                t = self.t
                if t >= next_store:
                    self.history.store(t,self.aerosol,self.met)
                    next_store += dt_store
                # Halt the simulation if no crystal clusters remain
                if self.aerosol.n_clusters == 0:
                    #self.hist_data = self.hist_data[:len(self.t_stored),:]
                    pbar.update(int(n_hours*3600-t_prev))
                    break
                pbar.update(int(t-t_prev))
        
    def check_grid(self,x_buffer=5.0e3,extension_factor=10,check_rhi=True):
        # x_buffer: minimum distance between the grid edge and the contrail
        # extension_factor: multiple on x_buffer for the grid extension
        
        # Assume that we are OK in the vertical - only check horizontal
        xe = self.met.grid.x_edge
        # Have any aerosol particles reached the edge?
        x = self.aerosol.x
        x_min = np.min(x)
        x_max = np.max(x)
        if check_rhi:
            # Has any water perturbation reached the edge?
            rhi_delta = (np.sum(np.abs(self.met.h2o_molec_density - self.met.h2o_molec_density_background),axis=0)>1e10).nonzero()[0]
            if len(rhi_delta) == 0:
                rhi_x_max = x_max
                rhi_x_min = x_min
            else:
                rhi_x_max = xe[rhi_delta[-1]+1]
                rhi_x_min = xe[rhi_delta[0]]
            expand_right = max(rhi_x_max,x_max) >= xe[-1] - x_buffer
            expand_left = min(rhi_x_min,x_min) <= xe[0] + x_buffer
        else:
            expand_right = x_max >= xe[-1] - x_buffer
            expand_left = x_min <= xe[0] + x_buffer
        if not (expand_right or expand_left):
            return
        # If we got here, we have some expanding to do!
        # Fortunately there's only one 2D field: water vapour
        h2o_old = self.met.h2o_molec_density.copy()
        x_range = [self.met.grid.x_edge[0],self.met.grid.x_edge[-1]]
        # How many more cells would the buffer be?
        # We need this to be an integer so that the old edges align
        dx = self.met.grid.dx
        n_new = int(np.ceil(extension_factor*x_buffer/dx))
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
        # Regenerate the "background" H2O field
        self.met.h2o_molec_density_background = np.tile(self.met.h2o_1D[:,None],(1,self.met.grid.nx))
        # Reset the advection arrays
        self.met.stored_dt = None
        self.met.reset_rhi()

def setup_case(p_flight=200.0,shear=2.0e-3,dx=100,dy=10,layer_depth=1000,rng_seed=None,
               diffusion_limited=True,use_predictor_corrector_for_growth=True,
               n_crystal_clusters: int=int(1e3),r_init: float=1.0e-9,
               time_step: float=300.0, reference_temperature: float=200.0,
               layer_rhi: float=110.0, subsat_rhi: float=40.0,
               soot_ei: float=2.8e14, lapse_rate: float=-9.8,
               plume_depth: float=300, plume_width: float=100,
               share_initial_water: bool=True,
               sinking_loss_factor=0.0,init_lognormal=True,
               lognorm_standard_deviation=1.5,
               flight_velocity: float=250.0,
               fuel_rate: float=3.0, updraft_cm_s: float=0.0,
               sanity_check: bool=True,
               store_point_timeseries: bool=False):
    x_range = [-1500,1500]
    y_range = [min(-1.2 * layer_depth,-1*(500+layer_depth)),200]
    #soot_ei = 2.8e14 # particles/kg
    #flight_velocity = 250.0 # m/s
    #fuel_rate = 3.0 # kg/s
    ei_h2o = 1.25 # kg H2O/kg water
    fuel_water = ei_h2o * fuel_rate / flight_velocity
    #sinking_loss_factor = 0.0 # Loss due to vortex sinking
    n_crystals = soot_ei * (1.0-sinking_loss_factor) * fuel_rate / flight_velocity # crystals/m
    n_clusters = int(n_crystal_clusters) # Number of crystal clusters to track

    # Add fuel water and recompute r_init
    m_init = ((4.0/3.0) * np.pi * 997.0 * r_init * r_init * r_init) + (fuel_water/n_crystals)
    r_init_modified = np.cbrt(3.0*m_init/(4.0*np.pi*997.0))

    if sanity_check:
        assert lapse_rate < 0, f'Positive lapse rate ({lapse_rate} K/km)'
        assert np.abs(lapse_rate) < 50, f'Lapse rate too large ({lapse_rate} K/km)'
    grid_opts = dict(x_range=x_range, dx=dx, y_range=y_range, dy=dy)
    met_opts = dict(p_ref=p_flight,T_ref=reference_temperature,lapse=lapse_rate,
                  layer_depth=layer_depth,layer_rhi=layer_rhi,subsat_rhi=subsat_rhi,
                  shear=shear, updraft_cm_s=updraft_cm_s)
    aerosol_opts = dict(n_crystals=n_crystals,plume_width=plume_width,plume_depth=plume_depth,
                        n_clusters=n_clusters,diffusion_limited=diffusion_limited,
                        use_predictor_corrector_for_growth=use_predictor_corrector_for_growth,
                        r_init=r_init_modified,y_boundary=y_range[0])
    return simulator_obj(grid_opts,met_opts,aerosol_opts,rng_seed=rng_seed,dt_default=time_step,
                         share_initial_water=share_initial_water,init_lognormal=init_lognormal,
                         lognorm_standard_deviation=lognorm_standard_deviation,
                         store_point_timeseries=store_point_timeseries)
