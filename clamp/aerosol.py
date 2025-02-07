import numpy as np
import os
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro

# Explicitly simulate crystal clusters
class aerosol:
    density = 997.0 # kg/m3
    __mass_factor = density * np.pi * 4.0 / 3.0
    def __init__(self,n_crystals,plume_width,plume_depth,n_clusters=1e3,r_init=1.0e-9,
                 diffusion_limited=True,use_predictor_corrector_for_growth=True,
                 y_boundary=-np.inf,rng=None,use_kelvin_effect=False):
        # Kelvin effect is off by default as it matters most:
        #  a) during vortex sinking; and
        #  b) when particles compete in late contrail life.
        # However, on a), we initialize the model _after_ vortex sinking,
        # capturing the relevant effect as a reduction in the ice crystal
        # number effective EI. Meanwhile we typically have sparsely-distributed
        # superparticles in late contrail life, making it tricky to represent
        # competition although it may be possible to compensate by having
        # new particles spawn when there are too few per m3?).
        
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
        self.kelvin_effect = use_kelvin_effect
        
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
        if self.kelvin_effect:
            # Defined in http://www.atmos-chem-phys.net/20/3209/2020/
            T_critical = 647.096 # K
            mu = 1.256 # universal critical exponent
            B = 0.2358 # N/m
            b = -0.625 # unitless
            rho_ice = 997.0 # kg/m3
            tau = 1.0 - (T/T_critical)
            surface_tension = B*np.power(tau,mu)*(1.0 + b*tau)
            a_k = 2.0 * surface_tension / (rho_ice * R_water * T)
            kelvin_term = np.where(radius > 1.0e-15,1.0 - np.exp(a_k/radius),0.0)
            supersaturation = supersaturation + kelvin_term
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