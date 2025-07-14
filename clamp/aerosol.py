import numpy as np
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro

import scipy.spatial
import matplotlib.path
import scipy.integrate as sci_int

import scipy.sparse

R_water = R_universal / molar_mass_water

sparse_aerosol=True

# Explicitly simulate crystal clusters
class aerosol:
    def __init__(self,n_crystals=int(1e9),plume_width=60,plume_depth=500,n_clusters=1e3,r_init=1.0e-9,
                 y_boundary=-np.inf,rng=None,use_kelvin_effect=False,allow_settling=True,mesh_init=False,
                 n_clusters_max=1e5,habit='droxtal',ode_solver='RK23',ode_atol=None,ode_rtol=None,
                 ode_max_step=None,assignment_approach: int=2,yx_scaling: float=5.0,
                 **kwargs):
        # Kelvin effect is off for most of the simulation as it matters most:
        #  a) during vortex sinking; and
        #  b) when particles compete in late contrail life.
        # However, on a), we initialize the model _after_ vortex sinking,
        # capturing the relevant effect as a reduction in the ice crystal
        # number effective EI. Meanwhile we typically have sparsely-distributed
        # superparticles in late contrail life, making it tricky to represent
        # competition although it may be possible to compensate by having
        # new particles spawn when there are too few per m3?). The Kelvin
        # effect calculation is also much slower than the standard calculation.
        # Instead, as long as the user specifies a log-normal distribution, the
        # vortex sinking losses are applied specifically to the smallest particles
        # to approximate the spectral ripening effect.
        
        # Constants
        self.density = 997.0 # kg/m3
        self._mass_factor = self.density * np.pi * 4.0 / 3.0
        self._mass_factor_cbrt = np.cbrt(self._mass_factor)
        
        # Create an RNG if one is not suppled
        if rng is None or isinstance(rng,int):
            rng = np.random.default_rng(rng)
        
        # Store for later use
        self.rng = rng
        
        # For testing only
        self.allow_settling = allow_settling
        
        # Store these for reconstruction
        self.mesh_init = mesh_init
        self.plume_width = plume_width
        self.plume_depth = plume_depth

        # Should points be evenly (True) or randomly (False) spread?
        if mesh_init:
            # Need to slightly adjust the number of clusters if not a perfect square
            nxny = int(round(np.sqrt(n_clusters)))
            n_clusters = int(nxny*nxny)
            spacing = np.linspace(0,1,nxny)
            x_norm, y_norm = np.meshgrid(spacing,spacing)
            x_norm = x_norm.flatten()
            y_norm = y_norm.flatten()
        else: 
            x_norm = rng.random(int(n_clusters))
            y_norm = rng.random(int(n_clusters))
        
        # Ice crystals per meter represented by each cluster
        cluster_size = n_crystals/n_clusters
        n_clusters_max_int = int(max(n_clusters,n_clusters_max))
        n_clusters_init_int = int(n_clusters)
        
        # These fields change during the simulation in value and size
        self.n_clusters = n_clusters_init_int
        self.cluster_ids = np.arange(n_clusters_init_int)
        self.crystals_per_cluster = np.zeros(n_clusters_init_int) + cluster_size
        
        self.radius = np.zeros(n_clusters_init_int) + r_init # 1 nm initial size
        
        # Assign the cluster initial locations
        self.x = (x_norm - 0.5) * plume_width # Evenly distributed either side of zero
        self.y = (y_norm - 1.0) * plume_depth # Start from flight altitude
        
        # Aerosol which goes below this point is treated as instantly evaporated
        self.y_boundary = y_boundary
        
        # Track the next available index for point insertion
        self.n_spawned = n_clusters_init_int
        
        # Keep these for future reference
        self.n_clusters_max = n_clusters_max_int
        self.n_clusters_initial = n_clusters_init_int
        self.x_init = self.x.copy()
        self.y_init = self.y.copy()
        self.kelvin_effect = use_kelvin_effect
        self.share_saturation = True
        
        # Indices indicating which velocity calculation to use
        self.id_stokes = 0
        self.id_heymsfield = 1
        self.velocity_calculation = self.id_stokes
        
        # Set the habit for fall speed and growth calculations
        self.update_habit(habit)

        self.assignment_approach = assignment_approach # Exclusive assignment, nearest-neighbour
        self.ode_solver = ode_solver # Recommend either RK23 or RK45
        self.ode_modifiers = []
        self.ode_atol = ode_atol
        self.ode_rtol = ode_rtol
        self.ode_max_step = ode_max_step
        
        # yx_scaling dictates how much more we care about y separation than x separation
        # if yx_scaling is 1, then we weight them equally. However, if (say) yx_scaling
        # is 2, then a separation of 20 m vertically is treated as equivalent to a 
        # separation of 40 m horizontally. This biases the grid assignment to encourage
        # formation of layers, on the basis that conditions are more likely to be
        # homogeneous in the x-direction.
        self.yx_scaling = yx_scaling

        # If negative values are found, should the simulation proceed (taking the deficit
        # from the contrail) or fail?
        self.allow_negative_values = False

        # Clear pre-calculated quantities
        self.clear()
    
    @property
    def name(self):
        return 'aerosol'
    
    @property
    def config(self):
        '''Returns configuration data necessary to rebuild the object.
        '''
        config = {}
        for key in ['allow_settling','allow_negative_values','yx_scaling','ode_atol','ode_rtol',
                    'ode_max_step','ode_modifiers','ode_solver','assignment_approach','habit',
                    'velocity_calculation','n_clusters','mesh_init','y_boundary']:
            config[key] = getattr(self,key)
        return config
    
    def update_habit(self,habit,aux_factor=None):
        habit_l = habit.lower()
        self.habit = habit_l
        if habit_l == 'droxtal':
            # Treat droxtals like spheres
            self.capacitance_factor = 1.0
            self.velocity_calculation = self.id_stokes
            self.aspect_ratio = 1.0
            self.max_radius_factor = 1.0
        elif habit_l == 'sphere':
            self.capacitance_factor = 1.0
            self.velocity_calculation = self.id_stokes
            self.aspect_ratio = 1.0
            self.max_radius_factor = 1.0
        elif habit_l == 'hex_column':
            # Need the aspect ratio A = L/2a (where a is the
            # half-width of the column and L is the length)
            A = np.nan if aux_factor is None else aux_factor
            # First need to convert the effective radius of the crystal as a 
            # sphere into the face half-width "a". This is obviously a function
            # of A, the aspect ratio.
            radius_conversion = np.cbrt(4.0*np.pi/(9.0*np.sqrt(3)*A))
            # Formula is Eqn 3 of Westbrook et al. 2008 (https://doi.org/10.1175/2007JAS2315.1)
            self.capacitance_factor = radius_conversion*0.58*(1.0+0.95*np.power(A,0.75))
            self.velocity_calculation = self.id_heymsfield
            self.aspect_ratio = A
            self.max_radius_factor = 1.0
            raise ValueError(f'Habit "{habit}" lacks aspect ratio and max radius data')
        elif habit_l == 'plate':
            self.capacitance_factor = 2.0/np.pi
            self.velocity_calculation = self.id_heymsfield
            self.aspect_ratio = np.nan
            self.max_radius_factor = np.nan
            raise ValueError(f'Habit "{habit}" lacks aspect ratio and max radius data')
        else:
            raise ValueError(f'Habit {habit} not recognized.')
    
    @property
    def mass(self):
        # mass per CRYSTAL in a cluster
        r = self.radius
        return r * r * r * self._mass_factor
    
    @property
    def cluster_mass(self):
        # mass per CLUSTER of crystals
        return self.mass * self.crystals_per_cluster
    
    @property
    def surface_area(self):
        # surface area of crystals in m2, by cluster
        r = self.radius
        return 4.0 * np.pi * r * r * self.crystals_per_cluster
    
    @property
    def surface_area_total(self):
        return np.sum(self.surface_area)
    
    # Methods
    def calc_fall_speed(self,met):
        T = met.temperature_sample(self.y)
        rho = met.density_sample(self.y,T=T,p=None)
        dyn_visc = met.viscosity_sample(self.y,T)
        if self.velocity_calculation == self.id_stokes:
            v = atm_physics.stokes_fall_speed(T,dyn_visc,self.radius,rho,self.density)
        elif self.velocity_calculations == self.id_heymsfield:
            v = atm_physics.heymsfield_fall_speed(T,dyn_visc,self.mass,self.radius*self.max_radius_factor,rho,self.crystal_aspect_ratio)
        else:
            raise ValueError('Unknown velocity calculation.')
        return v
    
    def settle(self,met,dt,recompute_v=True):
        if self.n_clusters <= 0:
            return
        if recompute_v:
            self.v = self.calc_fall_speed(met)
        # Check here so that v is still recomputed
        if self.allow_settling:
            self.y -= self.v*dt
        self.clear()
    
    def advect(self,met,dt):
        if self.n_clusters <= 0:
            return
        v = met.wind_sample(self.y)#self.y * met.shear
        self.x += v*dt
        # Also need to advect water vapor (!)
        met.advect_h2o(dt)
        self.clear()

    def init_lognormal(self,standard_deviation=1.2,vortex_loss_fraction=0.0,apply_spectral_ripening=True):
        '''Apply a log-normal MASS distribution to the aerosol population.
        Take the current total mass, crystal count, and cluster count
        to define the distribution. Each cluster will still have
        the same number of crystals, but the radii will be defined
        to ensure that the log-normal distribution is respected.
        We are following here Unterstrasser and Sölch 2010 (hereafter
        US2010), who defined a normal distribution of number with
        respect to crystal mass rather than crystal radius.
        standard_deviation -- geometric standard deviation in mass (sigma in Equation 2 of US2010)
        vortex_loss_fraction -- fraction of smallest ice crystals to cull (Kelvin effect approximation)
        '''
        import scipy.special

        print(' '.join(['WARNING'] * 10))
        print('DISABLING spectral ripening for test purposes')
        apply_spectral_ripening = False
        print('FORCING no vortex sinking loss')
        vortex_loss_fraction = 0.0
        print('DOWNSCALING mass to match US2010 mean radius')
        temp_factor = 1.0
        temp_factor = 0.028
        print(f'Standard deviation parameter S is {standard_deviation:.2f}')
        print(' '.join(['WARNING'] * 10))

        total_mass = np.sum(self.cluster_mass) * temp_factor
        # Properties of the number distribution
        log_SDm_n = np.log(standard_deviation)
        print(f'ln(S) = {log_SDm_n:.4f}; S = {standard_deviation:.4f}')
        N_0 = np.sum(self.crystals_per_cluster)
        V_0 = total_mass / self.density
        print(f'N0,V0,M0,D0: {N_0:.5e}, {V_0:.5e}, {total_mass:.5e}, {np.cbrt(V_0*6.0/(N_0*np.pi))*1.0e6:.2f} um))')
        # Equation 3 of US 2010
        mean_mass = total_mass / N_0
        width_param = np.exp(log_SDm_n*log_SDm_n)
        # The geometric mean mass (m0 in US2010) takes the role of the median
        # radius in a standard size distribution
        m0 = mean_mass / np.sqrt(width_param)
        mu0 = np.log(m0)
        # Precalculated factors
        sqrt2 = np.sqrt(2.0)

        def vol_cdf(log_m):
            arg = (log_m - (mu0+log_SDm_n*log_SDm_n))/log_SDm_n
            return 0.5*(1.0+scipy.special.erf(arg/sqrt2))

        if True:
            # Upper radius (starts at zero, obviously). Don't actually need this!
            #r_upper = 0.0
            # Fraction of the number size distribution below the upper radius
            n_upper = 0.0
            # Fraction of the volume (i.e. mass) size distribution below the upper radius
            #v_upper = 0.0 
            # Total fraction not excluded from the calculation
            n_included = max(0.0,min(1.0,1.0 - vortex_loss_fraction))
            if n_included < 1.0:
                n_upper = 1.0 - n_included
                # Mass of the nth crystal
                mu_upper = sqrt2 * log_SDm_n * scipy.special.erfinv(2.0*n_upper-1) + mu0
                mass_upper = vol_cdf(mu_upper)
                # How much of the PDF are we actually using? We need this because
                # we still want to capture all the volume - but we will only use
                # a portion of the CDF.
                mass_in_distribution = 1.0 - mass_upper
            else:
                mass_in_distribution = 1.0
                mu_upper = -np.inf
                mass_upper = 0.0
            self.crystals_per_cluster *= n_included
            n_bounds = np.linspace(1.0-n_included,1.0,self.n_clusters+1)
            max_density = 0.0 # dn/dlnr
            for i_cluster in range(self.n_clusters):
                mass_lower = mass_upper # f_v,l
                n_upper = n_bounds[i_cluster+1]
                mu_lower = mu_upper # Not strictly needed
                mu_upper = sqrt2 * log_SDm_n * scipy.special.erfinv(2.0*n_upper-1) + mu0
                mass_upper = vol_cdf(mu_upper)
                mass_cluster = mass_upper - mass_lower
                mass_adjusted = mass_cluster / mass_in_distribution
                v_per_crystal = mass_adjusted * V_0 / (self.crystals_per_cluster[i_cluster])
                new_radius = np.cbrt(3.0*v_per_crystal/(4.0*np.pi))
                self.radius[i_cluster] = new_radius

                r_lower = np.cbrt(3.0*np.exp(mu_lower)/(4.0*np.pi*self.density))
                r_upper = np.cbrt(3.0*np.exp(mu_upper)/(4.0*np.pi*self.density))
                dn_dlnr = self.crystals_per_cluster[i_cluster]/(np.log(r_upper)-np.log(r_lower))
                if dn_dlnr > max_density:
                    mode_r = [r_lower,new_radius,r_upper]
                    max_density = dn_dlnr
            print(f'Max r/r/r: {mode_r[0]*1.0e6:12.4f}/{mode_r[1]*1.0e6:12.4f}/{mode_r[2]*1.0e6:12.4f}')

    def init_lognormal_radius(self,standard_deviation=1.2,vortex_loss_fraction=0.0,apply_spectral_ripening=True):
        '''Apply a log-normal RADIUS distribution to the aerosol population.
        Take the current total mass, crystal count, and cluster count
        to define the distribution. Each cluster will still have
        the same number of crystals, but the radii will be defined
        to ensure that the log-normal distribution is respected.
        This only works when all the clusters have the same crystal count!
        standard_deviation -- geometric standard deviation (sigma in Equation 2 of Unterstrasser and Sölch 2010, S in Grainger's description)
        vortex_loss_fraction -- fraction of smallest ice crystals to cull (Kelvin effect approximation)
        '''
        import scipy.special

        print(' '.join(['WARNING'] * 10))
        print('DISABLING spectral ripening for test purposes')
        apply_spectral_ripening = False
        print('DOWNSCALING mass to match US2010 mean radius')
        temp_factor = 1.0
        temp_factor = 0.3
        print(f'Standard deviation parameter S is {standard_deviation:.2f}')
        print(' '.join(['WARNING'] * 10))

        total_mass = np.sum(self.cluster_mass) * temp_factor
        # Properties of the number distribution
        # sigma_l here is ln(S) in Grainger, or ln(sigma) in Unterstrasser and Solch (2010)
        sigma_l = np.log(standard_deviation)
        print(f'Sigma = {sigma_l:.4f}; SD = {standard_deviation:.4f}')
        N_0 = np.sum(self.crystals_per_cluster)
        V_0 = total_mass / self.density
        r_median = np.cbrt(3.0 * V_0/(4.0 * np.pi * N_0 * (np.exp(9.0*sigma_l*sigma_l/2.0))))
        r_mode = r_median * np.exp(-1.0 * (sigma_l*sigma_l))
        print(f'Median radius: {r_median*1.0e6:.5f} um; mode radius: {r_mode*1.0e6:.5f}')
        mean_mass = total_mass / N_0
        width_param = np.exp(sigma_l*sigma_l)
        geometric_mean_mass = mean_mass / np.sqrt(width_param)
        print(f'Mean mass: {mean_mass*1.0e12:.6f}; geometric mean mass m0: {geometric_mean_mass*1.0e12:.6f} ng')
        mu_l = np.log(r_median) # Equation 32 of Grainger
        # Properties of the volume distribution
        sigma_v = sigma_l
        # Precalculated factors
        sqrt2 = np.sqrt(2.0)
        offset = sigma_l * 3.0 / sqrt2
        mu_v = mu_l + (3.0*sigma_l*sigma_l)

        if True:
            # Upper radius (starts at zero, obviously). Don't actually need this!
            #r_upper = 0.0
            # Fraction of the number size distribution below the upper radius
            n_upper = 0.0
            # Fraction of the volume (i.e. mass) size distribution below the upper radius
            v_upper = 0.0 
            # Total fraction not excluded from the calculation
            #n_included = 1.0 - vortex_loss_fraction
            n_included = 1.0
            if n_included < 1.0:
                n_upper = 1.0 - n_included
                mu_upper = sqrt2 * sigma_l * scipy.special.erfinv(2.0*n_upper-1)+mu_l
                arg = (mu_upper - mu_v)/(sqrt2*sigma_v)
                v_upper = 0.5*(1.0 + scipy.special.erf(arg))
                # How much of the PDF are we actually using? We need this because
                # we still want to capture all the volume - but we will only use
                # a portion of the CDF.
                v_in_distribution = 1.0 - v_upper
            else:
                v_in_distribution = 1.0
                mu_upper = -np.inf
            self.crystals_per_cluster *= n_included
            n_per_cluster = n_included / self.n_clusters
            n_bounds = np.linspace(1.0-n_included,1.0,self.n_clusters+1)
            max_density = 0.0 # dn/dlnr
            max_density_radius = None
            for i_cluster in range(self.n_clusters):
                v_lower = v_upper # f_v,l
                n_upper = n_bounds[i_cluster+1]
                mu_lower = mu_upper # Not strictly needed
                mu_upper = sqrt2 * sigma_l * scipy.special.erfinv(2.0*n_upper-1)+mu_l
                arg = (mu_upper - mu_v)/(sqrt2*sigma_v)
                v_upper = 0.5*(1.0 + scipy.special.erf(arg))
                v_cluster = v_upper - v_lower
                v_adjusted = v_cluster / v_in_distribution
                v_per_crystal = v_adjusted * V_0 / self.crystals_per_cluster[i_cluster]
                new_radius = np.cbrt(3.0*v_per_crystal/(4.0*np.pi))
                self.radius[i_cluster] = new_radius
                dn_dlnr = self.crystals_per_cluster[i_cluster]/(mu_upper-mu_lower)
                if dn_dlnr > max_density:
                    mode_r = [np.exp(mu_lower),new_radius,np.exp(mu_upper)]
                    max_density = dn_dlnr
            print(f'Max r/r/r: {mode_r[0]*1.0e6:12.4f}/{mode_r[1]*1.0e6:12.4f}/{mode_r[2]*1.0e6:12.4f}')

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
    
    @staticmethod
    def calc_growth_rate_prefactors(p,T,e_sat,kelvin_effect,alpha=0.5):
        # Calculate the prefactors for crystal growth rate based on
        # quantities which will remain constant over the course of a
        # single time step. Returns two quantities:
        #    1. Growth prefactor. If this is multiplied by the crystal
        #       capacitance (radius for a sphere) in meters and local
        #       supersaturation (e.g. 0.1 for RHi=110%), the result is
        #       the crystal growth rate in kg/s (per crystal).
        #    2. Critical radius (a_k) in meters for the Kelvin effect.
        #       To apply the Kelving effect, add 1 - exp(a_k/radius) 
        #       to the supersaturation before calculating the growth
        #       rate.
        T_C = T-273.15
        # Thermal conductivity of air, W/m/K
        K = 2.4058e-2 * (1.0 + 0.00317*T_C - 2.1e-6*T_C*T_C)
        # Using Pruppacher and Klett 1997, with p0 = 1e5 Pa = 1e3 hPa
        h2o_diffusivity = 1.0e-4 * 0.211 * (1e3/p) * np.power(T/273.15,1.94) #cm2/s -> m2/s
        e_sat_Pa = e_sat * 100.0
        # Lohmann, Lüönd, and Mahrt eq 8.11 (2022 edition)
        fdi = R_water * T / (h2o_diffusivity * e_sat_Pa)
        Ls = atm_physics.latent_heat_sublimation(T)
        fki = (Ls/(K*T)) * ((Ls/(R_water*T))-1.0)
        #supersaturation = rhi - 1.0
        
        # For Kelvin effect calculations
        # Don't waste cycles on this calculation if not necessary
        if kelvin_effect:
            # Defined in http://www.atmos-chem-phys.net/20/3209/2020/
            T_critical = 647.096 # K
            mu = 1.256 # universal critical exponent
            B = 0.2358 # N/m
            b = -0.625 # unitless
            rho_ice = 997.0 # kg/m3
            tau = 1.0 - (T/T_critical)
            surface_tension = B*np.power(tau,mu)*(1.0 + b*tau)
            a_k = 2.0 * surface_tension / (rho_ice * R_water * T)
        else:
            a_k = np.zeros(p.shape)
        # a_k is a critical radius, and used to adjust the effective supersaturation:
        #kelvin_term = np.where(radius > 1.0e-15,1.0 - np.exp(a_k/radius),0.0)
        #supersaturation = supersaturation + kelvin_term
        return alpha * 4.0 * np.pi / (fki + fdi), a_k
    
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
        self.crystals_per_cluster = self.crystals_per_cluster[live]
        self.n_clusters = len(self.x)
        self.cluster_ids = self.cluster_ids[live]
        self.clear()
    
    def clear(self):
        self._tri = None
        self._points = None
        self._points_scaled = None
        self._hull = None
        self._tree = None
        self.grid_mapping = None

        self.__iwc_grid = None
        self.__number_density = None
        self.__r_grid = None
        self.__area_grid = None
        self.__cell_assignments = None
        self.__idx_1d_unique = None
    
    def scale_crystal_count(self,scaling_factor):
        # Scale crystal numbers while preserving mass
        mass_per_crystal_new = self.mass / scaling_factor
        self.radius = np.cbrt(mass_per_crystal_new)/self._mass_factor_cbrt
        self.crystals_per_cluster *= scaling_factor

    # Avoid needless computations by storing private versions of variables which
    # are costly to compute. These variables are ONLY affected by the number and
    # location of clusters - so they need to be cleared whenever clusters are
    # culled or when they move.
    @property
    def points(self):
        if self._points is None:
            self._points = np.c_[self.x,self.y] #xy
        return self._points
    
    @property
    def points_scaled(self):
        if self._points_scaled is None:
            self._points_scaled = np.c_[self.x,self.y*self.yx_scaling]
        return self._points_scaled
    
    @property
    def tree(self):
        if self._tree is None:
            self._tree = scipy.spatial.KDTree(self.points_scaled)
        return self._tree
    
    @property
    def hull(self):
        if self.n_clusters < 3:
            return None
        if self._hull is None:
            try:
                self._hull = scipy.spatial.ConvexHull(self.points,incremental=False)
            except:
                # Randomly perturb points if we end up with colinearity
                self._hull = scipy.spatial.ConvexHull(self.points,incremental=False,qhull_options='QJ')
        return self._hull
    
    @property
    def tri(self):
        if self.n_clusters < 3:
            return None
        if self._tri is None:
            self._tri = scipy.spatial.Delaunay(self.points)
        return self._tri
    
    def assign_grid(self,grid):
        n_cells = grid.nx * grid.ny
        grid_xy = np.zeros((n_cells,2))
        grid_x, grid_y = np.meshgrid(grid.x_mid,grid.y_mid)
        grid_xy[:,0] = grid_y.ravel()
        grid_xy[:,1] = grid_x.ravel()
        mapping_1d = self.tri.find_simplex(grid_xy)
        in_contrail = mapping_1d >= 0
        self.grid_mapping = np.zeros((grid.ny,grid.nx)) + np.nan
        self.grid_mapping.flat[in_contrail] = mapping_1d[in_contrail]
    
    def in_contrail(self,x,y):
        # Find out which of a set of points lies within the convex
        # hull of the contrail
        if self.n_clusters < 3:
            return np.full(x.shape,False)
        hull = self.hull
        xy_hull = self.points[hull.vertices,:]
        hullpath = matplotlib.path.Path(xy_hull)
        xy = np.c_[x.ravel(),y.ravel()]
        return np.reshape(hullpath.contains_points(xy),x.shape)
    
    def clusters_per_cell(self,grid):
        count_grid = np.zeros((grid.ny,grid.nx))
        x_idx = self.x_idx(grid)
        y_idx = self.y_idx(grid)
        cluster_parents = np.zeros(self.n_clusters,int)
        cluster_parents = y_idx * grid.nx + x_idx
        for i in range(self.n_clusters):
            count_grid[y_idx[i],x_idx[i]] += 1
        return count_grid, cluster_parents
    
    # This version maps crystals evenly
    def map_to_iwc(self,grid):
        # Returns ice water content, gridded, in kg/m3
        if self.__iwc_grid is None:
            # Update the ice water content grid
            self.__iwc_grid = np.zeros((grid.shape))
            # No assignment if we're down to 2 clusters (no hull!)
            if self.n_clusters >= 3:
                if self.__cell_assignments is None:
                    cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
                else:
                    cell_assignments = self.__cell_assignments
                    idx_1d_unique = self.__idx_1d_unique
                area_1d = grid.area.ravel()[idx_1d_unique]
                cluster_area = cell_assignments @ area_1d # Summed area for each cluster -> A_k, Nx1
                self.__iwc_grid.ravel()[idx_1d_unique] = cell_assignments.transpose() @ (self.cluster_mass/cluster_area)
        return self.__iwc_grid
    
    def map_to_area_grid(self,grid):
        # Returns crystal surface area, gridded, in m2/m3
        if self.__area_grid is None:
            self.__area_grid = np.zeros((grid.shape))
            # No assignment if we're down to 2 clusters (no hull!)
            if self.n_clusters >= 3:
                if self.__cell_assignments is None:
                    cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
                else:
                    cell_assignments = self.__cell_assignments
                    idx_1d_unique = self.__idx_1d_unique
                area_1d = grid.area.ravel()[idx_1d_unique]
                cluster_area = cell_assignments @ area_1d # Summed area for each cluster -> A_k, Nx1
                self.__area_grid.ravel()[idx_1d_unique] = cell_assignments.transpose() @ (self.surface_area/cluster_area)
        return self.__area_grid
    
    def map_to_number_density(self,grid):
        # Returns number density, gridded, in #/m3
        if self.__number_density is None:
            self.__number_density = np.zeros((grid.shape))
            # No assignment if we're down to 2 clusters (no hull!)
            if self.n_clusters >= 3:
                if self.__cell_assignments is None:
                    cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
                else:
                    cell_assignments = self.__cell_assignments
                    idx_1d_unique = self.__idx_1d_unique
                area_1d = grid.area.ravel()[idx_1d_unique]
                cluster_area = cell_assignments @ area_1d # Summed area for each cluster -> A_k, Nx1
                self.__number_density.ravel()[idx_1d_unique] = cell_assignments.transpose() @ (self.crystals_per_cluster/cluster_area)
        return self.__number_density
    
    def map_to_radius_grid(self,grid):
        # Returns crystal radius, gridded, in m
        if self.__r_grid is None:
            self.__r_grid = np.zeros((grid.shape))
            # No assignment if we're down to 2 clusters (no hull!)
            if self.n_clusters >= 3:
                if self.__cell_assignments is None:
                    cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
                else:
                    cell_assignments = self.__cell_assignments
                    idx_1d_unique = self.__idx_1d_unique
                area_1d = grid.area.ravel()[idx_1d_unique]
                self.__r_grid.ravel()[idx_1d_unique] = cell_assignments.transpose() @ self.radius
        return self.__r_grid
    
    def grow(self,met,dt):
        if self.n_clusters <= 0:
            return
        
        cluster_mass = self.cluster_mass # kg per cluster
        grid = met.grid
        cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
        
        n_cells = idx_1d_unique.size
        n_vars = n_cells + self.n_clusters
        
        # Extract the met values in each grid cell (NOT at each particle)
        y_idx = idx_1d_unique // grid.nx
        x_idx = idx_1d_unique - (grid.nx * y_idx)
        y_cells = grid.y_mid[y_idx]
        p_cells = met.p_mid_2D.ravel()[idx_1d_unique] # hPa
        T_cells = met.temperature_sample(y_cells) # K
        e_sat_cells = 0.01 * met.p_sat_ice[y_idx] # Only varies with altitude; is in Pa, not hPa so convert
        rhi_cells = met.relative_humidity_ice.flat[idx_1d_unique] # Fraction
        
        # Calculate the unchanged prefactors which can be reused for every re-evaluation
        growth_prefactor, a_k = self.calc_growth_rate_prefactors(p_cells,T_cells,e_sat_cells,self.kelvin_effect,alpha=0.5) # f_j, Mx1
        
        area_1d = grid.area.ravel()[idx_1d_unique]    
        
        # Constant factors
        # N = number of clusters
        # M = number of participating cells
        #capacitance = self.radius # Ci, Nx1
        cluster_area = cell_assignments @ area_1d # Summed area for each cluster -> A_k, Nx1
        zeta_factor = (T_cells/(area_1d*e_sat_cells*100.0)) * R_water # gives RHi when multipled by mass per unit length -> zeta_j, Mx1
        alpha_factor = (1.0/self._mass_factor_cbrt) * np.power(self.crystals_per_cluster,2.0/3.0) / cluster_area # Does not change with each iteration
        beta_factor = area_1d * growth_prefactor # Does not change with each iteration
        B_factor = cell_assignments @ beta_factor
        beta_zeta = beta_factor * zeta_factor

        # Slightly repetitive
        radius_factor = 1.0/(self._mass_factor_cbrt*np.cbrt(self.crystals_per_cluster))
        
        # y is expressed in kg of water to facilitate the conservation equation
        y = np.zeros(n_vars)
        y[:n_cells] = met.h2o_mass.flat[idx_1d_unique]
        y[n_cells:] = cluster_mass
        
        if self.kelvin_effect:
            growth_sys = growth_system(n_cells,self.n_clusters,alpha_factor,beta_factor,zeta_factor,
                                       a_k,radius_factor,cell_assignments)
            rhs = growth_sys.rhs
        else:
            def rhs(t,y):
                # Calculate the rate of change of cell and cluster water mass in kg/s
                cluster_mass = y[n_cells:] # kg per cluster
                cell_mass = y[:n_cells] # kg per cell
                # If the cluster mass has gone negative that's not necessarily fatal, but you
                # end up with a non-physical source term. Using the absolute value ensures that
                # overshoot past zero results in mass being (proportionately) transferred
                # Any remaining mass deficit will be taken from the cell mass afterwards.
                cluster_mass_cbrt = np.abs(np.cbrt(cluster_mass))

                # If the negative radius is allowed, you get the following:
                # -ve radius, subsat   --> dmdt cluster +ve, dmdt cell -ve << PROBLEM - DIVERGENT
                # -ve radius, supersat --> dmdt cluster -ve, dmdt cell +ve << PROBLEM - DIVERGENT
                # +ve radius, subsat   --> dmdt cluster -ve, dmdt cell +ve
                # +ve radius, supersat --> dmdt cluster +ve, dmdt cell -ve

                # By forcing use of the absolute radii, subsaturation still results in "shrinkage"
                # but more importantly supersaturation can result in recovery of a cluster. This is
                # important when a cluster is transiently forced below zero mass by an excessive
                # time step length!
                
                bmz = beta_zeta * cell_mass
                # Rate of change of CLUSTER mass (not crystal mass!) per second
                dmdt_clusters = alpha_factor * cluster_mass_cbrt * ((cell_assignments @ bmz) - B_factor)
                # Rate of change of cell water mass per second
                dmdt_cells = beta_factor * (1.0 - cell_mass * zeta_factor) * (cell_assignments.transpose() @ 
                                                                                    (alpha_factor*cluster_mass_cbrt))
                dmdt = np.concatenate([dmdt_cells,dmdt_clusters])
                return dmdt
            
        solver_args = {}
        
        # Relative and absolute tolerances for the ODE integrator
        if self.ode_rtol is not None:
            solver_args['rtol'] = self.ode_rtol
        if self.ode_atol is not None:
            solver_args['atol'] = self.ode_atol
        if self.ode_max_step is not None:
            solver_args['max_step'] = self.ode_max_step
        
        #starting_step_min=10.0
        starting_step_min=np.inf
        solution = sci_int.solve_ivp(rhs,[0,dt],y,method=self.ode_solver,first_step=min(starting_step_min,dt),**solver_args)
        y_updated = solution['y'][:,-1]
        
        new_cell_mass = y_updated[:n_cells]
        new_cluster_mass = y_updated[n_cells:]
        
        # Prevent cells going negative
        is_negative = new_cluster_mass < 0
        for i_cluster in range(self.n_clusters):
            if not is_negative[i_cluster]:
                continue
            if sparse_aerosol:
                sharing = cell_assignments[[i_cluster],:] * area_1d / cluster_area[i_cluster] # Fraction of cluster in each cell
            else:
                sharing = cell_assignments[i_cluster,:] * area_1d / cluster_area[i_cluster] # Fraction of cluster in each cell
            new_cell_mass -= new_cluster_mass[i_cluster] * sharing
        new_cluster_mass[is_negative] = 0.0

        # Ensure that we didn't cause a negative humidity. If this does happen, take
        # the deficit from the other clusters. Highly non-ideal but allows the sim to
        # continue.
        cell_mass_deficit = np.sum(new_cell_mass[new_cell_mass<0.0])
        if cell_mass_deficit < 0.0:
            if not self.allow_negative_values:
                raise ValueError('Humidity field has become negative. Reduce timestep or tighten solver tolerances')
            total_cluster_mass = np.sum(new_cluster_mass)
            if total_cluster_mass > -cell_mass_deficit:
                # Contrail evaporates
                new_cluster_mass[...] = 0.0
            else:
                deficit_ratio = (total_cluster_mass+cell_mass_deficit)/total_cluster_mass
                new_cluster_mass *= deficit_ratio
            new_cell_mass = np.maximum(0.0,new_cell_mass)

        # Change kg to instead be molec/cm3
        # kg -> mol -> mol/m3 -> molec/m3 -> molec/cm3
        cell_h2o = new_cell_mass * avogadro * 1.0e-6 / (molar_mass_water * area_1d)#met.grid.area.ravel()[idx_1d_unique])
        
        # We only really track the radius - mass is just calculated based on radius so
        # don't need to update that
        self.radius = np.cbrt((new_cluster_mass/self.crystals_per_cluster)/self._mass_factor)
        
        # Make sure that the water uptake is propagated back to the met field!
        # Change from kg -> mol -> molec -> molec/m3 -> molec/cm3 (NB: always unit depth)
        met.h2o_molec_density.ravel()[idx_1d_unique] = cell_h2o
        
        # Force recomputation of RHi on next request
        met.reset_rhi()

        # Get rid of any particles which have hit a radius of zero
        self.cull_evaporated()
    
    def assign_cells(self,grid,approach: int=2,**kwargs):
        # Each assignment method must return two arrays:
        # 1) An array of [N clusters x M unique cells], where a
        #    1 in location [i,j] indicates that cluster i is
        #    participating in water transfer with cell j
        # 2) The 1D indices of ALL grid cells which are participating
        #    and which is used to index the second axis of the
        #    array output.
        if approach == 0:
            # Assign all cells in the convex hull
            return self.assign_within_hull(grid,exclusive=False,**kwargs)
        elif approach == 1:
            return self.assign_with_radius(grid,**kwargs)
        elif approach == 2:
            # All space is assigned exclusively
            return self.assign_within_hull(grid,exclusive=True,**kwargs)
        elif approach == 3:
            return self.assign_triangulated(grid,**kwargs)
        else:
            raise ValueError(f'Assignment approach {approach} not recognized.')
    
    def assign_triangulated(self,grid):
        # 1. If there are less than 3 clusters, delete them and declare victory
        # 2. Assuming there are at least 3, develop the Delaunay triangulation
        #    using the yx_scaling to accentuate vertical distances
        # 3. Figure out the fraction of each met grid cell lying within each
        #    triangle. This will be expensive!
        # 4. Each cluster will be assigned to _all_ the triangles it is touching.
        #    This means that every triangle will share its water across exactly 3
        #    clusters. However, a single grid cell could share across thousands.
        raise ValueError('Triangulated assignment not yet implemented')
    
    def assign_within_hull(self,grid,exclusive=True,sparse=None):
        if sparse is None:
            sparse = sparse_aerosol
        # For the convex hull described by the 
        # Figure out how many clusters there are per cell
        clusters_per_cell, cluster_parents = self.clusters_per_cell(grid)
        
        # Assign all grid cells to at least one cluster
        
        grid_x, grid_y = np.meshgrid(grid.x_mid,grid.y_mid) # shape of grid_x is [ny,nx]
            
        # Parent cells of the existing clusters
        x_idx = self.x_idx(grid)
        y_idx = self.y_idx(grid)
        idx_1d = (y_idx * grid.nx) + x_idx
            
        # Identify cells which are within the convex hull but do not contain clusters.
        # Cell centroid must be in the hull to be counted if it does not already
        # contain at least one cluster.
        centroids_in_contrail = self.in_contrail(grid_x,grid_y)
        needs_assignment = np.logical_and(clusters_per_cell == 0,centroids_in_contrail)
        n_extra = np.sum(needs_assignment)
        
        # Sorted unique values
        idx_1d_unique = np.unique(idx_1d)
        
        # If all contrail cells contain a cluster, we can simplify
        if n_extra > 0:
            # Provide 1D views on the grid (.flat would provide an iterator)
            grid_x_flat = grid_x.ravel()
            grid_y_flat = grid_y.ravel()

            # Use yx_scaling to figure out how assignment is performed (large yx_scaling means
            # that you look horizontally more than vertically)
            yx_scaling = self.yx_scaling
            idx_1d_extra = np.flatnonzero(needs_assignment)
            xy_extra = np.c_[grid_x[needs_assignment],grid_y[needs_assignment]*yx_scaling]
            nn_distances, nn_cluster_idx = self.tree.query(xy_extra)
            
            # Need to include cells which contain a cluster but where the centroid is
            # not within the convex hull
            all_in_contrail = centroids_in_contrail.copy()
            all_in_contrail.ravel()[idx_1d_unique] = True
            idx_1d_unique = np.flatnonzero(all_in_contrail)
            del all_in_contrail
        del centroids_in_contrail
        
        n_participants = len(idx_1d_unique)

        # Forcing garbage collection here keeps memory in check but incurs overhead
        #gc.collect()
      
        if sparse:
            row_ind = []
            col_ind = []
            data = []
            # Assign parent cells
            sort_order = np.argsort(idx_1d)
            i_unique = 0
            curr_idx = idx_1d_unique[i_unique]

            clusters_per_cell = np.zeros(n_participants)
            for i_cluster in sort_order:
                # We need to know which of the unique indices this corresponds to..
                idx_1d_out = cluster_parents[i_cluster]
                while idx_1d_out > curr_idx:
                    i_unique += 1
                    curr_idx = idx_1d_unique[i_unique]
                #cluster_array[i_cluster,i_unique] = 1.0
                row_ind.append(i_cluster)
                col_ind.append(i_unique)
                data.append(1.0)
                clusters_per_cell[i_unique] += 1
            
            if exclusive:
                # Cells with more than one cluster share that air exclusively
                for i_unique in range(n_participants):
                    n_clusters_local = clusters_per_cell[i_unique]
                    if n_clusters_local > 1:
                        #data[col_ind == i_unique] /= n_clusters_local
                        for i in range(len(data)):
                            if col_ind[i] == i_unique:
                                data[i] /= n_clusters_local
            
            # Can stop here if we don't have any others to assign
            if n_extra == 0:
                cluster_array = scipy.sparse.csr_array((data, (row_ind, col_ind)),shape=(self.n_clusters,n_participants))
                return cluster_array, idx_1d_unique
            
            # Assign any cells within the hull which do not contain a cluster
            # NB: idx_1d_extra and idx_1d_unique are both sorted
            i_unique = 0
            curr_idx = idx_1d_unique[i_unique]
            for i_extra in range(n_extra):
                idx_1d_out = idx_1d_extra[i_extra]
                while idx_1d_out > curr_idx:
                    i_unique += 1
                    curr_idx = idx_1d_unique[i_unique]
                i_cluster = nn_cluster_idx[i_extra]
                row_ind.append(i_cluster)
                col_ind.append(i_unique)
                data.append(1.0)
            cluster_array = scipy.sparse.csr_array((data, (row_ind, col_ind)),shape=(self.n_clusters,n_participants))
            return cluster_array, idx_1d_unique
        else: 
            # Indicator of which clusters are in which cells
            cluster_array = np.zeros((self.n_clusters,n_participants))
            
            # Assign parent cells
            sort_order = np.argsort(idx_1d)
            i_unique = 0
            curr_idx = idx_1d_unique[i_unique]
            for i_cluster in sort_order:
                # We need to know which of the unique indices this corresponds to..
                idx_1d_out = cluster_parents[i_cluster]
                while idx_1d_out > curr_idx:
                    i_unique += 1
                    curr_idx = idx_1d_unique[i_unique]
                #i_unique = int(np.random.randint(n_participants))
                cluster_array[i_cluster,i_unique] = 1.0
       
            if exclusive:
                # Cells with more than one cluster share that air exclusively
                for i_unique in range(n_participants):
                    n_clusters_local = np.sum(cluster_array[:,i_unique])
                    if n_clusters_local > 0:
                        cluster_array[:,i_unique] /= n_clusters_local
            
            # Can stop here if we don't have any others to assign
            if n_extra == 0:
                return cluster_array, idx_1d_unique
            
            # idx_1d_extra and idx_1d_unique are both sorted
            i_unique = 0
            curr_idx = idx_1d_unique[i_unique]
            for i_extra in range(n_extra):
                idx_1d_out = idx_1d_extra[i_extra]
                while idx_1d_out > curr_idx:
                    i_unique += 1
                    curr_idx = idx_1d_unique[i_unique]
                i_cluster = nn_cluster_idx[i_extra]
                cluster_array[i_cluster,i_unique] = 1.0
            return cluster_array, idx_1d_unique
    
    def grow_equilibrium(self,met):
        # Grows clusters to equilibrium radius
        if self.n_clusters <= 0:
            return
        
        cluster_mass = self.cluster_mass # kg per cluster
        grid = met.grid
        _, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
        
        # Extract the met values in each grid cell (NOT at each particle)
        y_idx = idx_1d_unique // grid.nx
        p_cells = met.p_mid_2D.ravel()[idx_1d_unique] # hPa
        e_sat_cells = 0.01 * met.p_sat_ice[y_idx] # Only varies with altitude; is in Pa, not hPa so convert
        rhi_cells = met.relative_humidity_ice.flat[idx_1d_unique] # Fraction
        
        # y is expressed in kg of water to facilitate the conservation equation
        cell_residual_mass = np.sum(met.h2o_mass.flat[idx_1d_unique] * (rhi_cells - 1.0))
        cluster_total_mass = np.sum(cluster_mass)

        # Total mass of each cluster - assign constant mass per crystal
        if cluster_total_mass <= 0.0:
            # All crystals evaporated!
            self.radius = np.zeros(self.n_clusters)
            self.cull_evaporated()
            return
        
        # Divide mass evenly across all clusters
        new_cluster_mass = (cell_residual_mass + cluster_total_mass) * self.crystals_per_cluster / np.sum(self.crystals_per_cluster)
        self.radius = np.cbrt((new_cluster_mass/self.crystals_per_cluster)/self._mass_factor)

        # Set all affected cells to 100% relative humidity w.r.t. ice
        met.h2o_molec_density.ravel()[idx_1d_unique] = met.air_molec_density[y_idx] * e_sat_cells / p_cells
        
        # Force recomputation of RHi on next request
        met.reset_rhi()

        # Sanity check..
        self.cull_evaporated()

# Code first draft generated using Gemini Flash 2.5, refined by hand
import numpy as np
from scipy.sparse import csr_matrix, issparse

# This allows the problem to be solved including the Kelvin effect. However, that does end up being about an order
# of magnitude slower!
class growth_system:
    def __init__(self, n_cells, n_clusters, alpha_factor, beta_factor, zeta_factor, a_k, radius_factor, cell_assignments):
        self.n_cells = n_cells
        self.n_clusters = n_clusters
        self.alpha_factor = alpha_factor
        self.beta_factor = beta_factor
        self.zeta_factor = zeta_factor
        self.a_k = a_k
        self.radius_factor = radius_factor
        
        # Ensure cell_assignments is a CSR sparse matrix
        if not issparse(cell_assignments):
            self.cell_assignments = csr_matrix(cell_assignments)
        else:
            # If it's already sparse, convert to CSR for consistent and often best performance
            # for row-wise operations, which are common here.
            self.cell_assignments = cell_assignments.tocsr() 

    def rhs(self, t, y):
        cluster_mass = y[self.n_cells:]
        cell_mass = y[:self.n_cells]

        #cluster_mass_cbrt = np.maximum(0.0, np.cbrt(cluster_mass))
        cluster_mass_cbrt = np.abs(np.cbrt(cluster_mass))
        m_zeta = cell_mass * self.zeta_factor
        radius = np.maximum(1.0e-15, cluster_mass_cbrt * self.radius_factor)
        inv_radius = 1.0 / radius

        # Calculate kelvin_term_minus_1_matrix (dense)
        exponent_matrix = np.outer(inv_radius, self.a_k)
        kelvin_term_minus_1_matrix = np.exp(exponent_matrix)
        mask_small_radius_rows = (radius <= 1.0e-15)
        kelvin_term_minus_1_matrix[mask_small_radius_rows, :] = -1.0

        # Create dense terms that will multiply the sparse matrix
        dense_multiplier = (
            (m_zeta[np.newaxis, :] - kelvin_term_minus_1_matrix) *
            self.beta_factor[np.newaxis, :] *
            self.alpha_factor[:, np.newaxis] *
            cluster_mass_cbrt[:, np.newaxis]
        )

        # Element-wise multiplication: sparse * dense -> sparse result
        # This is where the sparsity is leveraged for computation
        mass_rate_sparse_matrix = self.cell_assignments.multiply(dense_multiplier)

        # Eliminate explicit zeros immediately after multiplication
        mass_rate_sparse_matrix.eliminate_zeros()

        # Apply the condition: if cluster_mass_cbrt[i] <= 0.0, zero out corresponding row
        rows_to_zero_mask = (cluster_mass_cbrt <= 0.0) # Boolean array (n_clusters,)

        if np.any(rows_to_zero_mask):
            # Create a mask for the entire sparse matrix where rows are affected
            # This will be a boolean array of shape (n_clusters, n_cells), 
            # then flatten it to match the internal storage order of non-zero elements.
            
            # The sparse matrix has non-zero elements (row_idx, col_idx).
            # We want to select only those (row_idx, col_idx) where row_idx is in `rows_to_zero_mask`.
            
            # Get the indices of non-zero elements in the matrix (rows, cols)
            nz_rows, _ = mass_rate_sparse_matrix.nonzero()
            
            # Create a boolean mask for the `data` array directly
            # This mask will be True for non-zero elements that are in a row designated for zeroing.
            mask_data_to_zero = rows_to_zero_mask[nz_rows]
            
            # Set the values in the .data array to 0.0 using this mask
            mass_rate_sparse_matrix.data[mask_data_to_zero] = 0.0
            
            # Remove the now-zero entries from the sparse matrix structure
            mass_rate_sparse_matrix.eliminate_zeros()

        # Calculate dmdt_clusters (sum rows)
        # .sum(axis=1) returns a dense array with shape (n_clusters)
        dmdt_clusters = mass_rate_sparse_matrix.sum(axis=1).flatten()

        # Calculate dmdt_cells (sum columns)
        # .sum(axis=0) returns a dense array with shape (n_cells)
        dmdt_cells = -mass_rate_sparse_matrix.sum(axis=0).flatten()

        dmdt = np.concatenate([dmdt_cells, dmdt_clusters])
        return dmdt