import numpy as np
from ..common import atm_physics
from ..common.phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro, cp_air

import scipy.spatial
import matplotlib.path
import scipy.integrate as sci_int

import scipy.sparse

R_water = R_universal / molar_mass_water

sparse_aerosol=True

# Explicitly simulate crystal clusters
class aerosol:
    def __init__(self,n_crystals=int(1e9),plume_width=60,plume_depth=500,n_clusters=1e3,r_init=1.0e-9,
                 y_boundary=-np.inf,rng=None,kelvin_effect=False,allow_settling=True,mesh_init=False,
                 n_clusters_max=1e5,habit='droxtal',ode_solver='RK23',ode_atol=None,ode_rtol=None,
                 ode_max_step=None,assignment_approach: int=2,yx_scaling: float=5.0,
                 diffuse_ice: bool=True, assignment_block_size: int=3, use_block_assignment: bool=True,
                 deposition_coefficient=0.5,sublimation_coefficient=0.5,
                 thermal_accommodation_coefficient=0.7,kinetic_correction_mode: str='radius_dependent',
                 velocity_calculation=None,habit_aspect_ratio=None,area_ratio=None,
                 max_radius_factor=None,**kwargs):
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
        self.density = 917.0 # kg/m3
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
        self.kelvin_effect = kelvin_effect
        self.share_saturation = True
        
        # Indices indicating which velocity calculation to use
        self.id_stokes = 0
        self.id_heymsfield = 1
        self.velocity_calculation = self.id_stokes
        
        # Set the habit for fall speed and growth calculations
        self.update_habit(
            habit,
            aux_factor=habit_aspect_ratio,
            area_ratio=area_ratio,
            max_radius_factor=max_radius_factor,
            velocity_calculation=velocity_calculation,
        )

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

        # Apply eddy diffusivity in the horizontal direction? Applies the eddy diffusivity
        # approach used in FLEXPART (see Eq. A2 of Bakels et al. 2024)
        # DOI: https://doi.org/10.5194/gmd-17-7595-2024
        self.diffuse_ice = diffuse_ice

        # Block size for KDTree query optimization (3x3, 5x5, 7x7, etc.)
        # Must be odd to have a clear center cell
        self.assignment_block_size = assignment_block_size if assignment_block_size % 2 == 1 else assignment_block_size + 1
        
        # Whether to use block assignment optimization (if False, query all points individually)
        self.use_block_assignment = use_block_assignment
        if self.assignment_block_size == 1: # Block size of 1 is the same as not using block assignment
            self.use_block_assignment = False
        
        # Deposition and sublimation coefficients (accommodation coefficients)
        self.deposition_coefficient = deposition_coefficient
        self.sublimation_coefficient = sublimation_coefficient
        self.thermal_accommodation_coefficient = thermal_accommodation_coefficient
        if kinetic_correction_mode not in ('radius_dependent', 'linear'):
            raise ValueError(
                f"Unknown kinetic_correction_mode '{kinetic_correction_mode}'. "
                "Expected 'radius_dependent' or 'linear'."
            )
        self.kinetic_correction_mode = kinetic_correction_mode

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
                    'velocity_calculation','area_ratio','max_radius_factor','aspect_ratio',
                    'n_clusters','mesh_init','y_boundary','kelvin_effect',
                    'assignment_block_size','use_block_assignment','deposition_coefficient',
                    'sublimation_coefficient','thermal_accommodation_coefficient',
                    'kinetic_correction_mode']:
            config[key] = getattr(self,key)
        return config
    
    def update_habit(self,habit,aux_factor=None,area_ratio=None,max_radius_factor=None,velocity_calculation=None):
        habit_l = habit.lower()
        self.habit = habit_l
        if habit_l == 'droxtal':
            # Treat droxtals like spheres
            self.capacitance_factor = 1.0
            default_vel_calc = self.id_stokes
            self.aspect_ratio = 1.0
            self.area_ratio = 1.0
            self.max_radius_factor = 1.0
        elif habit_l == 'sphere':
            self.capacitance_factor = 1.0
            default_vel_calc = self.id_stokes
            self.aspect_ratio = 1.0
            self.area_ratio = 1.0
            self.max_radius_factor = 1.0
        elif habit_l == 'hex_column':
            # Aspect ratio A = L/(2a), where a is basal half-width and L is column length.
            # Default A = 2.0 if not specified.
            A = 2.0 if aux_factor is None else float(aux_factor)
            if A <= 0.0:
                raise ValueError(f'Aspect ratio for hex_column must be positive (got {A}).')
            # Convert volume-equivalent spherical radius r_eq to basal half-width a:
            # V = (3*sqrt(3)/2)*a^2*L = 3*sqrt(3)*A*a^3 = (4/3)*pi*r_eq^3
            radius_conversion = np.cbrt(4.0*np.pi/(9.0*np.sqrt(3.0)*A))
            # Eqn 3 of Westbrook et al. 2008 (https://doi.org/10.1175/2007JAS2315.1)
            self.capacitance_factor = radius_conversion*0.58*(1.0+0.95*np.power(A,0.75))
            default_vel_calc = self.id_heymsfield
            self.aspect_ratio = A
            # Column falls with major axis horizontal (A >= 1): D_max = L = 2*A*a, A_r = 4/(pi*A)
            if A >= 1.0:
                self.max_radius_factor = A * radius_conversion
                self.area_ratio = min(1.0, 4.0 / (np.pi * A))
            else:
                self.max_radius_factor = radius_conversion
                self.area_ratio = 3.0 * np.sqrt(3.0) / (2.0 * np.pi)
        elif habit_l == 'plate':
            # Hexagonal plate with aspect ratio A = L/(2a) <= 1 (default A = 0.2)
            A = 0.2 if aux_factor is None else float(aux_factor)
            if A <= 0.0:
                raise ValueError(f'Aspect ratio for plate must be positive (got {A}).')
            radius_conversion = np.cbrt(4.0*np.pi/(9.0*np.sqrt(3.0)*A))
            self.capacitance_factor = 2.0/np.pi
            default_vel_calc = self.id_heymsfield
            self.aspect_ratio = A
            self.max_radius_factor = radius_conversion
            # Basal hexagon projected normal to fall: A_proj / (pi*a^2) = 3*sqrt(3)/(2*pi)
            self.area_ratio = 3.0 * np.sqrt(3.0) / (2.0 * np.pi)
        else:
            raise ValueError(f'Habit {habit} not recognized.')

        # Allow explicit overrides for sensitivity studies (e.g. Heymsfield & Westbrook 2010
        # with custom area ratio or non-Stokesian spheres)
        if area_ratio is not None:
            self.area_ratio = float(area_ratio)
        if max_radius_factor is not None:
            self.max_radius_factor = float(max_radius_factor)
        if velocity_calculation is not None:
            self.velocity_calculation = int(velocity_calculation)
        else:
            self.velocity_calculation = default_vel_calc
    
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
        T = met.y_to_temperature(self.y,include_gw_offset=True)
        rho = met.y_to_density(self.y,T=T,p=None)
        dyn_visc = met.y_to_viscosity(self.y,T)
        if self.velocity_calculation == self.id_stokes:
            v = atm_physics.stokes_fall_speed(T,dyn_visc,self.radius,rho,self.density)
        elif self.velocity_calculation == self.id_heymsfield:
            v = atm_physics.heymsfield_fall_speed(T,dyn_visc,self.mass,self.radius*self.max_radius_factor,rho,self.area_ratio)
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
        v = met.y_to_wind_relative(self.y)
        if self.diffuse_ice:
            # See Eq. A2 of Bakels et al. (2024)
            # DOI: https://doi.org/10.5194/gmd-17-7595-2024
            # Truncate to +/- 4x the standard deviation to avoid
            # arbitrarily large domains
            v_std = np.sqrt(2.0*met.eddy_diffusivity/dt)
            v += np.clip(self.rng.normal(0.0,v_std,v.size),-4.0*v_std,v_std)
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

        # Totals across the distribution
        total_mass = np.sum(self.cluster_mass)
        N_0 = np.sum(self.crystals_per_cluster)
        V_0 = total_mass / self.density

        # Properties of the number distribution
        log_SDm_n = np.log(standard_deviation)
        
        # Equation 3 of US 2010
        mean_mass = total_mass / N_0
        width_param = np.exp(log_SDm_n*log_SDm_n)
        # The geometric mean mass (m0 in US2010) takes the role of the median
        # radius in a standard size distribution
        m0 = mean_mass / np.sqrt(width_param)
        mu0 = np.log(m0)
        # Precalculated factors
        sqrt2 = np.sqrt(2.0)

        # Cumulative distribution function of volume with respect
        # to crystal mass.
        def vol_cdf(log_m):
            arg = (log_m - (mu0+log_SDm_n*log_SDm_n))/log_SDm_n
            return 0.5*(1.0+scipy.special.erf(arg/sqrt2))
        
        # Fraction of the number size distribution below the upper radius
        n_upper = 0.0
        # Total fraction not excluded from the calculation
        n_included = max(0.0,min(1.0,1.0 - vortex_loss_fraction))
        # Define how much of the unadjusted mass distribution remains after spectral ripening.
        # The point here is to ensure that 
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

        # Define the entire distribution
        for i_cluster in range(self.n_clusters):
            mass_lower = mass_upper # f_v,l
            n_upper = n_bounds[i_cluster+1]
            #mu_lower = mu_upper # Not strictly needed
            mu_upper = sqrt2 * log_SDm_n * scipy.special.erfinv(2.0*n_upper-1) + mu0
            mass_upper = vol_cdf(mu_upper)
            mass_cluster = mass_upper - mass_lower
            mass_adjusted = mass_cluster / mass_in_distribution
            v_per_crystal = mass_adjusted * V_0 / (self.crystals_per_cluster[i_cluster])
            new_radius = np.cbrt(3.0*v_per_crystal/(4.0*np.pi))
            self.radius[i_cluster] = new_radius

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
    def calc_growth_rate_prefactors(p,T,e_sat,kelvin_effect):
        # Calculate the prefactors for crystal growth rate based on
        # quantities which will remain constant over the course of a
        # single time step. Returns two quantities:
        #    1. Growth prefactor. If this is multiplied by the crystal
        #       capacitance (radius for a sphere) in meters and local
        #       supersaturation (e.g. 0.1 for RHi=110%), the result is
        #       the crystal growth rate in kg/s (per crystal).
        #    2. Critical radius (a_k) in meters for the Kelvin effect.
        #       To apply the Kelvin effect, add 1 - exp(a_k/radius) 
        #       to the supersaturation before calculating the growth
        #       rate (see e.g. Llewellen et al., 2014)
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
            # Using Hale and Plummer (1974) (Molecular model for ice clusters in a supersaturated vapor")
            # as per Lewellen (2012). Values should be ~100 mJ/m2 at 273.15 K.
            # Converting from erg/cm2 to J/m2: multiply by 1e-3
            surface_tension = (141.0 - (0.15 * T)) * 1.0e-3
            rho_ice = 917.0 # kg/m3
            a_k = 2.0 * surface_tension / (rho_ice * R_water * T)
        else:
            a_k = np.zeros(p.shape)
        # a_k is a critical radius, and used to adjust the effective supersaturation:
        #kelvin_term = np.where(radius > 1.0e-15,1.0 - np.exp(a_k/radius),0.0)
        #supersaturation = supersaturation + kelvin_term
        # The accommodation coefficient is NOT included here, so that it
        # can be applied later as a function of other variables if desired.
        return 4.0 * np.pi / (fki + fdi), a_k

    @staticmethod
    def calc_growth_rate_kinetic_params(p,T,e_sat,kelvin_effect,
                                        alpha_dep,alpha_sub,alpha_T=0.7):
        """Calculate per-cell continuum growth resistances and kinetic length scales
        for the radius-dependent Pruppacher & Klett (2010) / Lamb & Verlinde (2011)
        modified vapor diffusivity D_v*(r) and thermal conductivity K*(r).

        Parameters
        ----------
        p : array-like
            Pressure in hPa.
        T : array-like
            Temperature in K.
        e_sat : array-like
            Saturation vapor pressure over ice in hPa.
        kelvin_effect : bool
            Whether to compute the Kelvin critical radius a_k.
        alpha_dep : float
            Deposition (mass accommodation) coefficient (> 0).
        alpha_sub : float
            Sublimation (mass accommodation) coefficient (> 0).
        alpha_T : float
            Thermal accommodation coefficient (> 0, default 0.7).

        Returns
        -------
        tuple
            (fki, fdi, delta_v, delta_T, ell_v_dep, ell_v_sub, ell_T, a_k)
        """
        T_C = T - 273.15
        p_Pa = p * 100.0
        e_sat_Pa = e_sat * 100.0

        # Thermal conductivity of air, W/(m K) (Kannuluik & Carman 1951)
        K = 2.4058e-2 * (1.0 + 0.00317*T_C - 2.1e-6*T_C*T_C)
        # Continuum water vapor diffusivity in air, m^2/s (Pruppacher & Klett 1997/2010)
        h2o_diffusivity = 1.0e-4 * 0.211 * (1e3/p) * np.power(T/273.15, 1.94)

        # Continuum diffusion and conduction resistance terms (m s / kg)
        fdi = R_water * T / (h2o_diffusivity * e_sat_Pa)
        Ls = atm_physics.latent_heat_sublimation(T)
        fki = (Ls/(K*T)) * ((Ls/(R_water*T)) - 1.0)

        # Molecular mean thermal speeds (m/s)
        v_th_h2o = atm_physics.thermal_speed(T, molar_mass_water / avogadro)
        v_th_air = atm_physics.thermal_speed(T, molar_mass_air / avogadro)

        # Vapor and thermal jump lengths (m), approximated by molecular mean free paths
        delta_v = 2.0 * h2o_diffusivity / v_th_h2o
        delta_T = atm_physics.mean_free_path(T, p_Pa)

        # Kinetic length scales (m): 4*D_v/(alpha*v_th) and 4*K/(alpha_T*rho_a*c_p*v_th_air)
        rho_air = p_Pa * molar_mass_air / (R_universal * T)
        ell_v_dep = 4.0 * h2o_diffusivity / (alpha_dep * v_th_h2o)
        ell_v_sub = 4.0 * h2o_diffusivity / (alpha_sub * v_th_h2o)
        ell_T = 4.0 * K / (alpha_T * rho_air * cp_air * v_th_air)

        if kelvin_effect:
            surface_tension = (141.0 - (0.15 * T)) * 1.0e-3
            rho_ice = 917.0 # kg/m3
            a_k = 2.0 * surface_tension / (rho_ice * R_water * T)
        else:
            a_k = np.zeros(p.shape)

        return fki, fdi, delta_v, delta_T, ell_v_dep, ell_v_sub, ell_T, a_k
    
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
        
        # Invalidate in_contrail cache when clusters move
        self._in_contrail_cache = None
        self._in_contrail_grid_hash = None
        
        # Invalidate assign_cells cache when clusters move
        self._assign_cells_cache = None
        self._assign_cells_grid_id = None
        self._assign_cells_approach = None
    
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
    
    @property
    def contrail_xsa(self):
        # Cross-sectional area of the contrail in m2
        return 0.0 if self.hull is None else self.hull.volume
    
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
        
        # Create a hash of the grid coordinates to detect if we're querying the same grid
        # Use shape and first/last elements to create a lightweight hash
        grid_hash = (x.shape, x.flat[0], x.flat[-1], y.flat[0], y.flat[-1])
        
        # Check if we can reuse cached result
        if (self._in_contrail_cache is not None and 
            self._in_contrail_grid_hash == grid_hash):
            return self._in_contrail_cache
        
        # Compute the result and cache it
        hull = self.hull
        xy_hull = self.points[hull.vertices,:]
        hullpath = matplotlib.path.Path(xy_hull)
        xy = np.c_[x.ravel(),y.ravel()]
        result = np.reshape(hullpath.contains_points(xy),x.shape)
        
        # Cache for next time
        self._in_contrail_cache = result
        self._in_contrail_grid_hash = grid_hash
        
        return result
    
    def _count_clusters_per_grid(self, grid):
        """
        Computes all cluster-to-cell mapping information efficiently.
        Counts the number of clusters in each grid cell and also creates a 1D array with the cluster indices.

        Parameters
        ----------
        grid : Grid
            The computational grid

        Returns
        -------
        count_grid : np.ndarray
            2D array (ny,nx) with the count of clusters in each grid cell.
        idx_1d : np.ndarray
            1D array with the parent cluster index (1D flattened) for each cluster
        """
        count_grid = np.zeros((grid.ny, grid.nx), dtype=np.int32)
        x_idx = self.x_idx(grid)
        y_idx = self.y_idx(grid)
        idx_1d = y_idx * grid.nx + x_idx
        
        # Vectorized counting using np.add.at for in-place accumulation
        # This handles duplicate indices correctly by summing contributions
        np.add.at(count_grid, (y_idx, x_idx), 1)
        
        return count_grid, idx_1d
    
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
        T_cells = met.y_to_temperature(y_cells,include_gw_offset=True) # K
        if met.apply_gravity_waves:
            e_sat_cells = 0.01 * atm_physics.p_sat_ice(T_cells)
        else:
            e_sat_cells = 0.01 * met.p_sat_ice[y_idx] # Only varies with altitude; is in Pa, not hPa so convert
            #rhi_cells = met.relative_humidity_ice.flat[idx_1d_unique] # Fraction - not used
        
        # Calculate the unchanged prefactors which can be reused for every re-evaluation
        alpha_growth = self.deposition_coefficient
        alpha_sublimation = self.sublimation_coefficient
        area_1d = grid.area.ravel()[idx_1d_unique]

        # Constant factors
        # N = number of clusters
        # M = number of participating cells
        cluster_area = cell_assignments @ area_1d # Summed area for each cluster -> A_k, Nx1
        zeta_factor = (T_cells/(area_1d*e_sat_cells*100.0)) * R_water # gives RHi when multiplied by mass per unit length -> zeta_j, Mx1
        radius_factor = 1.0/(self._mass_factor_cbrt*np.cbrt(self.crystals_per_cluster))

        # y is expressed in kg of water to facilitate the conservation equation
        y = np.zeros(n_vars)
        y[:n_cells] = met.h2o_mass.flat[idx_1d_unique]
        y[n_cells:] = cluster_mass

        if self.kinetic_correction_mode == 'radius_dependent':
            (fki, fdi, delta_v, delta_T, ell_v_dep, ell_v_sub, ell_T, a_k) = \
                self.calc_growth_rate_kinetic_params(
                    p_cells, T_cells, e_sat_cells, self.kelvin_effect,
                    alpha_dep=alpha_growth, alpha_sub=alpha_sublimation,
                    alpha_T=self.thermal_accommodation_coefficient
                )
            cluster_prefactor = self.capacitance_factor * self.crystals_per_cluster / cluster_area
            growth_sys = growth_system_kinetic(
                n_cells, self.n_clusters, cluster_prefactor, area_1d, zeta_factor,
                fki, fdi, delta_v, delta_T, ell_v_dep, ell_v_sub, ell_T,
                radius_factor, cell_assignments,
                kelvin_effect=self.kelvin_effect, a_k=a_k
            )
        else:
            growth_prefactor, a_k = self.calc_growth_rate_prefactors(p_cells,T_cells,e_sat_cells,self.kelvin_effect) # f_j, Mx1
            # Allow for different accommodation coefficients for sublimation vs growth
            growth_prefactor *= alpha_growth
            sublimation_factor = alpha_sublimation / alpha_growth
            alpha_factor = (self.capacitance_factor / self._mass_factor_cbrt) * np.power(self.crystals_per_cluster,2.0/3.0) / cluster_area
            beta_factor = area_1d * growth_prefactor # Does not change with each iteration
            B_factor = cell_assignments @ beta_factor
            beta_zeta = beta_factor * zeta_factor

            if self.kelvin_effect:
                growth_sys = growth_system(n_cells,self.n_clusters,alpha_factor,beta_factor,zeta_factor,
                                           a_k,radius_factor,cell_assignments,sublimation_factor)
            else:
                # Use optimized class-based approach for non-Kelvin case too
                growth_sys = growth_system_no_kelvin(n_cells, self.n_clusters, alpha_factor, beta_factor,
                                                      zeta_factor, B_factor, beta_zeta, cell_assignments,
                                                      sublimation_factor)
        rhs = growth_sys.rhs
            
        solver_args = {}
        
        # Relative and absolute tolerances for the ODE integrator
        if self.ode_rtol is not None:
            solver_args['rtol'] = self.ode_rtol
        if self.ode_atol is not None:
            solver_args['atol'] = self.ode_atol
        if self.ode_max_step is not None:
            solver_args['max_step'] = self.ode_max_step
        
        # Set to a non-infinite value to force the ODE solver to take the first step at the size of the timestep or smaller.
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
            new_cell_mass += new_cluster_mass[i_cluster] * sharing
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
        
        # Check if we can reuse cached result
        # Create a hash that captures grid structure (handles in-place modifications)
        # Use shape and boundary values to create a lightweight but robust hash
        grid_hash = (grid.nx, grid.ny, grid.x_edge[0], grid.x_edge[-1], 
                     grid.y_edge[0], grid.y_edge[-1])
        if (self._assign_cells_cache is not None and 
            self._assign_cells_grid_id == grid_hash and
            self._assign_cells_approach == approach):
            return self._assign_cells_cache
        
        # Compute the result
        if approach == 0:
            # Assign all cells in the convex hull
            result = self.assign_within_hull(grid,exclusive=False,**kwargs)
        elif approach == 1:
            result = self.assign_with_radius(grid,**kwargs)
        elif approach == 2:
            # All space is assigned exclusively
            result = self.assign_within_hull(grid,exclusive=True,**kwargs)
        elif approach == 3:
            result = self.assign_triangulated(grid,**kwargs)
        else:
            raise ValueError(f'Assignment approach {approach} not recognized.')
        
        # Cache the result
        self._assign_cells_cache = result
        self._assign_cells_grid_id = grid_hash
        self._assign_cells_approach = approach
        
        return result
    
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
        # Figure out how many clusters there are per cell
        clusters_per_cell, idx_1d = self._count_clusters_per_grid(grid)

        # Assign all grid cells to at least one cluster
        
        grid_x, grid_y = np.meshgrid(grid.x_mid,grid.y_mid) # shape of grid_x is [ny,nx]
            
        # Note: x_idx, y_idx, idx_1d are already computed above, no need to recalculate
            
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
            
            if self.use_block_assignment:
                # Performance optimization: instead of querying every cell individually,
                # group cells into NxN blocks and query only the center of each block
                nn_cluster_idx, idx_1d_extra = self._block_assignment(
                    needs_assignment, grid, grid_x, grid_y, yx_scaling)
            
            else:
                # Original approach: query each cell individually
                # Get coordinates directly from boolean mask
                xy_extra = np.c_[grid_x[needs_assignment], 
                                grid_y[needs_assignment] * yx_scaling]
                _, nn_cluster_idx = self.tree.query(xy_extra)
                
                # Compute 1D indices of the extra cells
                idx_1d_extra = np.flatnonzero(needs_assignment)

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
            # Compute the index mapping once for all next three methods
            idx_to_col = self._build_index_mapping(idx_1d_unique)
            
            # Extract cluster counts directly from clusters_per_cell using idx_1d_unique
            # Convert 1D indices back to 2D coordinates
            y_idx = idx_1d_unique // grid.nx
            x_idx = idx_1d_unique % grid.nx
            clusters_per_participating_cell = clusters_per_cell[y_idx, x_idx].astype(np.int32)
            
            # Parent cell assignments
            row_ind, col_ind, data = self._build_sparse_assignment(
                idx_1d, idx_to_col, clusters_per_participating_cell, exclusive
            )
            
            # Handle extra cell assignments
            if n_extra > 0:
                extra_row_ind, extra_col_ind, extra_data = self._assign_extra_cells(
                    nn_cluster_idx, idx_1d_extra, idx_to_col
                )
                # Concatenate NumPy arrays directly instead of converting to lists
                row_ind = np.concatenate([row_ind, extra_row_ind])
                col_ind = np.concatenate([col_ind, extra_col_ind])
                data = np.concatenate([data, extra_data])
            
            cluster_array = scipy.sparse.csr_array((data, (row_ind, col_ind)), shape=(self.n_clusters, n_participants))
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
                idx_1d_out = idx_1d[i_cluster]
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

        # Force the cells down to just over 100% RHi. Using 100.1% instead of 100% helps to prevent
        # machine precision issues where the RHi seen by particles might be just _below_ 100%, resulting
        # in premature evaporation immediately after initialization.
        rhi_final = np.minimum(rhi_cells,1.0 + 1.0e-6)
        
        # y is expressed in kg of water to facilitate the conservation equation
        cell_residual_mass = np.sum(met.h2o_mass.flat[idx_1d_unique] * (rhi_cells - rhi_final))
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
        met.h2o_molec_density.ravel()[idx_1d_unique] = rhi_final * met.air_molec_density[y_idx] * e_sat_cells / p_cells
        
        # Force recomputation of RHi on next request
        met.reset_rhi()

        # Sanity check..
        self.cull_evaporated()

    @staticmethod
    def _build_index_mapping(idx_1d_unique):
        """
        Build mapping from 1D grid indices to column indices.
        
        Parameters
        ----------
        idx_1d_unique : np.ndarray
            Array of unique 1D indices for grid cells.
            
        Returns
        -------
        idx_to_col : np.ndarray
            Mapping array where idx_to_col[idx] gives the column index.
        """
        max_idx = np.max(idx_1d_unique) if len(idx_1d_unique) > 0 else 0
        idx_to_col = np.full(max_idx + 1, -1, dtype=np.int32)
        idx_to_col[idx_1d_unique] = np.arange(len(idx_1d_unique), dtype=np.int32)
        return idx_to_col

    @staticmethod
    def _build_sparse_assignment(cluster_parents, idx_to_col, clusters_per_cell_counts, exclusive):
        """
        Vectorized sparse matrix construction for cluster assignments.
        
        Parameters
        ----------
        cluster_parents : np.ndarray
            Array of cluster parent indices.
        idx_to_col : np.ndarray
            Pre-computed mapping from 1D index to column index.
        clusters_per_cell_counts : np.ndarray
            Array of cluster counts per grid cell.
        exclusive : bool
            Whether to use exclusive counting.

        Outputs
        -------
        row_ind : np.ndarray
            Row indices for the sparse matrix.
        col_ind : np.ndarray
            Column indices for the sparse matrix.
        data : np.ndarray
            Data values for the sparse matrix.
        """

        # Get final arrays
        row_ind = np.arange(len(cluster_parents))
        col_ind = idx_to_col[cluster_parents]
        
        # Calculate weights efficiently
        if exclusive:
            data = 1.0 / clusters_per_cell_counts[col_ind]
        else:
            data = np.ones(len(row_ind), dtype=np.float64)
        
        return row_ind, col_ind, data

    def _block_assignment(self, needs_assignment, grid, grid_x, grid_y, yx_scaling):
        """
        Block-based assignment of grid cells to nearest clusters.
        
        Parameters
        ----------
        needs_assignment : np.ndarray
            Boolean mask of cells needing assignment
        grid : Grid
            The computational grid
        grid_x, grid_y : np.ndarray
            Meshgrid coordinates
        yx_scaling : float
            Scaling factor for y coordinates
            
        Returns
        -------
        nn_cluster_idx : np.ndarray
            Nearest cluster indices for each cell needing assignment
        idx_1d_extra : np.ndarray
            1D indices of cells needing assignment
        """
        # Get 1D indices directly from boolean mask
        idx_1d_extra = np.flatnonzero(needs_assignment)
        
        # Pre-compute constants
        block_size = self.assignment_block_size
        half_block = block_size // 2
        max_blocks_x = (grid.nx + block_size - 1) // block_size
        
        # Convert 1D indices to 2D coordinates
        y_coords_extra = idx_1d_extra // grid.nx
        x_coords_extra = idx_1d_extra - y_coords_extra * grid.nx  # Faster than modulo
        
        # Vectorized block ID calculation
        block_y_indices = y_coords_extra // block_size
        block_x_indices = x_coords_extra // block_size
        block_ids = block_y_indices * max_blocks_x + block_x_indices
        
        # Get unique blocks and inverse mapping
        unique_block_ids, inverse_indices = np.unique(block_ids, return_inverse=True)
        
        # Vectorized center coordinate calculation
        unique_block_y = unique_block_ids // max_blocks_x
        unique_block_x = unique_block_ids - unique_block_y * max_blocks_x
        
        # Compute center coordinates directly from unique block coordinates
        center_y_coords = np.minimum(unique_block_y * block_size + half_block, grid.ny - 1)
        center_x_coords = np.minimum(unique_block_x * block_size + half_block, grid.nx - 1)
        
        # Coordinate extraction with pre-allocated array
        xy_centers = np.empty((len(unique_block_y), 2), dtype=np.float64)
        xy_centers[:, 0] = grid_x[center_y_coords, center_x_coords]
        xy_centers[:, 1] = grid_y[center_y_coords, center_x_coords] * yx_scaling
        
        # Single KDTree query for all unique block centers
        _, center_nn_cluster_idx = self.tree.query(xy_centers)
        
        # Map results back to original cells
        nn_cluster_idx = center_nn_cluster_idx[inverse_indices]
        
        return nn_cluster_idx, idx_1d_extra
    
    @staticmethod
    def _assign_extra_cells(nn_cluster_idx, idx_1d_extra, idx_to_col):
        """
        Vectorized assignment of extra cells to nearest clusters.
        
        Parameters
        ----------
        nn_cluster_idx : np.ndarray
            Array of nearest neighbor cluster indices.
        idx_1d_extra : np.ndarray
            Array of 1D indices for extra cells.
        idx_to_col : np.ndarray
            Pre-computed mapping from 1D index to column index.

        Outputs
        -------
        row_ind : np.ndarray
            Row indices for the sparse matrix.
        col_ind : np.ndarray
            Column indices for the sparse matrix.
        data : np.ndarray
            Data values for the sparse matrix.
        """

        # Create arrays directly (no manual loop required)
        row_ind = nn_cluster_idx
        col_ind = idx_to_col[idx_1d_extra]  
        data = np.ones(len(nn_cluster_idx), dtype=np.float64)
        
        return row_ind, col_ind, data
    
    def compute_extinction(self,grid,iwc_grid=None,r_eff_grid=None):
        # Compute extinction coefficient from ice water content and effective radius, using the parameterization from
        # Ebert and Curry (1992) as described in Unterstrasser and Gierens (2010, part 1) (https://acp.copernicus.org/articles/10/2017/2010).
        #  x_edge: 1D array of x coordinates of grid edges (m)
        #  y_edge: 1D array of y coordinates of grid edges (m)
        #  iwc_grid: 2D array of ice water content (kg/m3) on grid centers
        #  r_eff_grid: 2D array of effective radius (m) on grid centers
        # r_eff should be the radius of a sphere with the same volume/surface area ratio as the ice crystals, so it should be on the order of microns (1e-6 m)
        # Ebert and Curry (1992) give this as the ratio of the volume density to the projected area density, which is equivalent to 3/2 times the ratio of the 
        # volume density to the surface area density. See https://agupubs.onlinelibrary.wiley.com/doi/epdf/10.1029/91JD02472 if necessary.
        x_edge = grid.x_edge
        y_edge = grid.y_edge
        # Only recompute these if they aren't given (to avoid expensive recomputation)
        if iwc_grid is None:
            iwc_grid = self.map_to_iwc(grid)
        if r_eff_grid is None:
            r_eff_grid = self.map_to_radius_grid(grid)
        dx = np.diff(x_edge)
        dy = np.diff(y_edge)
        # Constants from Unterstrasser and Gierens (2010, part 1)
        a_sw = 3.448 # m2/kg
        b_sw = 2.431e-3 # m3/kg
        # Extinction is in 1/m
        inv_r_eff = np.divide(1.0,r_eff_grid,
            out=np.zeros_like(r_eff_grid, dtype=float),
            where=r_eff_grid > 0.0
        )
        extinction = iwc_grid * (a_sw + b_sw * inv_r_eff)
        # Vertical optical depth in each column is unitless, horizontal optical depth in each row is unitless
        vertical_od = np.sum(extinction * dy[:, np.newaxis], axis=0)
        horizontal_od = np.sum(extinction * dx[np.newaxis, :], axis=1)
        return extinction, vertical_od, horizontal_od

# Code first draft generated using Gemini Flash 2.5, refined by hand
import numpy as np
from scipy.sparse import csr_matrix, issparse

# Optimized growth system without Kelvin effect
class growth_system_no_kelvin:
    def __init__(self, n_cells, n_clusters, alpha_factor, beta_factor, zeta_factor, B_factor, 
                 beta_zeta, cell_assignments, sublimation_factor):
        self.n_cells = n_cells
        self.n_clusters = n_clusters
        self.alpha_factor = alpha_factor
        self.beta_factor = beta_factor
        self.zeta_factor = zeta_factor
        self.B_factor = B_factor
        self.beta_zeta = beta_zeta
        self.sublimation_factor = sublimation_factor
        self.use_sublimation_coeff = (sublimation_factor != 1.0)
        
        # Ensure cell_assignments is CSR for efficient operations
        if not issparse(cell_assignments):
            self.cell_assignments = csr_matrix(cell_assignments)
        else:
            self.cell_assignments = cell_assignments.tocsr()
        
        # Cache transpose for efficient column operations
        self.cell_assignments_T = self.cell_assignments.transpose().tocsr()
        
        # Pre-compute constant factor
        self.beta_one_minus_zeta = self.beta_factor  # Will be multiplied by (1 - cell_mass * zeta_factor)
        self.alpha_factor_broadcast = self.alpha_factor  # For reuse

    def rhs(self, t, y):
        # Extract state variables
        cell_mass = y[:self.n_cells]
        cluster_mass = y[self.n_cells:]
        
        # Compute cluster mass cube root (using absolute value for stability)
        cluster_mass_cbrt = np.abs(np.cbrt(cluster_mass))
        
        # Calculate cluster growth rate
        # bmz = beta_zeta * cell_mass (avoid creating intermediate array name)
        dmdt_clusters = self.alpha_factor * cluster_mass_cbrt * (
            (self.cell_assignments @ (self.beta_zeta * cell_mass)) - self.B_factor
        )
        
        # Apply sublimation coefficient if different from deposition coefficient
        if self.use_sublimation_coeff:
            # Apply sublimation factor only where crystals are shrinking (dmdt < 0)
            alpha_vec = np.where(dmdt_clusters > 0.0, 1.0, self.sublimation_factor)
            dmdt_clusters *= alpha_vec
            # Pre-compute for cell calculation
            cluster_contribution = alpha_vec * self.alpha_factor * cluster_mass_cbrt
        else:
            # No sublimation correction needed
            cluster_contribution = self.alpha_factor * cluster_mass_cbrt
        
        # Calculate cell water mass change
        # Optimize: (1.0 - cell_mass * zeta_factor) in-place
        cell_factor = 1.0 - cell_mass * self.zeta_factor
        dmdt_cells = self.beta_factor * cell_factor * (
            self.cell_assignments_T @ cluster_contribution
        )
        
        # Concatenate results
        dmdt = np.concatenate([dmdt_cells, dmdt_clusters])
        return dmdt


# This allows the problem to be solved including the Kelvin effect. However, that does end up being about an order
# of magnitude slower!
class growth_system:
    def __init__(self, n_cells, n_clusters, alpha_factor, beta_factor, zeta_factor, a_k, radius_factor, cell_assignments, sublimation_factor):
        self.n_cells = n_cells
        self.n_clusters = n_clusters
        self.alpha_factor = alpha_factor
        self.beta_factor = beta_factor
        self.zeta_factor = zeta_factor
        self.a_k = a_k
        self.radius_factor = radius_factor
        self.sublimation_factor = sublimation_factor
        
        # Ensure cell_assignments is a CSR sparse matrix
        if not issparse(cell_assignments):
            self.cell_assignments = csr_matrix(cell_assignments)
        else:
            # If it's already sparse, convert to CSR for consistent and often best performance
            # for row-wise operations, which are common here.
            self.cell_assignments = cell_assignments.tocsr()
        
        # Pre-compute constant arrays to avoid repeated broadcasting
        self.alpha_beta = self.alpha_factor[:, np.newaxis] * self.beta_factor[np.newaxis, :] 

    def rhs(self, t, y):
        cluster_mass = y[self.n_cells:]
        cell_mass = y[:self.n_cells]

        cluster_mass_cbrt = np.abs(np.cbrt(cluster_mass))
        
        # Early exit for vanished clusters - avoid computation
        active_mask = cluster_mass_cbrt > 0.0
        if not np.any(active_mask):
            return np.zeros_like(y)
        
        # Compute only for active clusters to reduce work
        radius = cluster_mass_cbrt * self.radius_factor
        radius = np.maximum(1.0e-15, radius)
        
        # Pre-compute cell terms that don't depend on clusters
        m_zeta = cell_mass * self.zeta_factor
        
        # Optimize Kelvin effect calculation by computing only for non-zero data entries
        # Get the sparse matrix structure
        rows, cols = self.cell_assignments.nonzero()
        
        # Compute Kelvin terms only for actually-participating (cluster, cell) pairs
        inv_radius = 1.0 / radius[rows]
        # Slightly faster to approximate the exponential as 1 + (a_k/r), as per
        # Lewellen (2012), however by default we use the exact expression.
        #kelvin_exp = 1.0 + (inv_radius * self.a_k[cols])
        kelvin_exp = np.exp(inv_radius * self.a_k[cols])
        
        # Compute the multiplier for each non-zero entry
        # This avoids creating the full dense outer product
        dense_multiplier = (
            (m_zeta[cols] - kelvin_exp) *
            self.beta_factor[cols] *
            self.alpha_factor[rows] *
            cluster_mass_cbrt[rows]
        )
        
        # Apply sublimation coefficient if needed
        if self.sublimation_factor != 1.0:
            supersat = dense_multiplier > 0.0
            dense_multiplier = np.where(supersat, dense_multiplier, 
                                       dense_multiplier * self.sublimation_factor)
        
        # Zero out inactive clusters directly in the data
        inactive_in_nonzero = ~active_mask[rows]
        dense_multiplier[inactive_in_nonzero] = 0.0
        
        # Create sparse matrix with computed values
        mass_rate_sparse_matrix = csr_matrix(
            (dense_multiplier, (rows, cols)), 
            shape=(self.n_clusters, self.n_cells)
        )

        # Calculate dmdt more efficiently
        # For CSR matrices, .sum(axis=1) is optimized and returns (n,1) array
        dmdt_clusters = np.asarray(mass_rate_sparse_matrix.sum(axis=1)).ravel()
        dmdt_cells = -np.asarray(mass_rate_sparse_matrix.sum(axis=0)).ravel()

        dmdt = np.concatenate([dmdt_cells, dmdt_clusters])
        return dmdt


class growth_system_kinetic:
    """Growth/sublimation ODE system with full radius-dependent kinetic corrections
    D_v*(r) and K*(r) (Pruppacher & Klett 2010; Lamb & Verlinde 2011), optionally
    with the Kelvin effect.

    Pre-indexes the fixed sparse cell_assignments matrix once per time step and
    aggregates pair fluxes via np.bincount to avoid rebuilding sparse matrices on
    every RHS evaluation while maintaining exact mass conservation.
    """
    def __init__(self, n_cells, n_clusters, cluster_prefactor, area_1d, zeta_factor,
                 fki, fdi, delta_v, delta_T, ell_v_dep, ell_v_sub, ell_T,
                 radius_factor, cell_assignments, kelvin_effect=False, a_k=None):
        self.n_cells = n_cells
        self.n_clusters = n_clusters
        self.zeta_factor = zeta_factor
        self.radius_factor = radius_factor
        self.kelvin_effect = kelvin_effect

        if not issparse(cell_assignments):
            coo = csr_matrix(cell_assignments).tocoo()
        else:
            coo = cell_assignments.tocoo()

        rows = coo.row.astype(np.intp, copy=False)
        cols = coo.col.astype(np.intp, copy=False)
        weights = coo.data

        self.rows = rows
        self.cols = cols

        # Precompute per-pair geometric & thermodynamic constants
        # pair_factor = 4*pi * (capacitance_factor * n_i / A_cluster_i) * (A_j * phi_{i,j})
        self.pair_factor = 4.0 * np.pi * cluster_prefactor[rows] * area_1d[cols] * weights
        self.fki_pair = fki[cols]
        self.fdi_pair = fdi[cols]
        self.delta_v_pair = delta_v[cols]
        self.delta_T_pair = delta_T[cols]
        self.ell_v_dep_pair = ell_v_dep[cols]
        self.ell_v_sub_pair = ell_v_sub[cols]
        self.ell_T_pair = ell_T[cols]
        self.distinct_sub_coeff = not np.allclose(ell_v_dep, ell_v_sub)
        if kelvin_effect:
            self.a_k_pair = a_k[cols]

    def rhs(self, t, y):
        cell_mass = y[:self.n_cells]
        cluster_mass = y[self.n_cells:]

        # Radius for each cluster (0 for vanished clusters -> zero flux, no 1/r singularity)
        pos_mass = np.maximum(cluster_mass, 0.0)
        radius = np.cbrt(pos_mass) * self.radius_factor
        r_pair = radius[self.rows]
        r2_pair = r_pair * r_pair

        # Driving supersaturation per (cluster, cell) pair
        m_zeta = cell_mass * self.zeta_factor
        if self.kelvin_effect:
            kelvin_exp = np.exp(self.a_k_pair / np.maximum(r_pair, 1.0e-15))
            driving = m_zeta[self.cols] - kelvin_exp
        else:
            driving = m_zeta[self.cols] - 1.0

        # Select deposition vs sublimation kinetic length per pair
        if self.distinct_sub_coeff:
            ell_v = np.where(driving >= 0.0, self.ell_v_dep_pair, self.ell_v_sub_pair)
        else:
            ell_v = self.ell_v_dep_pair

        # Singularity-free form of r * 4*pi / (F_k*(r) + F_d*(r)):
        # 4*pi * r^2 / [F_k*(r^2/(r + delta_T) + ell_T) + F_d*(r^2/(r + delta_v) + ell_v)]
        denom = (
            self.fki_pair * (r2_pair / (r_pair + self.delta_T_pair) + self.ell_T_pair)
            + self.fdi_pair * (r2_pair / (r_pair + self.delta_v_pair) + ell_v)
        )
        flux = self.pair_factor * (r2_pair / denom) * driving

        dmdt_clusters = np.bincount(self.rows, weights=flux, minlength=self.n_clusters)
        dmdt_cells = np.bincount(self.cols, weights=-flux, minlength=self.n_cells)
        return np.concatenate([dmdt_cells, dmdt_clusters])