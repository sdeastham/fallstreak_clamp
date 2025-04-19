import numpy as np
import os
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro

R_water = R_universal / molar_mass_water

# Explicitly simulate crystal clusters
class aerosol:
    def __init__(self,n_crystals=int(1e9),plume_width=60,plume_depth=500,n_clusters=1e3,r_init=1.0e-9,
                 y_boundary=-np.inf,rng=None,use_kelvin_effect=False,allow_settling=True,mesh_init=False,
                 n_clusters_max=1e5,habit='droxtal',**kwargs):
        # Kelvin effect is off by default as it matters most:
        #  a) during vortex sinking; and
        #  b) when particles compete in late contrail life.
        # However, on a), we initialize the model _after_ vortex sinking,
        # capturing the relevant effect as a reduction in the ice crystal
        # number effective EI. Meanwhile we typically have sparsely-distributed
        # superparticles in late contrail life, making it tricky to represent
        # competition although it may be possible to compensate by having
        # new particles spawn when there are too few per m3?).
        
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
    
    def clear(self):
        # Gets overridden by subclasses
        return
    
    def update_habit(self,habit,aux_factor=None):
        habit_l = habit.lower()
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
    
    def advect(self,met,dt):
        if self.n_clusters <= 0:
            return
        v = met.wind_sample(self.y)#self.y * met.shear
        self.x += v*dt
        # Also need to advect water vapor (!)
        met.advect_h2o(dt)

    def init_lognormal(self,standard_deviation=1.2):
        # Apply a log-normal distribution to the aerosol population.
        # Take the current total mass, crystal count, and cluster count
        # to define the distribution. Each cluster will still have
        # the same number of crystals, but the radii will be defined
        # to ensure that the log-normal distribution is respected.
        # This only works when all the clusters have the same crystal count!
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
            mass_per_crystal = total_mass * volume_fraction / self.crystals_per_cluster[i_cluster]
            self.radius[i_cluster] = np.cbrt(mass_per_crystal / self._mass_factor)
    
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
    
    # Run growth on all clusters simultaneously
    def grow(self,met,dt):
        import scipy.integrate as sci_int
        
        if self.n_clusters <= 0:
            return
        
        # Map the clusters to the grid boxes
        x_idx = self.x_idx(met.grid)
        y_idx = self.y_idx(met.grid)
        cluster_mass = self.cluster_mass # kg per cluster
        
        idx_1d = (y_idx * met.grid.nx) + x_idx
        
        idx_1d_unique, idx_1d_mapping, idx_1d_inverse = np.unique(idx_1d,return_index=True,return_inverse=True)
        n_cells = idx_1d_unique.size
        
        n_vars = n_cells + self.n_clusters
        
        # y is expressed in kg of water to facilitate the conservation equation
        y = np.zeros(n_vars)
        y[:n_cells] = met.h2o_mass.flat[idx_1d_unique]
        y[n_cells:] = cluster_mass
        
        # Extract the met values which will stay constant during integration
        p_aerosol = met.pressure_sample(self.y) # hPa
        T_aerosol = met.temperature_sample(self.y) # K
        e_sat_aerosol = 0.01 * met.p_sat_ice[y_idx] # Only varies with altitude; is in Pa, not hPa so convert
        rhi_aerosol = met.relative_humidity_ice.flat[idx_1d] # Fraction
        
        # We need the factor necessary to convert kg water in each grid cell to RHi
        y_unique = y_idx[idx_1d_mapping]
        e_sat_cells = met.p_sat_ice[y_unique]
        
        # Convert kg/cell to molec/cm3
        kg_to_molec_dens = avogadro / (1.0e6 * molar_mass_water * met.grid.area.flat[idx_1d_unique]) #(self.h2o_molec_density * 1e6 * self.grid.area / avogadro) * molar_mass_water
        kg_to_p_h2o_Pa = (kg_to_molec_dens / met.air_molec_density_2D.flat[idx_1d_unique])
        kg_to_rhi_per_Pa = kg_to_p_h2o_Pa / e_sat_cells
        
        # This matrix, when multiplied by a vector of the rate of INCREASE of aerosol ice mass,
        # should provide a vector of the rate of change of water vapour mass in each grid cell
        aero_to_cells = np.zeros((n_cells,self.n_clusters))
        for i_cell in range(n_cells):
            aero_to_cells[i_cell,:] = -1.0 * (idx_1d == idx_1d_unique[i_cell])
        
        # Calculate the unchanged prefactors which can be reused for every re-evaluation
        growth_prefactor, a_k = self.calc_growth_rate_prefactors(p_aerosol,T_aerosol,e_sat_aerosol,self.kelvin_effect,alpha=0.5)
        
        def rhs(t,y):
            # Translate the kg of water in each relevant cell back into an RHi for the aerosol
            cell_rhi_per_Pa = kg_to_rhi_per_Pa * y[:n_cells]
            updated_rhi_aerosol = cell_rhi_per_Pa[idx_1d_inverse] * p_aerosol * 100.0
            
            # Invert updated aerosol mass to get radius
            root_arg = 3.0*(y[n_cells:]/self.crystals_per_cluster)/(4.0*np.pi*997.0)
            new_radius = np.cbrt(root_arg)
            dmdt_aerosol = self.calc_growth_rate_mini(new_radius,updated_rhi_aerosol,growth_prefactor,
                a_k,self.kelvin_effect) * self.crystals_per_cluster
            
            dmdt_cells = np.matmul(aero_to_cells,dmdt_aerosol)
            #dmdt_cells = np.zeros(n_cells)
            #for i_cell in range(n_cells):
            #    dmdt_cells[i_cell] = -1.0 * np.sum(dmdt_aerosol[idx_1d == idx_1d_unique[i_cell]])
            dmdt = np.zeros(y.size)
            dmdt[:n_cells] = dmdt_cells
            dmdt[n_cells:] = dmdt_aerosol
            
            return dmdt
        
        solution = sci_int.solve_ivp(rhs,[0,dt],y,method='RK45')
        y_updated = solution['y'][:,-1]
        
        new_cell_mass = y_updated[:n_cells]
        new_cluster_mass = y_updated[n_cells:]
        
        # Prevent cells going negative
        is_negative = new_cluster_mass < 0
        for i_cluster in range(self.n_clusters):
            if not is_negative[i_cluster]:
                continue
            new_cell_mass[idx_1d_inverse[i_cluster]] -= new_cluster_mass[i_cluster]
        new_cluster_mass[is_negative] = 0.0

        # Change kg to instead be molec/cm3
        # kg -> mol -> mol/m3 -> molec/m3 -> molec/cm3
        cell_h2o = new_cell_mass * avogadro * 1.0e-6 / (molar_mass_water * met.grid.area.flat[idx_1d_unique])
        
        # We only really track the radius - mass is just calculated based on radius so
        # don't need to update that
        self.radius = np.cbrt((new_cluster_mass/self.crystals_per_cluster)/self._mass_factor)
        
        # Make sure that the water uptake is propagated back to the met field!
        # Change from kg -> mol -> molec -> molec/m3 -> molec/cm3 (NB: always unit depth)
        met.h2o_molec_density.flat[idx_1d_unique] = cell_h2o
        
        # Force recomputation of RHi on next request
        met.reset_rhi()

        # Get rid of any particles which have hit a radius of zero
        self.cull_evaporated()
    
    @staticmethod
    def calc_growth_rate_prefactors(p,T,e_sat,kelvin_effect,alpha=0.5):
        #capacitance = radius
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
    
    @staticmethod
    def calc_growth_rate_mini(radius,rhi,growth_prefactor,a_k,kelvin_effect):
        # Calculate the rate of change of mass for a single particle, given
        # a) particle-specific data (radius)
        # b) cell-specific data (rhi, growth_prefactor, a_k)
        capacitance = np.abs(radius)
        supersaturation = rhi - 1.0
        if kelvin_effect:
            kelvin_term = np.where(radius > 1.0e-15,1.0 - np.exp(a_k/radius),0.0)
            supersaturation += kelvin_term
        return growth_prefactor * capacitance * supersaturation
            
    
    @staticmethod
    def calc_growth_rate(p,T,rhi,radius,e_sat,kelvin_effect,alpha=0.5):
        # Calculate growth rate (kg ice/s) for a vector of
        # particles
        # p:     pressure in hPa
        # T:     temperature in K
        # rhi:   relative humidity as fraction
        # e_sat: saturation pressure in hPa
        # Total kg of ice taken up by each particle
        capacitance = radius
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
        supersaturation = rhi - 1.0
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
            kelvin_term = np.where(radius > 1.0e-15,1.0 - np.exp(a_k/radius),0.0)
            supersaturation = supersaturation + kelvin_term
        return alpha * 4.0 * np.pi * capacitance * supersaturation / (fki + fdi)
    
    def diffusion_limited_growth(self,met,alpha=0.5,rhi_gridded=None,radius=None):
        # Total kg of ice taken up by each particle per second
        if radius is None:
            radius = self.radius
        T_K = met.temperature_sample(self.y)
        y_idx = self.y_idx(met.grid)
        x_idx = self.x_idx(met.grid)
        e_sat_hPa = 0.01 * met.p_sat_ice[y_idx] # Only varies with altitude; is in Pa, not hPa (!)
        if rhi_gridded is None:
            rhi_gridded = met.relative_humidity_ice
        #rhi_frac = np.zeros(T.size)
        #for i in range(T.size):
        #    rhi_frac[i] = rhi_gridded[y_idx[i],x_idx[i]]
        rhi_frac = rhi_gridded[y_idx,x_idx]
        return calc_growth_rate(p_hPa,T_K,rhi_frac,radius,e_sat_hPa)
    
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
        
    def map_to_iwc(self,grid):
        # Returns ice water content, gridded, in kg/m3
        iwc = np.zeros(grid.shape)
        x_idx = self.x_idx(grid)
        y_idx = self.y_idx(grid)
        m_vec = self.cluster_mass
        for x,y,m in zip(x_idx,y_idx,m_vec):
            iwc[y,x] += m
        return iwc/grid.area # kg -> kg/m3
    
import scipy.spatial
import matplotlib.path
class aerosol_tri(aerosol):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.clear()
    
    def advect(self,*args,**kwargs):
        super().advect(*args,**kwargs)
        self.clear()
    
    def settle(self,*args,**kwargs):
        super().settle(*args,**kwargs)
        self.clear()
    
    def clear(self):
        self._tri = None
        self._points = None
        self._points_scaled = None
        self._hull = None
        self._tree = None
        self.grid_mapping = None
    
    # Avoid needless computations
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
        #voronoi, areas, xy_hull = self.create_voronoi(self.cluster_mass)
        
    @staticmethod
    def create_voronoi(self,vals):
        # Answer based on https://stackoverflow.com/a/30408825/2092484
        def PolyArea(x,y):
            return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))

        # Create a Voronoi mesh from point data
        # Add auxiliary data:
        # --> Area of each point
        # --> List of values associated with each point
        #n = len(x)
        #points = np.zeros((n,2))
        #points[:,0] = x
        #points[:,1] = y
        points = self.points
        n = points.shape[0]
        voronoi = scipy.spatial.Voronoi(points,incremental=False)
        hull = self.hull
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
                continue
            vtx_list = np.array(voronoi.regions[i_region])
            if np.any(vtx_list < 0):
                # Uses a vertex outside the diagram
                continue
            # Check if any of the vertices are outside the convex hull
            n_vtx = len(vtx_list)
            xy = voronoi.vertices[vtx_list,:]
            is_ok = np.all(hullpath.contains_points(xy))
            if not is_ok:
                continue
            area[i_point] = PolyArea(xy[:,0],xy[:,1])
        return voronoi, area, xy_hull
    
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
    
    # This isn't the right way to think about the problem. The points collectively indicate
    # a distribution of particles, as well as a distribution of ice mass. We could define
    # that field - not necessarily smoothly - by considering the intersection of the convex
    # hull and the Voronoi diagram. The (sometimes truncated) areas could be assumed to be
    # the area over which all N of the particles "held" by that vertex are distributed. This
    # then defines a continuous (albeit fractured) field of crystal number and mass density.
    # Alternatively, we could use inverse distance weighting?
    def interp_voids(self,grid):
        # Create new clusters at the center of any cell which is
        # within our convex hull but does not currently contain
        # a cluster
        self.assign_grid(grid) # Regenerate grid mapping
        clusters_per_cell, _ = self.clusters_per_cell(grid)
        void_cells = np.logical_and(np.logical_not(np.isnan(self.grid_mapping)),clusters_per_cell == 0)
        # How many new particles do we need?
        n_new = void_cells.size
        # Where should they go?
        grid_x, grid_y = np.meshgrid(grid.x_mid,grid.y_mid)
        x_new = grid_x[void_cells]
        y_new = grid_y[void_cells]
        simplex_list = self.grid_mapping[i_new]
        
        # What's the next valid cluster ID?
        new_ids = np.arange(n_new) + self.n_spawned
        for i_new in range(n_new):
            # Get the simplex this point is being added to
            simplex_idx = simplex_list[i_new]
            donor_points = self.tri.simplices[simplex_idx,:]
            # Get the distance of this point from the three vertices
            x_donors = self.x[donor_points]
            y_donors = self.y[donor_points]
            dx = x_donors - x_new[i_new]
            dy = y_donors - y_new[i_new]
            distance = np.sqrt((dx*dx) + (dy*dy))
        
        self.n_spawned += n_new

import scipy.integrate as sci_int
class aerosol_air_share(aerosol_tri):
    # This version of the class allows for air to be shared between clusters
    def __init__(self,*args,ode_solver='RK23',ode_atol=None,ode_rtol=None,assignment_approach: int=2,yx_scaling: float=5.0,**kwargs):
        super().__init__(*args,**kwargs)
        self.assignment_approach = assignment_approach # Exclusive assignment, nearest-neighbour
        self.ode_solver = ode_solver # Recommend either RK23 or RK45
        self.ode_modifiers = []
        self.ode_atol = ode_atol
        self.ode_rtol = ode_rtol
        
        # yx_scaling dictates how much more we care about y separation than x separation
        # if yx_scaling is 1, then we weight them equally. However, if (say) yx_scaling
        # is 2, then a separation of 20 m vertically is treated as equivalent to a 
        # separation of 40 m horizontally. This biases the grid assignment to encourage
        # formation of layers, on the basis that conditions are more likely to be
        # homogeneous in the x-direction.
        self.yx_scaling = yx_scaling
        
        # To avoid recomputation...
        self.__iwc_grid = None
        self.__r_grid = None
        self.__number_density = None
        self.__area_grid = None
        self.__cell_assignments = None
        self.__idx_1d_unique = None
    
    def clear(self,*args,**kwargs):
        super().clear(*args,**kwargs)
        self.__iwc_grid = None
        self.__number_density = None
        self.__r_grid = None
        self.__area_grid = None
        self.__cell_assignments = None
        self.__idx_1d_unique = None
    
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
                cluster_area = np.matmul(cell_assignments,area_1d) # Summed area for each cluster -> A_k, Nx1
                self.__iwc_grid.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),self.cluster_mass/cluster_area)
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
                cluster_area = np.matmul(cell_assignments,area_1d) # Summed area for each cluster -> A_k, Nx1
                self.__area_grid.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),self.surface_area/cluster_area)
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
                cluster_area = np.matmul(cell_assignments,area_1d) # Summed area for each cluster -> A_k, Nx1
                self.__number_density.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),self.crystals_per_cluster/cluster_area)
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
                cluster_area = np.matmul(cell_assignments,area_1d) # Summed area for each cluster -> A_k, Nx1
                self.__r_grid.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),self.radius)
        return self.__r_grid
    
    def debug_assign(self,grid):
        if self.n_clusters >= 3:
            # Use exclusive assignment to get the "weighted-mean" cluster ID
            cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=self.assignment_approach)
            #ca.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),self.cluster_ids)
            return cell_assignments, idx_1d_unique
        else:
            return None
    
    def assignments(self,grid):
        ca = np.zeros(grid.shape)
        if self.n_clusters >= 3:
            # Use exclusive assignment to get the "weighted-mean" cluster ID
            cell_assignments, idx_1d_unique = self.assign_cells(grid,approach=2)
            ca.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),self.cluster_ids)
            #ca.ravel()[idx_1d_unique] = np.matmul(cell_assignments.transpose(),np.ones(self.cluster_ids.size))
        return ca
    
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
        cluster_area = np.matmul(cell_assignments,area_1d) # Summed area for each cluster -> A_k, Nx1
        zeta_factor = (T_cells/(area_1d*e_sat_cells*100.0)) * R_water # gives RHi when multipled by mass per unit length -> zeta_j, Mx1
        alpha_factor = (1.0/self._mass_factor_cbrt) * np.power(self.crystals_per_cluster,2.0/3.0) / cluster_area # Does not change with each iteration
        beta_factor = area_1d * growth_prefactor # Does not change with each iteration
        B_factor = np.matmul(cell_assignments,beta_factor)
        beta_zeta = beta_factor * zeta_factor
        
        # y is expressed in kg of water to facilitate the conservation equation
        y = np.zeros(n_vars)
        y[:n_cells] = met.h2o_mass.flat[idx_1d_unique]
        y[n_cells:] = cluster_mass
        
        def rhs(t,y):
            # Calculate the rate of change of cell and cluster water mass in kg/s
            cluster_mass = y[n_cells:] # kg per cluster
            cell_mass = y[:n_cells] # kg per cell
            cluster_mass_cbrt = np.cbrt(cluster_mass)
            
            bmz = beta_zeta * cell_mass
            # Rate of change of CLUSTER mass (not crystal mass!) per second
            dmdt_clusters = alpha_factor * cluster_mass_cbrt * (np.matmul(cell_assignments,bmz) - B_factor)
            # Rate of change of cell water mass per second
            dmdt_cells = beta_factor * (1.0 - cell_mass * zeta_factor) * np.matmul(cell_assignments.transpose(),
                                                                                  alpha_factor*cluster_mass_cbrt)
            dmdt = np.concatenate([dmdt_cells,dmdt_clusters])
            return dmdt
        
        def jac(t,y):
            # Calculate the Jacobian of the system
            # This calculation assumes that cell_assignments is only 1 or 0!
            jac_mat = np.zeros((n_vars,n_vars))
            
            cluster_mass = y[n_cells:] # kg per cluster
            cell_mass = y[:n_cells] # kg per cell
            cluster_mass_cbrt = np.cbrt(cluster_mass)
            
            # Making this a bit more interpretable...
            # supersaturation = (cell_mass * zeta_factor) - 1.0
            
            bmz = beta_zeta * cell_mass
            sum_alpha_x_third = np.matmul(cell_assignments.transpose(),alpha_factor*cluster_mass_cbrt)
            b_1mmz = beta_factor * (1.0 - cell_mass * zeta_factor)
            # d(mass density)/d(mass)
            alpha_over_3xi23 = alpha_factor / (3.0 * cluster_mass_cbrt * cluster_mass_cbrt)
            
            # Calculate d(d cell mass /dt)/d(mass)
            for i_f in range(n_cells):
                i_row = i_f
                # Only non-zero value is change w.r.t. self
                jac_mat[i_row,i_row] = -1.0 * beta_zeta[i_row] * sum_alpha_x_third[i_row]
                local_factor = b_1mmz[i_row]
                # Only include values where there's an assignment (could probably speed up with np.nonzero)
                for i_x in range(self.n_clusters):
                    i_col = n_cells + i_x
                    if cell_assignments[i_x,i_f] > 0:
                        jac_mat[i_row,i_col] = local_factor * alpha_over_3xi23[i_x]
            
            # Calculate d(d cluster mass /dt)/d(mass)
            net_water_availability = np.matmul(cell_assignments,bmz) - B_factor
            for i_g in range(self.n_clusters):
                i_row = n_cells + i_g
                for i_w in range(n_cells):
                    i_col = i_w
                    if cell_assignments[i_g,i_w] > 0:
                        jac_mat[i_row,i_col] = alpha_factor[i_g] * cluster_mass_cbrt[i_g] * beta_zeta[i_w]
                jac_mat[i_row,i_row] = alpha_over_3xi23[i_g] * net_water_availability[i_g]
            return jac_mat
            
        solver_args = {}
        
        # Relative and absolute tolerances for the ODE integrator
        if self.ode_rtol is not None:
            solver_args['rtol'] = self.ode_rtol
        if self.ode_atol is not None:
            solver_args['atol'] = self.ode_atol
        
        # For implicit solvers, we can either provide the analytical Jacobian
        # or use a finite-difference estimate. If the Jacobian is desired, it
        # is advised to give the sparsity matrix which provides a significant
        # speedup.
        if self.ode_solver in ['Radau','BDF','LSODA']:
            # In general, use of 
            # Jacobian matrix (analytical or evaluated)
            if 'jac' in self.ode_modifiers:
                solver_args['jac'] = jac
            elif 'fixed' in self.ode_modifiers:
                # Use a single evaluation at the start
                # of the step
                solver_args['jac'] = jac(0,y)
                j = solver_args['jac']
            
            # Giving the sparsity
            if 'sparsity' in self.ode_modifiers:
                js = np.zeros((n_vars,n_vars))
                for i_f in range(n_cells):
                    js[i_f,i_f] = 1
                    js[i_f,n_cells:] = cell_assignments[:,i_f]

                for i_g in range(self.n_clusters):
                    i_row = n_cells + i_g
                    js[i_row,i_row] = 1
                    js[i_row,:n_cells] = cell_assignments[i_g,:]
                solver_args['jac_sparsity'] = js
        
        solution = sci_int.solve_ivp(rhs,[0,dt],y,method=self.ode_solver,**solver_args)
        y_updated = solution['y'][:,-1]
        
        new_cell_mass = y_updated[:n_cells]
        new_cluster_mass = y_updated[n_cells:]
        
        # Prevent cells going negative
        is_negative = new_cluster_mass < 0
        for i_cluster in range(self.n_clusters):
            if not is_negative[i_cluster]:
                continue
            sharing = cell_assignments[i_cluster,:] * area_1d / cluster_area[i_cluster] # Fraction of cluster in each cell
            new_cell_mass -= new_cluster_mass[i_cluster] * sharing
        new_cluster_mass[is_negative] = 0.0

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
    
    def assign_within_hull(self,grid,exclusive=True):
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
        
        n_participants = len(idx_1d_unique)
        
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
        
class aerosol_nn_split(aerosol_air_share):
    def __init__(self,*args,max_separation: float=np.inf,share_limit=None,**kwargs):
        # max_separation is the maximum distance two points can be apart
        # before void filling will be activated. Void filling adds new
        # superparticles at the centers of grid cells which do not contain
        # any but which are located within the convex hull
        self.max_separation = max_separation
        self.share_limit = share_limit
        self.fill_voids = (max_separation is not None) and (not np.isinf(max_separation))
        self.merge_groups = (share_limit is not None) and (not np.isinf(share_limit))
        self.max_create_rate = np.inf # Maximum number of new superparticles per second
        super().__init__(*args,**kwargs)
    
    def grow(self,met,dt):
        # If no clusters, nothing to do!
        if self.n_clusters == 0:
            return
        
        if self.merge_groups:
            self.merge_clusters(met)
        
        if self.fill_voids and self.n_clusters > 2:
            self.insert_new_points(met,max_new=self.max_create_rate*dt)
        
        # Continue to standard growth
        super().grow(met,dt)
    
    def merge_clusters(self,met):
        # Low priority; clusters rarely share cells after the first
        # hour or so
        clusters_per_cell, cluster_parents = self.clusters_per_cell(grid)
        merge_targets = cluster_parents[clusters_per_cell > self.share_limit]
        raise ValueError('Cluster merging not yet implemented')
    
    def insert_new_points(self,met,max_new=np.inf):
        # Figure out how many clusters there are per cell
        grid = met.grid
        
        # Regenerate this even if it was calculated before - it has changed!
        clusters_per_cell, cluster_parents = self.clusters_per_cell(grid)
        
        # Assign all grid cells to at least one cluster
        #self.assign_grid(grid) # Regenerate grid mapping
        grid_x, grid_y = np.meshgrid(grid.x_mid,grid.y_mid) # shape of grid_x is [ny,nx]
            
        # Parent cells of the existing grid cells
        x_idx = self.x_idx(met.grid)
        y_idx = self.y_idx(met.grid)
        idx_1d = (y_idx * met.grid.nx) + x_idx
            
        # Identify cells which are within the convex hull but do not contain clusters
        in_contrail = self.in_contrail(grid_x,grid_y)
        needs_assignment = np.logical_and(clusters_per_cell == 0,in_contrail)
        n_extra = np.sum(needs_assignment)
            
        # Skip remaining logic if there are no candidatess
        if n_extra == 0:
            return
            
        # Provide 1D views on the grid (.flat would provide an iterator)
        grid_x_flat = grid_x.ravel()
        grid_y_flat = grid_y.ravel()
        
        yx_scaling = self.yx_scaling
        idx_1d_extra = np.flatnonzero(needs_assignment)
        xy_extra = np.c_[grid_x[needs_assignment],grid_y[needs_assignment]*yx_scaling]
        nn_distances, nn_cluster_idx = self.tree.query(xy_extra)
            
        # Filter by nn_distances < self.max_separation
        # Randomly permute the remaining points
        # Add sequentially, keeping the x and y positions
        # For each new point check whether min(dx^2 + dy^2) < max_sep^2
        # (faster than taking the square root and result is the same)
        if self.max_separation > 0:
            # Filter out points already too close to existing clusters
            valid = nn_distances > self.max_separation
            n_valid = np.sum(valid)
            
            if n_valid == 0:
                return
            
            # Permute the proposed new points
            new_order = self.rng.permutation(n_valid)
            idx_1d_extra = idx_1d_extra[valid][new_order]
            nn_distances = nn_distances[valid][new_order]
            nn_cluster_idx = nn_cluster_idx[valid][new_order]
                
            # Which of the proposed points will we keep?
            keep_list = np.full((n_valid),False)
                
            # We will need to keep a list of all locations so far inserted
            x_inserted = np.zeros(n_valid) + np.nan
            y_inserted = np.zeros(n_valid) + np.nan
                
            x_candidates = xy_extra[:,0][valid][new_order]
            y_candidates = xy_extra[:,1][valid][new_order]
                
            # Always insert the first point
            keep_list[0] = True
            x_inserted[0] = x_candidates[0]
            y_inserted[0] = y_candidates[0]
            n_new = 1
            max_2 = self.max_separation*self.max_separation
            for i_new in range(1,n_valid):
                test_x = x_candidates[i_new]
                test_y = y_candidates[i_new]
                dx = test_x - x_inserted[:n_new]
                dy = (test_y - y_inserted[:n_new])*yx_scaling
                    
                # Test if the point is within the max separation
                # distance of any newly inserted_ point
                if np.min(dy*dy + dx*dx) < max_2:
                    continue
                        
                keep_list[i_new] = True
                x_inserted[n_new] = test_x
                y_inserted[n_new] = test_y
                n_new += 1
            
            # Filter the index lists
            nn_cluster_idx = nn_cluster_idx[keep_list]
            idx_1d_extra = idx_1d_extra[keep_list]
            #print(f'Inserting {n_new:d} points of {n_valid:d} valid and {n_extra:d} total candidates')
        else:
            # Insert everything (likely to be expensive!)
            n_new = n_extra
        
        # Limit creation rate if necessary
        if n_new > max_new:
            n_new = int(max_new)
            nn_cluster_idx = nn_cluster_idx[:n_new]
            idx_1d_extra = idx_1d_extra[:n_new]
        
        areas_1d = grid.area.flat
        n_clusters_new = self.n_clusters + n_new
        assert n_clusters_new <= self.n_clusters_max, 'Exceeded maximum cluster count'
        crystals_per_cluster_new = np.zeros(n_clusters_new)
        radius_new = np.zeros(n_clusters_new)
        x_new = np.zeros(n_clusters_new)
        y_new = np.zeros(n_clusters_new)
        cluster_ids_new = np.zeros(n_clusters_new)
            
        # Copy in old values
        x_new[:self.n_clusters] = self.x
        y_new[:self.n_clusters] = self.y
        crystals_per_cluster_new[:self.n_clusters] = self.crystals_per_cluster
        radius_new[:self.n_clusters] = self.radius
        cluster_ids_new[:self.n_clusters] = self.cluster_ids
            
        # Assign new cluster IDs
        cluster_ids_new[self.n_clusters:] = np.arange(self.n_spawned,self.n_spawned + n_new).astype(int)
            
        i_max = self.n_clusters
        for i_cluster in range(self.n_clusters):
            children = nn_cluster_idx == i_cluster
            n_children = np.sum(children)
            if n_children == 0:
                continue
            idx_children = idx_1d_extra[children]
            source_area = areas_1d[idx_1d[i_cluster]]
            child_areas = areas_1d[idx_children]
            new_area = np.sum(child_areas) + source_area
            total_crystals = crystals_per_cluster_new[i_cluster]
            num_dens = total_crystals/new_area
            crystals_per_cluster_new[i_cluster] = num_dens * source_area
            i_children = range(i_max,i_max+n_children)
            crystals_per_cluster_new[i_children] = num_dens * child_areas
            x_new[i_children] = grid_x_flat[idx_children]
            y_new[i_children] = grid_y_flat[idx_children]
            radius_new[i_children] = radius_new[i_cluster]
            i_max += n_children
            
        # Overwrite the old values
        self.n_clusters = n_clusters_new
        self.cluster_ids = cluster_ids_new.astype(int)
        self.x = x_new
        self.y = y_new
        self.radius = radius_new
        self.crystals_per_cluster = crystals_per_cluster_new
        self.n_spawned += n_new
        #NB: If n_spawned > n_clusters_max, point-wise data storage will fail