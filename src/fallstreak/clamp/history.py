import numpy as np
from ..common.phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro
from .aerosol import aerosol
from .met_arbitrary import met_obj
from .grid import grid_obj

class history_data_obj:
    # Object to store data
    def __init__(self,n_clusters_max = None, gridded_vars = ['iwc','rhi','ndens','r'], store_point_timeseries: bool = False, n_t: int=1000, rf_method=None,
                 store_rf_state: bool = True, store_vfall: bool = True, store_T_profile: bool = True):
        # Store the dimensions of arrays which might be extended over time
        self.i_store = 0
        self.n_max = n_t
        self.n_pts = n_clusters_max
        self.rf_method = rf_method

        # Registries of variables with different dimensionalities
        self.vars_1d = [] # 1D vectors which change size over time
        self.vars_2d = [] # 2D arrays which change size over time
        self.vars_0d = [] # Scalar - e.g. time
        self.vars_p = [] # Variables with a size of N (points)
        
        self.vars_0d += ['t','t_cpu','n_total','mass','area','segment_length','temperature_offset']
        if self.rf_method is not None:
            self.vars_0d += ['rf_sw','rf_lw','rf_net','sza','width','ef','optical_depth','extinction']
            # Also store the state variables needed to reconstruct RF later if needed
            if store_rf_state:
                self.vars_0d += ['rf_iwc','rf_reff','rf_cloud_temperature','rf_layer_depth']

        # Only store grid data if we want to store gridded output
        if gridded_vars is not None and len(gridded_vars) > 0:
            self.vars_1d += ['x_edge','y_edge','temperature']
            self.vars_2d += [f'{x.lower()}_grid' for x in gridded_vars]
        elif store_T_profile:
            self.vars_1d += ['y_edge','temperature']
        self.store_point_timeseries = store_point_timeseries
        if self.store_point_timeseries:
            self.vars_p += ['x','y','radius','rhi']
            self.vars_p += ['crystals_per_cluster']
            if store_vfall:
                self.vars_p += ['vfall']
        
        self.initialize_storage()

    def initialize_storage(self):
        for var in self.vars_0d:
            setattr(self,var,np.zeros(self.n_max) + np.nan)
        for var in self.vars_1d + self.vars_2d:
            setattr(self,var,[])
        for var in self.vars_p:
            setattr(self,var,np.zeros((self.n_max,self.n_pts)) + np.nan)
            
        self.store_iwc = 'iwc_grid' in self.vars_2d
        self.store_rhi = 'rhi_grid' in self.vars_2d
        self.store_ndens = 'ndens_grid' in self.vars_2d
        self.store_radius = 'r_grid' in self.vars_2d
        self.store_area = 'area_grid' in self.vars_2d
        self.store_vfall = 'vfall' in self.vars_p
        self.store_extinction = 'extinction_grid' in self.vars_2d
        # Currently this is calculated if RF calculation is enabled
        self.store_optical_depth = 'optical_depth' in self.vars_0d

        # How many cluster IDs have been used?
        self.n_points_used = 0
    
    @property
    def name(self):
        return 'history'
    
    @property
    def config(self):
        config = {}
        for key in ['vars_0d','vars_1d','vars_2d','vars_p','n_max','store_point_timeseries']:
            config[key] = getattr(self,key)
        return config
    
    def save(self,f,save_2d=True):
        # Serialize the object with just enough data to recover it
        save_dict = dict()
        for label, vec in zip(['0D','P'],[self.vars_0d,self.vars_p]):
            is_point_data = label == 'P'
            for var in vec:
                data = getattr(self,var)
                # Avoid saving a whole bunch of NaN values
                if is_point_data:
                    data = data[...,:self.n_points_used]
                save_dict[var + '__' + label] = data
        n_valid = np.sum(np.logical_not(np.isnan(self.t)))
        # Ragged data needs to be specially handled. Save each sample
        # as a separate variable
        ragged_vars = []
        ragged_var_names = []
        if save_2d:
            ragged_vars += [self.vars_1d,self.vars_2d]
            ragged_var_names += ['1D','2D']
        elif 'temperature' in self.vars_1d:
            ragged_vars += [self.vars_1d]
            ragged_var_names += ['1D']
        print('RAGGED_VARS', ragged_vars) # DEBUG DEBUG DEBUG
        if len(ragged_vars) > 0:
            for ragged_var_name, vec in zip(ragged_var_names, ragged_vars):
                for var in vec:
                    var_label = var + '__' + ragged_var_name + 'T'
                    all_data = getattr(self,var)
                    for i_sample in range(n_valid):
                        save_dict[f'{var:s}__{ragged_var_name:s}T{i_sample:08d}'] = all_data[i_sample]
                
        np.savez(f,allow_pickle=False,**save_dict)
    
    @classmethod
    def load(cls, f, mmap_mode='c'):
        # Recover a full history object from stored data
        data_full = np.load(f,allow_pickle=False,mmap_mode=mmap_mode)
        var_list = data_full.keys()
        vars_0d = [x[:-4] for x in var_list if x.endswith('__0D')]
        vars_p = [x[:-3] for x in var_list if x.endswith('__P')]
        vars_1d = []
        vars_2d = []
        data_1d = {}
        data_2d = {}
        # The 1D and 2D data arrays are "ragged" so need to be rebuilt
        for var in var_list:
            if '__1DT' in var:
                var_split = var.split('__1DT')
                targ_list = vars_1d
                targ_data = data_1d
            elif '__2DT' in var:
                var_split = var.split('__2DT')
                targ_list = vars_2d
                targ_data = data_2d
            else:
                continue
            i_sample = int(var_split[-1])
            var_name = var_split[0]
            if var_name not in targ_list:
                targ_list.append(var_name)
                targ_data[var_name] = []
            while len(targ_data[var_name]) < (i_sample+1):
                targ_data[var_name].append(None)
            targ_data[var_name][i_sample] = data_full[var]
        n_t = len(data_full['t__0D'])
        n_valid = np.sum(np.logical_not(np.isnan(data_full['t__0D'])))
        store_point_timeseries = len(vars_p) > 0
        gridded_vars = [x.replace('_grid','') for x in vars_2d]
        # If point data wasn't output then we don't actually know how many there are,
        # but it also shouldn't really matter - just use a placeholder
        n_points = None if not store_point_timeseries else data_full['x__P'].shape[-1]
        loaded_history = cls(n_clusters_max=n_points,
                             gridded_vars=gridded_vars,
                             store_point_timeseries=store_point_timeseries,
                             n_t=n_t)
        for var_list, var_suffix in zip([vars_0d,vars_p],['0D','P']):
            for var in var_list:
                setattr(loaded_history,var,data_full[var + '__' + var_suffix])
        for var_list, targ_data in zip([vars_1d,vars_2d],[data_1d,data_2d]):
            for var in var_list:
                setattr(loaded_history,var,targ_data[var])
        loaded_history.i_store = n_valid
        # Assume for now that the RF method is not stored - user must reattach if needed
        loaded_history.rf_method = None
        return loaded_history
    
    def get_variable(self,var,return_name=False,integrated=False):
        """Return a stored variable and a human-readable y-axis label.

        Parameters
        ----------
        var : str
            Name of the variable to retrieve. A suffix of ``" x width"`` may
            be appended to request multiplication by the stored contrail width.

        return_name : bool, optional
            If True, also return a human-readable name for the variable (without units).    
        
        integrated : bool, optional
            If True, return the integrated value of the variable over time.

        Returns
        -------
        tuple
            ``(data, ylabel)`` where ``data`` is a copy of the stored array
            (optionally multiplied by width) and ``ylabel`` is a formatted
            plotting label. If the variable is not available, returns
            ``(None, None)``.
        """
        
        width_mult = ' x width' in var
        if width_mult:
            var_short = var.replace(' x width','')
            mult = self.width
        else:
            var_short = var
            mult = 1.0
        
        data_raw = getattr(self,var_short,None)

        if data_raw is None:
            if return_name:
                return None, None
            return None

        # Use a copy to avoid accidentally modifying the stored data
        data = data_raw.copy() * mult

        # Energy forcing is already integrated, so don't integrate again
        if integrated and (not var_short == 'ef'):
            # Need a delta-t for the last entry
            dt = np.diff(np.concatenate((self.t[:self.i_store], [self.t[self.i_store-1]+(self.t[self.i_store-1]-self.t[self.i_store-2])])))
            data[:self.i_store] = np.nancumsum(data[:self.i_store] * dt, axis=0)
        
        if var_short == 'ef':
            ylabel = 'Cumulative energy\nforcing, J/m'
        elif var_short == 'area':
            ylabel = 'Ice sfc. area, m$^2$'
        elif var_short == 'mass':
            ylabel = 'Mass, kg/m'
        elif var_short == 'n_total':
            ylabel = 'Number, #/m'
        elif var_short == 'segment_length':
            ylabel = 'Segment length, m'
        elif var_short == 'rf_net':
            ylabel = 'Net RF, W/m'
        elif var_short == 'rf_sw':
            ylabel = 'SW RF, W/m'
        elif var_short == 'rf_lw':
            ylabel = 'LW RF, W/m'
        elif var_short == 'sza':
            ylabel = 'Solar zenith angle, $^\\circ$'
        elif var_short == 'width':
            ylabel = 'Contrail width, m'
        else:
            ylabel = var
        if 'RF' in ylabel and (not width_mult):
            ylabel += '$^2$'
        
        if return_name:
            return data, ylabel
        return data
    
    def quickplot(self,ax_arr=None,label=None,vars=None,**kwargs):
        import matplotlib.pyplot as plt
        if vars is None:
            plot_vars = ['n_total','mass','area','segment_length']
            if self.rf_method is not None:
                plot_vars += ['rf_sw','rf_lw','rf_net x width','width','sza','ef']
        else:
            plot_vars = vars
        
        n_plots = len(plot_vars)
        if n_plots == 1:
            n_x = 1
        else:
            n_x = 2
        n_y = int(np.ceil(n_plots/n_x))
        if ax_arr is None:
            f, ax_arr = plt.subplots(n_y,n_x,figsize=(7*n_x,4*n_y),squeeze=False,sharex=True)
            if n_plots % n_x != 0:
                for ax in ax_arr.ravel()[n_plots:]:
                    ax.set_visible(False)
        else:
            f = ax_arr.ravel()[0].figure

        t = self.t/3600.0
        for i_var, var in enumerate(plot_vars):
            ax = ax_arr.ravel()[i_var]
            ax.set_xlim(0,max(max(t),ax.get_xlim()[1]))
            i_y = i_var//2
            if i_y == (n_y-1):
                ax.set_xlabel('Time, hours')
            
            data, ylabel = self.get_variable(var,return_name=True)
            ax.set_ylabel(ylabel)

            if data is None:
                ax.text(0.5, 0.5, 'Data not stored', ha='center', va='center', transform=ax.transAxes)
            else:
                if var == 'rf_net':
                    ax.axhline(0,color='k',ls='--')
                ax.plot(t,data,label=label,**kwargs)
            
        return f, ax_arr
    
    def quickplot_slice(self,ax_arr=None,time=3600.0,**kwargs):
        import matplotlib.pyplot as plt
        if time > np.nanmax(self.t):
            print('Requested time for quickplot_slice exceeds stored time range.')
            return ax_arr.ravel()[0].figure if ax_arr is not None else None, ax_arr
        if ax_arr is None:
            f, ax_arr = plt.subplots(2,2,figsize=(12,12),sharey=True,sharex=True)
        else:
            f = ax_arr.ravel()[0].figure
        t_idx = np.nanargmin(np.abs(self.t - time))
        hours = int(self.t[t_idx] // 3600)
        minutes = int((self.t[t_idx] % 3600) // 60)
        seconds = int(self.t[t_idx] % 60)
        time_label = f't={hours:02d}:{minutes:02d}:{seconds:02d}'
        x_edge = self.x_edge[t_idx]
        y_edge = self.y_edge[t_idx]
        if self.store_iwc:
            im = ax_arr[0,0].pcolormesh(x_edge,y_edge,self.iwc_grid[t_idx]*1.0e6,**kwargs)
            cb = plt.colorbar(im,ax=ax_arr[0,0])
            cb.set_label('IWC, mg/m$^3$')
            ax_arr[0,0].set_title(f'IWC at {time_label}')
        else:
            ax_arr[0,1].text(0.5, 0.5, '2D IWC data not stored', 
                             ha='center', va='center', transform=ax_arr[0,1].transAxes)
        if self.store_rhi:
            import matplotlib.colors as mcolors
            rhi_data = self.rhi_grid[t_idx]*100.0
            # Create a diverging colormap centered at 100%
            norm = mcolors.TwoSlopeNorm(vmin=kwargs.get('vmin', np.min(rhi_data)), vcenter=100.0, vmax=kwargs.get('vmax', np.max(rhi_data)))
            kwargs_copy = kwargs.copy()
            kwargs_copy.pop('vmin', None)
            kwargs_copy.pop('vmax', None)
            im = ax_arr[0,1].pcolormesh(x_edge,y_edge,rhi_data, cmap='RdBu_r', norm=norm, **kwargs_copy)
            cb = plt.colorbar(im,ax=ax_arr[0,1])
            cb.set_label('RHi, %')
            ax_arr[0,1].set_title(f'RHi at {time_label}')
        else:
            ax_arr[0,1].text(0.5, 0.5, '2D RHi data not stored', 
                             ha='center', va='center', transform=ax_arr[0,1].transAxes)
        if self.store_radius:
            im = ax_arr[1,0].pcolormesh(x_edge,y_edge,self.r_grid[t_idx]*1.0e6,**kwargs)
            cb = plt.colorbar(im,ax=ax_arr[1,0])
            cb.set_label('Radius, µm')
            ax_arr[1,0].set_title(f'Radius at {time_label}')
        else:
            ax_arr[1,0].text(0.5, 0.5, '2D radius data not stored', 
                             ha='center', va='center', transform=ax_arr[1,0].transAxes)
        if self.store_ndens:
            im = ax_arr[1,1].pcolormesh(x_edge,y_edge,self.ndens_grid[t_idx],**kwargs)
            cb = plt.colorbar(im,ax=ax_arr[1,1])
            cb.set_label('Number density, #/m$^3$')
            ax_arr[1,1].set_title(f'Number density at {time_label}')
        else:
            ax_arr[1,1].text(0.5, 0.5, '2D number density data not stored', 
                     ha='center', va='center', transform=ax_arr[1,1].transAxes)
        return f, ax_arr

    @property
    def store_2d(self):
        return len(self.vars_2d) > 0
    
    # Define a special property which only returns
    # time (t) up to the latest stored value
    @property
    def t_vec(self):
        return self.t[:self.i_store]
    
    def store(self,t: float,aerosol_pop: aerosol,met: met_obj, segment_length=1000.0, t_cpu: float|None = None):
        # Store all relevant data
        i = self.i_store
        if i >= self.n_max:
            #print('EXTENDING HISTORY')
            for var in self.vars_0d + self.vars_p:
                self.extend(var,i*2)
            self.n_max = i*2
        
        # 0D variables
        self.t[i] = t
        self.t_cpu[i] = t_cpu if t_cpu is not None else np.nan
        self.mass[i] = np.sum(aerosol_pop.cluster_mass) # kg ice/m
        self.n_total[i] = np.sum(aerosol_pop.crystals_per_cluster) # #/m
        self.area[i] = aerosol_pop.surface_area_total # m2
        self.segment_length[i] = segment_length
        self.temperature_offset[i] = met.T_offset_gravity_waves # K

        layer_width = None
        if self.rf_method is not None:
            (iwc, reff, sza, cloud_temperature, layer_width, layer_depth, shape, rf_sw, rf_lw, rf_net) = \
                                                            self.rf_method.rf_from_state(
                                                                aerosol_pop,met,met.t_init,seconds_since_start=t,
                                                                sfc_temperature=280.0,sfc_albedo=0.3,
                                                                lwc_od=0.0,latitude=met.latitude,longitude=met.longitude)
            self.rf_sw[i] = rf_sw
            self.rf_lw[i] = rf_lw
            self.rf_net[i] = rf_net
            self.width[i] = layer_width
            self.sza[i] = sza
            # EF is integrated
            if i > 0:
                self.ef[i] = self.ef[i-1] + (rf_net * layer_width * (t - self.t[i-1]))
            else:
                self.ef[i] = 0.0

            # Also store the variables needed to reconstruct RF later if needed
            if hasattr(self,'rf_iwc'):
                self.rf_iwc[i] = iwc
                self.rf_reff[i] = reff
                self.rf_cloud_temperature[i] = cloud_temperature
                self.rf_layer_depth[i] = layer_depth

        grid = met.grid

        # Only compute the ones we need to store, since some of them can be expensive to compute and we don't want to compute them if we're not going to store them
        # This also allows us to reuse the same computed variable for multiple outputs if needed (e.g. IWC is needed for both the IWC grid and the extinction grid, so we only compute it once if we're storing both)
        stored_iwc = None
        stored_radius = None
        stored_extinction_grid = None
        
        if 'temperature' in self.vars_1d or self.store_2d:
            self.y_edge.append(grid.y_edge.copy())
            self.temperature.append(met.T_mean.copy())
            print('N_TEMPERATURE', len(self.temperature)) # DEBUG DEBUG DEBUG
        
        if self.store_2d:
            # Variable-size 1D variables
            self.x_edge.append(grid.x_edge.copy())
        
            # Variable-size 2D variables
            if self.store_iwc:
                stored_iwc = aerosol_pop.map_to_iwc(grid)
                self.iwc_grid.append(stored_iwc)
            if self.store_rhi:
                self.rhi_grid.append(met.relative_humidity_ice.copy())
            if self.store_ndens:
                self.ndens_grid.append(aerosol_pop.map_to_number_density(grid))
            if self.store_radius:
                stored_radius = aerosol_pop.map_to_radius_grid(grid)
                self.r_grid.append(stored_radius)
            if self.store_area:
                self.area_grid.append(aerosol_pop.map_to_area_grid(grid))
            if self.store_extinction:
                stored_extinction_grid, vertical_od, horizontal_od = aerosol_pop.compute_extinction(grid,iwc_grid=stored_iwc,r_eff_grid=stored_radius)
                self.extinction_grid.append(stored_extinction_grid)

        if self.store_optical_depth:
            if stored_extinction_grid is None:
                stored_extinction_grid, vertical_od, horizontal_od = aerosol_pop.compute_extinction(grid,iwc_grid=stored_iwc,r_eff_grid=stored_radius)
            if layer_width is None:
                iwc, reff, cloud_temperature, layer_depth, layer_width = calculate_layer_average_properties(aerosol_pop,met)
            total_od = np.sum(vertical_od * np.diff(grid.x_edge))/layer_width
            # Units of meters?
            self.optical_depth[i] = total_od
            # Units of meters
            self.extinction[i] = np.sum(stored_extinction_grid * grid.area)

        # Point-size variables
        if self.store_point_timeseries:
            self.store_point_data(t,aerosol_pop,met)
            
        # The next storage time..
        self.i_store += 1
    
    def store_point_data(self,t,aerosol_pop: aerosol,met: met_obj):
        grid = met.grid
        # Append data to the array
        i = self.i_store
        self.t[i] = t
        if aerosol_pop.cluster_ids.size > 0:
            max_id = int(np.nanmax(aerosol_pop.cluster_ids) + 1)
        else:
            max_id = 0
        self.n_points_used = max(self.n_points_used,max_id)
        try:
            self.crystals_per_cluster[i,aerosol_pop.cluster_ids] = aerosol_pop.crystals_per_cluster
        except Exception as e:
            # Provide some additional information for a common use case
            if max_id > self.crystals_per_cluster.shape[-1]:
                print('Ran out of space to store individual cluster histories. Either increase n_clusters_max in the aerosol class or disable per-point timeseries storage.')
            raise
        x = aerosol_pop.x
        y = aerosol_pop.y
        self.x[i,aerosol_pop.cluster_ids] = x
        self.y[i,aerosol_pop.cluster_ids] = y
        self.radius[i,aerosol_pop.cluster_ids] = aerosol_pop.radius
        x_idx = aerosol_pop.x_idx(grid)
        y_idx = aerosol_pop.y_idx(grid)
        self.rhi[i,aerosol_pop.cluster_ids] = met.relative_humidity_ice[(y_idx,x_idx)]
        if self.store_vfall:
            self.vfall[i,aerosol_pop.cluster_ids] = aerosol_pop.calc_fall_speed(met)
    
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
        #return np.einsum('i,ij->ij',self.crystals_per_cluster,mass)
        return self.crystals_per_cluster * mass
    
    @property
    def mass_weighted_altitude(self):
        weighting = self.cluster_mass
        return np.nansum(self.y*weighting,axis=-1)/np.nansum(weighting,axis=-1)
    
    @property
    def number_weighted_altitude(self):
        # As long as crystals_per_cluster is constant, this is just the average of aerosol_y. Keeping the more complex
        # definition to futureproof against the possibility of variable crystals per cluster
        weighting = self.crystals_per_cluster
        return np.nansum(self.y*weighting,axis=-1)/np.nansum(weighting,axis=-1)

    def calculate_rf_from_stored_state(self, sfc_temperature: np.ndarray | float = 280.0, sfc_albedo: np.ndarray | float = 0.3,
                                        lwc_od: np.ndarray | float = 0.0, shape: str = 'aggregates', overwrite_existing: bool = False):
        if self.rf_method is None:
            raise ValueError('No RF method attached to history object - cannot calculate RF from stored state.')
        n_t = self.i_store
        rf_sw = np.zeros(n_t) + np.nan
        rf_lw = np.zeros(n_t) + np.nan
        rf_net = np.zeros(n_t) + np.nan
        # Handle the case where inputs are scalars
        if isinstance(sfc_temperature, (int, float)):
            sfc_temperature = np.ones(n_t) * sfc_temperature
        if isinstance(sfc_albedo, (int, float)):
            sfc_albedo = np.ones(n_t) * sfc_albedo
        if isinstance(lwc_od, (int, float)):
            lwc_od = np.ones(n_t) * lwc_od
        for i in range(n_t):
            iwc = self.rf_iwc[i]
            reff = self.rf_reff[i]
            sza = self.sza[i]
            cloud_temperature = self.rf_cloud_temperature[i]
            layer_depth = self.rf_layer_depth[i]
            rf_sw[i], rf_lw[i], rf_net[i] = self.rf_method.calculate_rf(iwc,reff,cloud_temperature,sfc_temperature[i],sfc_albedo[i],layer_depth,lwc_od[i], shape, sza)
        if overwrite_existing:
            self.rf_sw[:n_t] = rf_sw
            self.rf_lw[:n_t] = rf_lw
            self.rf_net[:n_t] = rf_net
        return rf_sw, rf_lw, rf_net

    # Methods       
    def animate_rhi(self,*args,**kwargs):
        return self.animate_gridded('RHi',*args,**kwargs)
    
    def animate_iwc(self,*args,**kwargs):
        return self.animate_gridded('IWC',*args,**kwargs)
    
    def animate_radius(self,*args,**kwargs):
        return self.animate_gridded('radius',*args,**kwargs)
    
    def animate_area(self,*args,**kwargs):
        return self.animate_gridded('area',*args,**kwargs)
    
    def animate_gridded(self,quantity='IWC',clim=None,cmap=None,xlim=None,ylim=None,log_color=False,regrid=True,ax=None,
                        gif_filename=None):
        """Animate a stored quantity such as ice water content on a gridded field.
        Returns an animation which can be displayed (in a notebook) using
        
        from IPython.display import HTML
        HTML(ani.to_jshtml())

        Keyword arguments:
        quantity -- the quantity to be gridded (default 'IWC')
        clim -- range of values to be plotted (default is determined from data)
        xlim -- maximum x range as a tuple (default is determined from data)
        ylim -- maximum y range as a tuple (default is determined from data)
        log_color -- boolean indicating whether to use a logarithmic color scale (default False)
        regrid -- whether to regrid data to a single common grid (default True)
        ax -- axes to use for plotting (default is to create new axes)
        gif_filename -- filename to save to (default is to not save a file)
        """
        import matplotlib.pyplot as plt
        import matplotlib.animation
        if quantity.lower() == 'iwc':
            clim_min = 0
            data = self.iwc_grid
            mult = 1.0e6 # kg/m3 -> mg/m3 (1.0e-3 for g/cm3)
            label = 'IWC, mg/m$^3$'
        elif quantity.lower() == 'rhi':
            clim_min = 90
            data = self.rhi_grid
            mult = 100.0
            label = 'RH$_i$, %'
        elif quantity.lower() == 'radius':
            data = self.r_grid
            mult = 1.0e6
            clim_min = 0
            label = 'Radius, µm'
        elif quantity.lower() == 'area':
            data = self.area_grid
            mult = 1.0e4
            clim_min = 0
            label = 'Surface area, cm$^2$/m$^3$'
        else:
            raise ValueError(f'Quantity {quantity} not recognized.')
        
        im_args = {}
        if clim is None:
            clim = [clim_min,mult*max([np.max(i) for i in data])]
            if log_color:
                clim[0] = 1.0e-10
        if log_color:
            from matplotlib.colors import LogNorm
            im_args = {'norm': LogNorm(vmin=clim[0], vmax=clim[1])}
        
        if xlim is None:
            xlim = [min([np.min(x) for x in self.x_edge]),max([np.max(x) for x in self.x_edge])]
        if ylim is None:
            ylim = [min([np.min(x) for x in self.y_edge]),max([np.max(x) for x in self.y_edge])]
            
        if regrid:
            import scipy.interpolate
            nx_plot = 200
            ny_plot = 100
            xe_plot = np.linspace(xlim[0],xlim[1],nx_plot+1)
            ye_plot = np.linspace(ylim[0],ylim[1],ny_plot+1)
            dx_plot = xe_plot[1] - xe_plot[0]
            xm = (xe_plot[:-1] + xe_plot[1:]) * 0.5
            ym = (ye_plot[:-1] + ye_plot[1:]) * 0.5
            xmg, ymg = np.meshgrid(xm,ym)
            data_plot = []
            x0 = np.nan
            y0 = np.nan
            # Interpolate every frame's data onto one grid
            for i in range(len(data)):
                xe_curr = self.x_edge[i]
                ye_curr = self.y_edge[i]
                dx = xe_curr[1] - xe_curr[0]
                method = 'linear' if dx > dx_plot else 'nearest'
                xm_curr = (xe_curr[1:] + xe_curr[:-1])*0.5
                ym_curr = (ye_curr[1:] + ye_curr[:-1])*0.5
                xmcg, ymcg = np.meshgrid(xm_curr,ym_curr)
                #interp = scipy.interpolate.LinearNDInterpolator(list(zip(xmcg,ymcg)),data[i])
                data_plot.append(scipy.interpolate.interpn((xm_curr,ym_curr),
                                                           data[i].transpose(),
                                                           (xmg,ymg),method=method,
                                                           bounds_error=False))
        else:
            xe_plot = self.x_edge[0]
            ye_plot = self.y_edge[0]
            data_plot = data
        
        gen_new_figure = (ax is None)
        if gen_new_figure:
            f, ax = plt.subplots()
        else:
            f = ax.figure
            
        im = ax.pcolormesh(xe_plot,ye_plot,mult*data_plot[0],**im_args)
        
        # Colors
        cb = plt.colorbar(im,ax=ax,orientation='vertical')
        cb.set_label(label)
        im.set_clim(clim)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        if cmap is None:
            cmap = 'viridis'
        
        im.set_cmap(cmap)
            
        # Make sure the background is zeros
        ax.set_facecolor(plt.colormaps[cmap](0))
        
        if regrid:
            def animate(i):
                im.set_array(mult*data_plot[i])
                
                t = self.t[i]
                n_hours = np.floor(t/3600.0)
                n_min = np.floor((t - (n_hours*3600.0))/60.0)
                ax.set_title(f'Time: {n_hours:2.0f}h{n_min:2.0f}m')
        else:
            im_container = [im]
            def animate(i):
                # Can no longer use im.set_array, as the dimensions change continuously
                im_container.pop()
                im = ax.pcolormesh(self.x_edge[i],self.y_edge[i],mult*data[i],**im_args)
                if cmap is not None:
                    im.set_cmap(cmap)
                im.set_clim(clim)
                im_container.append(im)

                t = self.t[i]
                n_hours = np.floor(t/3600.0)
                n_min = np.floor((t - (n_hours*3600.0))/60.0)
                ax.set_title(f'Time: {n_hours:2.0f}h{n_min:2.0f}m')
            
        ani = matplotlib.animation.FuncAnimation(f,animate,frames=len(data))
        # Write the following two lines to then actually show the animation
        # from IPython.display import HTML
        # HTML(ani.to_jshtml())
        plt.close(f)

        if gif_filename is not None:
            import matplotlib.animation as animation
            # Show 30 minutes per second
            dt_seconds = np.nanmean(np.diff(self.t))
            fps = int(1800.0/dt_seconds)
            writer = animation.PillowWriter(fps=fps,metadata=dict(artist='CLAMP'),bitrate=1800)
            ani.save(gif_filename,writer=writer)
        
        return ani

def calculate_layer_average_properties(aerosol_data: aerosol, met_data: met_obj):
    """Calculate the layer-averaged ice water content (IWC), effective radius (Reff),
    and temperature for a given aerosol and meteorological state.

    Parameters:
    - aerosol_data: An instance of the aerosol class containing aerosol properties.
    - met_data: An instance of the met_obj class containing meteorological data.

    Returns:
    - iwc: Layer-averaged ice water content in g/m^3.
    - reff: Layer-averaged effective radius in micrometers.
    - cloud_temperature: Layer-averaged temperature in Kelvin.
    - layer_depth: Depth of the layer in meters.
    - layer_width: Width of the layer in meters (actually the hull area divided by the depth).
    """
    # Calculate IWC in g/m^3
    ice_mass = np.sum(aerosol_data.cluster_mass) * 1.0e3 # Convert from kg/m to g/m
    xsa = aerosol_data.contrail_xsa # m2
    # Cross-sectional area can be zero if there are <= 2 clusters remaining
    if xsa == 0:
        return 0.0, 1.0, 273.15, 0.0, 1.0
    
    iwc = ice_mass / xsa # g/m3

    # Calculate effective radius in micrometers. Want the area-weighted mean
    surface_area = aerosol_data.surface_area  # m^2 associated with each cluster
    reff = 1e6 * np.sum(aerosol_data.radius * surface_area) / np.sum(surface_area)
    cloud_temperature = np.mean(met_data.y_to_temperature(aerosol_data.y,include_gw_offset=True))
    layer_depth = np.max(aerosol_data.y) - np.min(aerosol_data.y)
    layer_width = xsa / layer_depth
    
    return iwc, reff, cloud_temperature, layer_depth, layer_width