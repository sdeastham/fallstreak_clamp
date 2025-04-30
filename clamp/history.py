import numpy as np
import os
import atm_physics
from phys_constants import R_universal, g0, molar_mass_air, molar_mass_water, avogadro
from clamp.aerosol import aerosol
from clamp.met import met_obj
from clamp.grid import grid_obj

class history_data_obj:
    # Object to store data
    def __init__(self,n_clusters_max = None, gridded_vars = ['iwc','rhi','ndens','r'], store_point_timeseries: bool = False, n_t: int=1000):
        # Store the dimensions of arrays which might be extended over time
        self.i_store = 0
        self.n_max = n_t
        n_pts = n_clusters_max
        
        # Registries of variables with different dimensionalities
        self.vars_1d = [] # 1D vectors which change size over time
        self.vars_2d = [] # 2D arrays which change size over time
        self.vars_0d = [] # Scalar - e.g. time
        self.vars_p = [] # Variables with a size of N (points)
        
        self.vars_0d += ['t','n_total','mass','area','segment_length']
        self.vars_1d += ['x_edge','y_edge']
        #self.vars_2d_variable += ['rhi_grid']
        self.vars_2d += [f'{x}_grid' for x in gridded_vars]
        self.store_point_timeseries = store_point_timeseries
        if self.store_point_timeseries:
            self.vars_p += ['x','y','radius','rhi']
            #self.vars_0d += ['crystals_per_cluster']
            self.vars_p += ['crystals_per_cluster']
        
        for var in self.vars_0d:
            setattr(self,var,np.zeros(n_t) + np.nan)
        for var in self.vars_1d + self.vars_2d:
            setattr(self,var,[])
        for var in self.vars_p:
            setattr(self,var,np.zeros((n_t,n_pts)) + np.nan)
            
        self.store_iwc = 'iwc_grid' in self.vars_2d
        self.store_rhi = 'rhi_grid' in self.vars_2d
        self.store_ndens = 'ndens_grid' in self.vars_2d
        self.store_radius = 'r_grid' in self.vars_2d
        self.store_area = 'area_grid' in self.vars_2d
    
    def save(self,f):
        # Serialize the object with just enough data to recover it
        save_dict = dict()
        for label, vec in zip(['0D','P'],[self.vars_0d,self.vars_p]):
            for var in vec:
                save_dict[var + '__' + label] = getattr(self,var)
        n_valid = np.sum(np.logical_not(np.isnan(self.t)))
        # Ragged data needs to be specially handled. Save each sample
        # as a separate variable
        for label, vec in zip(['1D','2D'],[self.vars_1d,self.vars_2d]):
            for var in vec:
                var_label = var + '__' + label + 'T'
                all_data = getattr(self,var)
                for i_sample in range(n_valid):
                    save_dict[f'{var:s}__{label:s}T{i_sample:08d}'] = all_data[i_sample]
                
        np.savez(f,allow_pickle=False,**save_dict)
    
    @classmethod
    def load(cls, f):
        # Recover a full history object from stored data
        data_full = np.load(f,allow_pickle=False)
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
        return loaded_history

    @property
    def store_2d(self):
        return len(self.vars_2d) > 0
    
    # Define a special property which only returns
    # time (t) up to the latest stored value
    @property
    def t_vec(self):
        return self.t[:self.i_store]
    
    def store(self,t: float,aerosol_pop: aerosol,met: met_obj, segment_length=1000.0):
        # Store all relevant data
        i = self.i_store
        if i >= self.n_max:
            #print('EXTENDING HISTORY')
            for var in self.vars_0d + self.vars_p:
                self.extend(var,i*2)
            self.n_max = i*2
        
        # 0D variables
        self.t[i] = t
        self.mass[i] = np.sum(aerosol_pop.cluster_mass) # kg ice/m
        self.n_total[i] = np.sum(aerosol_pop.crystals_per_cluster) # #/m
        self.area[i] = aerosol_pop.surface_area_total # m2
        self.segment_length[i] = segment_length

        grid = met.grid
        # Variable-size 1D variables
        if self.store_2d:
            self.x_edge.append(grid.x_edge.copy())
            self.y_edge.append(grid.y_edge.copy())
        
            # Variable-size 2D variables
            if self.store_iwc:
                self.iwc_grid.append(aerosol_pop.map_to_iwc(grid))
            if self.store_rhi:
                self.rhi_grid.append(met.relative_humidity_ice.copy())
            if self.store_ndens:
                self.ndens_grid.append(aerosol_pop.map_to_number_density(grid))
            if self.store_radius:
                self.r_grid.append(aerosol_pop.map_to_radius_grid(grid))
            if self.store_area:
                self.area_grid.append(aerosol_pop.map_to_area_grid(grid))
            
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
        try:
            self.crystals_per_cluster[i,aerosol_pop.cluster_ids] = aerosol_pop.crystals_per_cluster
        except e:
            # Provide some additional information for a common use case
            if np.max(aerosol_pop.cluster_ids) > self.crystals_per_cluster.shape[-1]:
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
    
    def animate_radius(self,*args,**kwargs):
        return self.animate_gridded('radius',*args,**kwargs)
    
    def animate_area(self,*args,**kwargs):
        return self.animate_gridded('area',*args,**kwargs)
    
    def animate_gridded(self,quantity='IWC',clim=None,cmap=None,xlim=None,ylim=None,log_color=False,regrid=False,ax=None):
        import matplotlib.pyplot as plt
        import matplotlib.animation
        if quantity.lower() == 'iwc':
            clim_min = 0
            data = self.iwc_grid
            mult = 1.0e6 # kg/m3 -> mg/m3 (1.0e-3 for g/cm3)
            label = 'IWC, g/cm$^3$'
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
        if cmap is not None:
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

        n_frames = int(np.sum(np.logical_not(np.isnan(self.t))))
        ani = matplotlib.animation.FuncAnimation(f,generate_contours,frames=n_frames)
        
        plt.close(f)
        if n_failures > 0:
            print(f'{n_failures} of {len(data)} frames could not be plotted')
        # Write the following two lines to then actually show the animation
        # from IPython.display import HTML
        # HTML(ani.to_jshtml())
        
        return ani
