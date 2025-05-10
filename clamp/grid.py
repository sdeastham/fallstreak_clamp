import numpy as np

class grid_obj:
    def __init__(self,x_range,dx,y_range,dy):
        # x_mid, y_mid, etc
        self.update_x(x_range,dx)
        self.initialize_y(y_range,dy)
        self.update_2d()
        
    @property
    def name(self):
        return 'grid'
        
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

    def update_y(self,y_edge,y_mid=None,force_2d=False):
        self.dy = y_edge[1] - y_edge[0]
        self.y_edge = y_edge
        # For consistency we would like y_mid to be based
        # on p_mid, but that may not be possible
        if y_mid is None:
            y_mid = (y_edge[1:] + y_edge[:-1])/2.0
        self.y_mid = y_mid
        self.ny = self.y_mid.size
        self.dy_vec = np.diff(self.y_edge)
        if force_2d:
            self.update_2d()
        
    def update_2d(self):
        self.shape = [self.ny,self.nx]
        # Allow for non-uniform y spacing
        self.area = np.zeros(self.shape)
        for i_y in range(self.ny):
            self.area[i_y,:] = self.dx * self.dy_vec[i_y]
    
    def scale_x(self,scale_factor):
        # Horizontally scale the grid. This can represent e.g. segment stretch.
        self.dx *= scale_factor
        self.x_edge *= scale_factor
        self.dx_vec *= scale_factor
        self.x_mid *= scale_factor
        self.update_2d()
    
    @property
    def config(self):
        '''Returns configuration data necessary to rebuild the object.
        '''
        return {'dx': self.grid.dx,
                'dy': self.grid.dy,
                'x0': self.grid.x_edge[0],
                'y0': self.grid.y_edge[0],}
            
        