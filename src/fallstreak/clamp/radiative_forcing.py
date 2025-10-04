import numpy as np
import xarray as xr # For reading netCDF files
import os

class rf_lookup_obj:
    def __init__(self,rf_file_dir=None,shapes=None):
        if rf_file_dir is None:
            from fallstreak import data_directory
            rf_file_dir = data_directory()
        if shapes is None:
            shapes = ['droxtals','plates','aggregates']

        # Load the lookup tables
        self.lut_data = {}
        for shape in shapes:
            self.lut_data[shape] = xr.open_dataset(os.path.join(rf_file_dir,f'yang2013_{shape}.nc'))