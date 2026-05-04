import numpy as np
import xarray as xr # For reading netCDF files
import os
from datetime import datetime, timedelta
from .met_arbitrary import met_obj
from .aerosol import aerosol
from .history import calculate_layer_average_properties
from scipy.interpolate import RegularGridInterpolator

class rf_lookup_obj:
    def __init__(self,rf_file_dir=None,shapes=None):
        if rf_file_dir is None:
            from fallstreak import data_directory
            rf_file_dir = data_directory()
        if shapes is None:
            shapes = ['droxtals','plates','aggregates']

        # Load the lookup tables
        self.lut_data = {}
        self.lut_sw_interpolants = {}
        self.lut_lw_interpolants = {}
        for shape in shapes:
            # NB: With certain versions of NetCDF-C, if there are spaces in the file path then
            # a slew of getfattr errors are thrown. This has no effect on the file opening but
            # is very annoying (see https://github.com/Unidata/netCDF-C/issues/3195). As of
            # 2026-05-04, updating to the most recent version of netCDF4 seems to resolve the
            # issue.
            self.lut_data[shape] = xr.open_dataset(os.path.join(rf_file_dir,f'yang2013_{shape}.nc'))
            padded_shape = list(self.lut_data[shape].RE_sol.shape)
            padded_shape[0] += 1  # Pad the solar zenith angle dimension to avoid extrapolation issues
            padded_SW = np.zeros(padded_shape)
            padded_SW[:-1,:,:,:,:,:,:] = self.lut_data[shape].RE_sol.values
            padded_SW[-1,:,:,:,:,:,:] = 0.0  # At SZA=90, no shortwave radiation (ignoring refraction)
            padded_sza = np.zeros(padded_shape[0])
            padded_sza[:-1] = self.lut_data[shape].solar_zenith_angle.values
            padded_sza[-1] = 90.0
            self.lut_sw_interpolants[shape] = RegularGridInterpolator(
                (padded_sza,
                 self.lut_data[shape].ice_cloud_temp.values,
                 self.lut_data[shape].surface_albedo.values,
                 self.lut_data[shape].ice_water_content.values,
                 self.lut_data[shape].surface_temperature.values,
                 self.lut_data[shape].crystal_effective_radius.values,
                 self.lut_data[shape].optical_thickness_liquid_water_cloud.values),
                 padded_SW,
                 bounds_error=False, fill_value=None)
            self.lut_lw_interpolants[shape] = RegularGridInterpolator(
                (self.lut_data[shape].solar_zenith_angle.values,    
                 self.lut_data[shape].ice_cloud_temp.values,
                 self.lut_data[shape].surface_albedo.values,
                 self.lut_data[shape].ice_water_content.values,
                 self.lut_data[shape].surface_temperature.values,
                 self.lut_data[shape].crystal_effective_radius.values,
                 self.lut_data[shape].optical_thickness_liquid_water_cloud.values),
                 self.lut_data[shape].RE_tir.values,
                 bounds_error=False, fill_value=None)


    def calculate_rf(self,iwc,reff,cloud_temperature,sfc_temperature,albedo,layer_depth,lwc_od=0.0,shape='droxtals',sza=60.0,use_nn=False):
        """
        Calculate the radiative forcing for a given set of atmospheric and cloud properties.
        
        Parameters:
        - iwc: Ice water content in g/m^3
        - reff: Effective radius in micrometers
        - shape: Shape of the ice crystals ('droxtals', 'plates', 'aggregates')
        - sza: Solar zenith angle in degrees (default is 60.0)
        - cloud_temperature: Cloud temperature in Kelvin
        - sfc_temperature: Surface temperature in Kelvin
        - albedo: Surface albedo, between 0 and 1
        - layer_depth: Depth of the cloud layer in meters
        - lwc_od: Below-contrail liquid water cloud optical thickness at 550 nm (default is 0.0)
        - use_nn: Whether to use nearest-neighbor interpolation (default is False, which uses linear interpolation)
        
        Returns:
        - rf_sw: Shortwave radiative forcing in W/m^2
        - rf_lw: Longwave radiative forcing in W/m^2
        - rf_net: Net radiative forcing in W/m^2
        """

        if shape not in self.lut_data:
            raise ValueError(f"Shape '{shape}' not found in lookup tables. Available shapes: {list(self.lut_data.keys())}")

        # See Wolf et al (2023) Figure 14. They found that it was sufficient to interpolate against ice water path (IWP).
        iwp_clamp = iwc * layer_depth
        lut_depth = 1000.0 # LUT data was generated for a layer depth of 1 km
        
        if use_nn:
            # Find nearest indices for all dimensions
            lut = self.lut_data[shape]

            sza_idx = np.abs(lut.solar_zenith_angle.values - np.abs(sza)).argmin()
            iwc_idx = np.abs((lut.ice_water_content.values * lut_depth) - iwp_clamp).argmin()
            reff_idx = np.abs(lut.crystal_effective_radius.values - reff).argmin()
            cloud_temperature_idx = np.abs(lut.ice_cloud_temp.values - cloud_temperature).argmin()
            albedo_idx = np.abs(lut.surface_albedo.values - albedo).argmin()
            sfc_temperature_idx = np.abs(lut.surface_temperature.values - sfc_temperature).argmin()
            lwc_idx = np.abs(lut.optical_thickness_liquid_water_cloud.values - lwc_od).argmin()

            # Extract the radiative effect of the cloud. Positive means warming, negative means cooling.
            rf_sw = lut.RE_sol[sza_idx, cloud_temperature_idx, albedo_idx, iwc_idx, sfc_temperature_idx, reff_idx, lwc_idx].values.item() if sza < 90 else 0.0
            rf_lw = lut.RE_tir[sza_idx, cloud_temperature_idx, albedo_idx, iwc_idx, sfc_temperature_idx, reff_idx, lwc_idx].values.item()
        else:
            # Prepare the input for interpolation
            # Dividing the CLAMP IWP by 1000 m to convert to an equivalent IWC for the 1 km LUT
            point = np.array([[np.clip(np.abs(sza), 0, 90), cloud_temperature, albedo, iwp_clamp/lut_depth, sfc_temperature, reff, lwc_od]])
            rf_sw = self.lut_sw_interpolants[shape](point).item() if sza < 90 else 0.0
            rf_lw = self.lut_lw_interpolants[shape](point).item()
        rf_net = rf_sw + rf_lw
        
        return rf_sw, rf_lw, rf_net
    
    def rf_from_state(self, aerosol_data: aerosol, met_data: met_obj, start_time: datetime, seconds_since_start: float,
                      sfc_temperature=285.0, sfc_albedo=0.3, lwc_od=0.0, latitude=30.0,longitude=0.0):
        """
        Calculate the radiative forcing for a given aerosol and meteorological state.
        
        Parameters:
        - aerosol: An aerosol object with attributes 'mass' (g/m^3) and 'area' (m^2/m^3)
        - met: A meteorological object with attributes 'temperature' (K), 'surface_temperature' (K), and 'surface_albedo' (0-1)
        - shape: Shape of the ice crystals ('droxtals', 'plates', 'aggregates')
        - start_time: Simulation start time (datetime object)
        - current_time: Current simulation time (datetime object)
        - lwc_od: Below-contrail liquid water cloud optical thickness at 550 nm (default is 0.0)
        
        Returns:
        - rf_sw: Shortwave radiative forcing in W/m^2
        - rf_lw: Longwave radiative forcing in W/m^2
        - rf_net: Net radiative forcing in W/m^2
        """
        # Calculate solar zenith angle
        import pytz
        time = start_time + timedelta(seconds=seconds_since_start)
        sza = rf_lookup_obj.calculate_solar_zenith_angle(time.replace(tzinfo=pytz.UTC), latitude, longitude)
        # Calculate IWC and Reff
        iwc, reff, cloud_temperature, layer_depth, layer_width = calculate_layer_average_properties(aerosol_data,met_data)
        shape = aerosol_data.crystal_shape if hasattr(aerosol_data,'crystal_shape') else 'aggregates'
        rf_sw, rf_lw, rf_net = self.calculate_rf(iwc,reff,cloud_temperature,sfc_temperature,sfc_albedo,layer_depth,lwc_od, shape, sza)

        return (iwc, reff, sza, cloud_temperature, layer_width, layer_depth, shape, rf_sw, rf_lw, rf_net)

    @staticmethod
    def calculate_solar_zenith_angle(time: datetime, latitude: float, longitude: float):
        """
        Calculate the solar zenith angle for a given time and location.
        
        Parameters:
        - time: A datetime object representing the time of interest.
        - latitude: Latitude in degrees.
        - longitude: Longitude in degrees.
        
        Returns:
        - Solar zenith angle in degrees.
        """
        from pysolar.solar import get_altitude
        altitude = get_altitude(latitude, longitude, time)
        sza = 90.0 - altitude
        return max(0.0, min(180.0, sza))  # Clamp between 0 and 180 degrees