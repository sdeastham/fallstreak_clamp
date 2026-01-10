# fallstreak package
from . import clamp
from . import common
try: # Optional imports
    from . import advect2d
except ImportError:
    # Allow this to be silent for now
    #print("Warning: advect2d module could not be imported. Ensure petsc4py is installed for advanced 2D advection-diffusion capabilities.")
    pass
from .common.filepath import data_directory
import importlib
import os

def standard_config(config_name='fast_ref_config.yaml',
                    model='CLAMP',return_filename=False):
    """
    Returns a standard configuration for the specified model.
    
    Parameters:
    - model: The model type (default is 'CLAMP').
    - config_name: The name of the configuration file.
    
    Returns:
    - A dictionary containing the configuration settings.
    """
    if model.lower() == 'clamp':
        code_dir = importlib.resources.files('fallstreak')
        data_dir = os.path.join(os.path.dirname(os.path.dirname(code_dir)),'configs','clamp')
        config_file = os.path.join(data_dir,config_name if config_name.endswith('.yaml') else config_name + '.yaml')
        if not os.path.isfile(config_file):
            print('Requested configuration file does not exist.\nStandard configuration files are:')
            for file in os.listdir(data_dir):
                if file.endswith('.yaml'):
                    print(f" - {file}")
            raise ValueError(f"Configuration file {config_file} does not exist.")
        if return_filename:
            return config_file
        else:
            # Read the configuration file
            return clamp.simulator.simulator_obj.read_config(config_file,allow_incomplete=True)
    else:
        raise ValueError(f"Model '{model}' is not supported. Currently only 'CLAMP' is available.")