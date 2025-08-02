# fallstreak package
from . import clamp
from . import common
import importlib
import os

def standard_config(model='CLAMP',
                   config_name='fast_ref_config.yaml',):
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
        config_file = os.path.join(data_dir,config_name)
        if not os.path.isfile(config_file):
            print('Requested configuration file does not exist.\nStandard configuration files are:')
            for file in os.listdir(data_dir):
                if file.endswith('.yaml'):
                    print(f" - {file}")
            raise ValueError(f"Configuration file {config_file} does not exist.")
        return clamp.simulator.simulator_obj.read_config(config_file,allow_incomplete=True)