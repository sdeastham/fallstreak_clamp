import importlib
import os

def data_directory():
    code_dir = importlib.resources.files('fallstreak')
    return os.path.join(os.path.dirname(os.path.dirname(code_dir)),'data')