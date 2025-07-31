#import cProfile
import numpy as np
import matplotlib.pyplot as plt
#from datetime import datetime, timedelta
#import importlib
import clamp.simulator
import copy
#import atm_physics
from tqdm import tqdm
#import pstats
import pickle
import os

# Wrap these into a function so that we can do it reliably  
def mutate_config(config,rhi=1.1,gw=0.05,shear=6e-3,seed=None,temperature=None,updraft=None,depth=None):
    config['simulator']['rng_seed'] = seed #813915
    #config['flight']['soot_ei'] = 2e14
    #config['simulator']['gridded_vars'] = ['iwc','r','rhi']
    config['simulator']['gridded_vars'] = []
    config['simulator']['store_point_timeseries'] = False
    config['simulator']['force_garbage_collection'] = True
    config['met']['arguments']['shear'] = shear
    config['met']['arguments']['layer_rhi'] = rhi
    config['met']['arguments']['gw_mean_fluctuation'] = gw # 0.15 default
    if depth is not None:
        config['met']['layer_depth'] = depth
    if temperature is not None:
        config['met']['reference_temperature'] = temperature
    if updraft is not None:
        config['met']['updraft_cm_s'] = updraft

ref_config = clamp.simulator.simulator_obj.read_config(['configs/reference_config.yaml','configs/karcher_2025_contrail.yaml'],allow_incomplete=False)
fast_config = clamp.simulator.simulator_obj.read_config(['configs/fast_ref_config.yaml','configs/karcher_2025_contrail.yaml'],allow_incomplete=False)

config_data = {'Reference': ref_config,
               'Fast': fast_config}

if __name__ == "__main__":
    rng = np.random.default_rng(813910)  # Use the same seed for reproducibility
    save_dir = "test_results"
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)
    timings_file = os.path.join(save_dir,"timings_and_area.pkl")
    restart = False  # Set to True to continue from a previous run
    n_tests = 100
    n_hours = 24
    seed = rng.integers(0, 1000000, n_tests, dtype=np.int64)
    n_vars = 6
    n_tests_max = 1000  # Maximum number of tests to run
    n_vars_max = 10  # Maximum number of variables to test
    rng_draws = rng.uniform(0, 1, (n_tests_max, n_vars_max))
    # Generate random values for the parameters
    # shear, gw_mean_fluctuation, rhi
    # Use a fixed range for the parameters  
    def pull_vars(rng_draws, var_range):
        return rng_draws * (var_range[1] - var_range[0]) + var_range[0]
    shear = pull_vars(rng_draws[:n_tests, 0], (-6e-3, 6e-3))  # Shear in m/s
    rhi = pull_vars(rng_draws[:n_tests, 1], (1.05, 1.2))  # Relative humidity index
    gw = pull_vars(rng_draws[:n_tests, 2], (0.0, 0.15))  # Mean fluctuation of gravity wave in m/s
    updraft = pull_vars(rng_draws[:n_tests, 3], (-1, 1))  # Updraft speed in cm/s
    depth = pull_vars(rng_draws[:n_tests, 4], (500, 1000))  # Layer depth in m
    temperature = pull_vars(rng_draws[:n_tests, 5], (215, 225))  # Local temperature in K
    timings = {}
    integrated_area = {}
    lifetimes = {}
    # Initialize the timings and integrated area dictionaries
    for config_name in config_data.keys():
        timings[config_name] = np.zeros(n_tests)
        integrated_area[config_name] = np.zeros(n_tests)
        lifetimes[config_name] = np.zeros(n_tests)

    if os.path.isfile(timings_file) and restart:
        with open(timings_file, "rb") as f:
            data = pickle.load(f)
            first_test = len(data['timings']['Reference'])
            for config in data['timings'].keys():
                timings[config][:first_test] = data['timings'][config]
                integrated_area[config][:first_test] = data['integrated_area'][config]
                if 'lifetimes' in data:
                    lifetimes[config][:first_test] = data['lifetimes'][config]
        if first_test >= n_tests:
            print(f"All {n_tests} tests have already been run.")
        else:
            print(f"Continuing from test {first_test+1} of {n_tests}")
    else:
        first_test = 0
        print(f"Starting from test {first_test+1} of {n_tests}")
    
    for i_test in tqdm(range(first_test,n_tests), desc="Running tests"):
        # Create a copy of the base config with modified parameters
        for config_name, current_config in config_data.items():
            config = copy.deepcopy(current_config)
            mutate_config(config,rhi=rhi[i_test],gw=gw[i_test],shear=shear[i_test],seed=seed[i_test],updraft=updraft[i_test],temperature=temperature[i_test],depth=depth[i_test])
            sim = clamp.simulator.simulator_obj.init_from_config(config)
            sim.run_fixed(n_seconds=3600.0*n_hours,verbose=False)
            timings[config_name][i_test] = sim.runtime
            integrated_area[config_name][i_test] = sim.history.integrated_surface_area
            lifetimes[config_name][i_test] = np.nanmax(sim.history.t)
            sim.history.save(os.path.join(save_dir,f"test_{i_test}_{config_name}"),save_2d=False)
        with open(timings_file, "wb") as f:
            pickle.dump({"timings": timings, "integrated_area": integrated_area, "lifetimes": lifetimes}, f)
        
    # Load the timings and integrated area data
    with open(timings_file, "rb") as f:
        data = pickle.load(f)
        timings = data['timings']
        integrated_area = data['integrated_area']
        if 'lifetimes' in data:
            lifetimes = data['lifetimes']
        else:
            print('No lifetimes data found, initializing to zeros.')
            lifetimes = {key: np.zeros(n_tests) for key in timings.keys()}
    _, ax_arr = plt.subplots(3, 1, figsize=(10, 15))

    for config in config_data.keys():
        config_name = config
        if config_name == 'Reference':
            continue
        for ax, var in zip(ax_arr, [timings, integrated_area, lifetimes]):
            ax.scatter(var['Reference'], var[config], label=config_name, marker='o')
            xlim = list(ax.get_xlim())
            ylim = list(ax.get_ylim())
            xlim[0] = 0
            ylim[0] = 0
            ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], 'k--', label='y=x')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_xlabel('Reference configuration')
            ax.set_ylabel(f'Alternative configuration')   

    ax_arr[0].legend()
    ax = ax_arr[0]
    ax.set_title('Timing Comparison')
    ax = ax_arr[1]
    ax.set_title('Integrated Surface Area Comparison')
    ax = ax_arr[2]
    ax.set_title('Lifetime Comparison')

    _, ax_arr = plt.subplots(n_vars,2,figsize=(15,n_vars*5))
    i_ax = 0
    for var, data in zip(['rhi', 'gw_mean_fluctuation', 'shear', 'temperature', 'updraft', 'depth'], [rhi, gw, shear, temperature, updraft, depth]):
        ax = ax_arr[i_ax,0]
        for config in config_data.keys():
            ax.scatter(data, timings[config], label=config, marker='o')
        ax.set_xlabel(var)
        ax.set_ylabel('Runtime (s)')
        #ax.set_title(f'Timing vs {var}')
        
        ax = ax_arr[i_ax,1]
        for config in config_data.keys():
            ax.scatter(data, integrated_area[config], label=config, marker='o')
        ax.set_xlabel(var)
        ax.set_ylabel('Integrated Surface Area')
        #ax.set_title(f'Integrated Surface Area vs {var}')

        i_ax += 1
    ax_arr[0,0].legend()
    plt.show()
