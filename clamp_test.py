import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
import importlib
import copy

from clamp.simulator import simulator_obj, setup_case_layer

simulators = {}

# Setup based on Lewellen 2014 Part 2 (https://doi.org/10.1175/JAS-D-13-0317.1)
potential_lapse=2.5
default_opts = dict(p_flight=238.5,shear=4.0e-3,dx=100,dy=10,layer_depth=1000,rng_seed=None,
                    n_crystal_clusters=int(1e3),r_init=1.0e-9,
                    time_step=300.0, reference_temperature=205.0,
                    layer_rhi=1.1, subsat_rhi=0.4,
                    soot_ei=1e14, lapse_rate=-9.81+potential_lapse*0.665,
                    flight_velocity=237.0,fuel_rate=5.78*1.0e-3*237.0,
                    store_point_timeseries=False)

#potential_lapse = 0#2.5
#default_opts = dict(p_flight=238.5,shear=4.0e-3,dx=100,dy=10,layer_depth=1000,rng_seed=1001,
#                    n_crystal_clusters=int(1e3),r_init=1.0e-9,
#                    time_step=300.0, reference_temperature=205.0,
#                    layer_rhi=1.1, subsat_rhi=0.4,
#                    soot_ei=1e15, lapse_rate=-9.81+potential_lapse*0.665,
#                    flight_velocity=237.0,fuel_rate=5.78*1.0e-3*237.0,
#                    store_point_timeseries=True)

temperature_vec = [205,218,225,229]
rhi_vec = [110,130]
shear_vec = [2.0e-3,4.0e-3,8.0e-3]
depth_vec = [500,1000]
ei_vec = [12,13,14,15]

options = {'shear': shear_vec,
           'reference_temperature': temperature_vec,
           'layer_depth': depth_vec,
           'soot_ei': [np.power(10.0,float(x)) for x in ei_vec],
           'layer_rhi': [x/100.0 for x in rhi_vec]}

def run_cases(option_list=None,output_dir=None):
    if option_list is None:
        option_subset = options
    else:
        option_subset = {}
        for key in option_list:
            option_subset[key] = options[key]
    
    save_output = output_dir is not None
    
    n_cases = np.sum([len(x) for x in option_subset.values()])
    print(f'Running {n_cases:d} cases.')
    if save_output:
        print(f'Output will be saved to "{output_dir:s}".')
        if not os.path.isdir(output_dir):
            os.mkdir(output_dir)
    else:
        print('Output will not be saved.')
    
    mini_results = {}
    for option_name, values in option_subset.items():
        mini_results[option_name] = {}
        for option_val in values:
            clamp_opts = copy.deepcopy(default_opts)
            clamp_opts[option_name] = option_val
            rhi = clamp_opts['layer_rhi'] * 100.0
            temperature = clamp_opts['reference_temperature']
            depth = clamp_opts['layer_depth']
            shear = clamp_opts['shear']
            ei_power = np.log10(clamp_opts['soot_ei'])
            sim_name = f'S{rhi-100:.0f}T{temperature:.0f}D{depth:.0f}s{shear*1.0e3:.0f}E{ei_power:.0f}'
            
            if save_output:
                f_name = os.path.join(output_dir,f'{sim_name:s}.npz')
                if os.path.isfile(f_name):
                    print(sim_name + ' [skipping]')
                    continue

            print(sim_name)
            #simulators[sim_name] = clamp.setup_case(**clamp_opts)
            simulator = setup_case_layer(**clamp_opts)
            simulator.run_case(n_seconds=24*3600,dt_store=300)
            
            if save_output:
                simulator.history.save(f_name,save_2d=False)
            
            # Store basic output to return to the user
            mini_results[option_name][option_val] = {'t':    simulator.history.t,
                                                     'mass': simulator.history.mass,
                                                     'name': sim_name}
    return mini_results

# Reference should be generated with a seed of 810514
ref_results = {'runtime': 10.2524104,
               'integrated mass': 41.8760652,
               'integrated area': 8117.0599570,
               'lifetime': 18.8000000}

def run_metrics(history):
    units = {'runtime': 's',
             'integrated mass': 'kg-hours',
             'integrated area': 'm2-hours',
             'lifetime': 'hours'}
    stats = {}
    stats['runtime'] = np.nan
    n_t = len(history.t_vec) - 1
    dt = np.diff(history.t_vec)[:(n_t-1)] / 3600.0 # Convert to hours
    stats['integrated mass'] = np.nansum(dt * history.mass[1:n_t])
    stats['integrated area'] = np.nansum(dt * history.area[1:n_t])
    stats['lifetime'] = history.t[n_t] / 3600.0
    return stats, units

def run_reference_case(master_seed=None,n_tests=10):
    from time import time
    from tqdm import tqdm
    if master_seed is None:
        rng_seed = None
    else:
        rng_seed = np.random.default_rng(master_seed)
    average_stats = {}
    for key in ref_results.keys():
        average_stats[key] = np.zeros(n_tests)
    print(f'Running {n_tests:d} tests of current standard configuration. Seed: {master_seed}')
    with tqdm(total=n_tests) as pbar:
        for i_test in range(n_tests):
            clamp_opts = copy.deepcopy(default_opts)
            clamp_opts['rng_seed'] = rng_seed
            simulator = setup_case_layer(**clamp_opts)
            t0 = time()
            simulator.run_case(n_seconds=24*3600,dt_store=300,verbose=False)
            t1 = time()
            sim_stats, units = run_metrics(simulator.history)
            sim_stats['runtime'] = t1 - t0
            for key, val in sim_stats.items():
                average_stats[key][i_test] = val
            pbar.update(1)
    print(f'Run complete. Comparison to reference case:')
    for key, val_vec in average_stats.items():
        mean = np.mean(val_vec)
        diff = (mean/ref_results[key] - 1.0)
        std_dev_pcg = np.std(val_vec)/mean
        # Longer format
        if master_seed is not None:
            print(f'{key:20s}: {mean:15.7f} {units[key]:9s} [SD: {std_dev_pcg:8.2%}; {diff:8.2%} change from reference]')
        else:
            print(f'{key:20s}: {mean:8.1f} {units[key]:9s} [SD: {std_dev_pcg:8.2%}; {diff:8.2%} change from reference]')

if __name__ == '__main__':
    from sys import argv
    if len(argv) > 1:
        test_type = argv[1].lower()
    else:
        test_type = 'point'
    if test_type == 'sweep':
        output_dir = 'clamp_test_output'
        option_list = None
        run_cases(option_list,output_dir)
    elif test_type == 'point':
        # Set master_seed to 810514 if you want to generate the reference case
        run_reference_case(n_tests=10,master_seed=None)
