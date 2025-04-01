#/usr/bin/env python3

import numpy as np
import copy
import os

from clamp.simulator import setup_case_layer

import atmos_isa_mini as isa

from time import time
from tqdm import tqdm

from sys import argv
import shutil

# Code to evaluate performance and consistency when varying parameters
def generate_rng_seeds(n_tests=5,sequence_seed=None):
    # A dedicated RNG is set up to generate the seeds used in
    # each test. This ensures that when options are varied the
    # same seed is used. The seed was generated offline as:
    #   sequence_seed = np.random.SeedSequence().entropy
    if sequence_seed is None:
        sequence_seed = 43254302908151842433819113585306302423

    # Set up the overarching random number generation
    seed_sequence  = np.random.SeedSequence(sequence_seed)
    
    # Generate the seeds to be used. We are seeking
    # to find out if results are robustly different
    # between simulations using M different option
    # values (e.g. we might look at a time step 
    # length of 60 seconds versus 300 seconds). For
    # each value (i.e. time step length) we run N 
    # tests; each of those N tests will use a different
    # RNG seed so that we can average out the effect of
    # randomness in the simulation. However, test i will
    # use the SAME seed (seed i) for each of the
    # different time step lengths. For example, the first
    # test with a step length of 60 s will use the same
    # seed as the first test with a step length of 300 s
    # and so on. This allows us to compare fairly between
    # parallel tests if we so wish.
    rng_seeds = seed_sequence.spawn(n_tests)
    return rng_seeds

def run_test(n_tests,default_clamp_opts,aero_defaults,rng_seeds,
             option_name,option_value,option_short_name,pbar,
             n_hours,store_point_timeseries=True):
    mini_data = {}
    is_aero_option = option_name.startswith('AERO.')
    for i_test in range(n_tests):
        if pbar is None:
            print(f' -> Running test {i_test:d} for value {option_value}')
        clamp_opts = copy.deepcopy(default_clamp_opts)
        clamp_opts['rng_seed'] = rng_seeds[i_test]
        # Most options go to the simulator constructor
        if not is_aero_option:
            clamp_opts[option_name] = option_value
        simulator = setup_case_layer(**clamp_opts,store_point_timeseries=store_point_timeseries)
        # Some options have to be delayed as they need the aerosol module
        # These should eventually only be options that the user isn't really
        # intended to mess with
        # First set up the defaults...
        for aero_option_name, aero_option_default in aero_defaults.items():
            setattr(simulator.aerosol,aero_option_name,aero_option_default)
        # ...then overwrite with this specific value if needed
        if is_aero_option:
            setattr(simulator.aerosol,option_short_name,option_value)
        
        # Run (and time!) the simulation
        try:
            t_start = time()
            simulator.run_case(n_seconds=3600*n_hours,dt_store=max(300,clamp_opts['time_step']),verbose=False)
            t_stop = time()
        except:
            msg = f'Simulation failed: {option_name} = {option_value}, test {i_test:d}'
            if pbar is not None:
                pbar.write(msg)
                pbar.update(1)
            else:
                print(msg)
            continue

        # Store a subset of data for future analysis
        h = simulator.history
        mini_data[i_test] = {'t': h.t.copy(), 'mass': h.mass.copy(),
                             'n_crystals': h.n_total.copy(),
                             'runtime': t_stop-t_start,
                             'rng_seed': clamp_opts['rng_seed']}
        if store_point_timeseries:
            mini_data[i_test]['n_clusters'] = np.sum(np.logical_not(np.isnan(h.radius)),axis=-1)
        del h
        del simulator
        if pbar is not None:
            pbar.update(1)
    return mini_data

def copy_case(f_in,f_out,option_name,option_value,is_default=True):
    dataset = np.load(f_in,allow_pickle=True)
    mini_data = dataset['arr_0'].item()
    np.savez(f_out,mini_data,option_name=option_name,option_value=option_value,is_default=is_default)
    
def run_single_case(options,option_name,default_clamp_opts,aero_defaults,rng_seeds,n_hours,output_dir,n_tests,first_run_data=None):
    is_aero_option = option_name.startswith('AERO.')
    option_short_name = option_name.replace('AERO.','')
    option_vec = options[option_name]
    for i_opt, option_value in enumerate(option_vec):
        f_out = os.path.join(output_dir,f'O{option_name}_V{option_value}.npz')
        if (first_run_data is not None) and (i_opt == 0):
            # First test is always identical
            if not (first_run_data == f_out):
                copy_case(first_run_data,f_out,option_name,option_value,is_default=True)
        else:
            mini_data = run_test(n_tests,default_clamp_opts,aero_defaults,rng_seeds,option_name,option_value,option_short_name,None,n_hours)
            np.savez(f_out,mini_data,option_name=option_name,option_value=option_value,is_default=(i_opt == 0))
    return len(option_vec)
   
def run_option_set(set_name,requested_options=None,n_tests=5,output_root=None):
    # Set name should be "convergence" or another option (see below)
    # Requested options should be a list of integers, or None
    
    # The first value in each is the default, to be used
    # when not testing that specific parameter. Most options
    # are applied as inputs to the simulator constructor.
    # If the option begins with AERO., then this is a field
    # which needs to be set in the aerosol class and NOT a
    # setup option for the simulator.
    if set_name == 'convergence':
        master_options = {'AERO.max_separation': [2000,1000,np.inf],
                          'AERO.fill_voids': [False, True],
                          'nx_max': [300,200,100,400,800],
                          'time_step': [300,150,60],
                          'AERO.yx_scaling': [5,4,3,2,1],
                          'AERO.ode_solver': ['RK23','RK45'],
                          'AERO.ode_atol': [1.0e-6,1.0e-9,1.0e-3],
                          'AERO.ode_rtol': [1.0e-3,1.0e-6,1.0e-1],
                          'n_crystal_clusters': [int(x) for x in [1.0e3,500,100,2.0e3,1.0e4]],
                          'dx': [100,200,500],
                          'dy': [25,10,20,50,100],
                         }
        output_dir = 'testing_convergence'
    elif set_name == 'meteorology':
        master_options = {'reference_temperature': [215.0,209.0,212.0,217.0,222.0],
                          'layer_rhi': [1.20,1.05,1.10,1.30],
                          'shear': [x*1.0e-3 for x in [4.0,0.0,2.0,6.0]],
                          'soot_ei': [1e15,1e12,1e13,1e14],
                          'lapse_rate': [-9.8,-0.001,-9.8+(2.5*0.667)],
                          'layer_depth': [1000.0,500.0],
                          'brunt_vaisala': [0.0115,0.01,0.005,0.02],
                          'updraft_cm_s': [0.0,1.0,-1.0],
                         }
        output_dir = 'testing_met'
    else:
        raise ValueError(f'Testing set "{set_name}" not recognised')
    
    if requested_options is None:
        requested_options = range(len(master_options))
    
    output_dir = os.path.join(output_root,output_dir)

    # First, generate a default set of layer options based on U&G2010
    # https://acp.copernicus.org/articles/10/2017/2010/
    
    # Meteorology settings
    rh_ice = 1.1
    shear_per_km = -2.0
    layer_depth = 1000.0
    temperature = 217.0
    lapse_rate = -9.8 + (0.667*2.5)
    updraft_cm_s = 0.0
    brunt_vaisala = 0.0115

    # Flight settings
    flight_velocity=237.0
    fuel_kg_s=5.78 * 1.0e-3 * flight_velocity
    p_flight=238.5
    wingspan=60.3
    soot_ei = 1e15

    # Simulation settings
    time_step = 300.0
    n_crystal_clusters = int(1.0e3)
    n_hours = 24
    dy = 20
    dx = 100

    default_clamp_opts = dict(p_flight=p_flight,shear=shear_per_km*1.0e-3,dx=dx,dy=dy,
                              layer_depth=layer_depth,rng_seed=None,
                              n_crystal_clusters=n_crystal_clusters,r_init=1.0e-9,
                              time_step=time_step, reference_temperature=temperature,
                              layer_rhi=rh_ice, subsat_rhi=0.5,
                              soot_ei=soot_ei, lapse_rate=lapse_rate,
                              lognorm_standard_deviation=1.5,
                              flight_velocity=flight_velocity,
                              wing_span=wingspan,brunt_vaisala=brunt_vaisala,
                              fuel_rate=fuel_kg_s,updraft_cm_s=updraft_cm_s,
                              gridded_vars=[],aerosol_extra_opts={'n_clusters_max': 1e6})
    
    rng_seeds = generate_rng_seeds(n_tests=n_tests)
    options = master_options
    
    # Traverse the options to figure out how many runs are going to be needed
    # Set up the options while you're at it, and also set the default options
    aero_defaults = {}
    for option_name, option_vec in options.items():
        # Set up the default value for each (always the first
        # option in the vector)
        if option_name.startswith('AERO.'):
            aero_defaults[option_name.split('.')[-1]] = option_vec[0]
        else:
            default_clamp_opts[option_name] = option_vec[0]
    
    # Set up the simulation length (important!)
    n_hours = 24
    
    option_list = list(options.keys())
    first_opt = option_list[0]
    default_val = options[first_opt][0]
    first_run_data = os.path.join(output_dir,f'O{first_opt}_V{default_val}.npz')
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)
    
    for option_num in requested_options:
        if option_num >= len(option_list):
            print(f'Exceeded max option count ({len(option_list)})')
            continue
        option_name = option_list[option_num]
        print(f'Simulating {option_name}...')
        t0 = time()
        n_cases = run_single_case(options,option_name,default_clamp_opts,aero_defaults,rng_seeds,n_hours,output_dir,n_tests=n_tests,
                                  first_run_data=first_run_data if os.path.isfile(first_run_data) else None)
        t1 = time()
        print(f' --> Completed {n_cases:d} in {t1-t0:.1f} seconds')

if __name__ == '__main__':
    from sys import argv
    # Arguments should be:
    # --> Directory to output to
    # --> convergence OR meteorology
    # --> List of options (if provided)
    option_list = None if len(argv) < 4 else [int(x)-1 for x in argv[3:]]
    run_option_set(argv[2],option_list,output_root=argv[1])
