#/usr/bin/env python3

import numpy as np
import copy
import os

from clamp.contrail_properties import contrail_init
from clamp.simulator import setup_case, setup_case_arbitrary

import atmos_isa_mini as isa

from time import time
from tqdm import tqdm

from sys import argv
import shutil

# Code to evaluate performance and consistency when varying parameters

def run_test(n_tests,default_clamp_opts,rng_seeds,is_aero_option,option_name,option_value,option_short_name,pbar,n_hours,store_point_timeseries=True):
    mini_data = {}
    for i_test in range(n_tests):
        if pbar is None:
            print(f' -> Running test {i_test:d} for value {option_value}')
        clamp_opts = copy.deepcopy(default_clamp_opts)
        clamp_opts['rng_seed'] = rng_seeds[i_test]
        # Most options go to the simulator constructor
        if not is_aero_option:
            clamp_opts[option_name] = option_value
        simulator = setup_case(**clamp_opts,store_point_timeseries=store_point_timeseries)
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
            simulator.run_case(n_hours=n_hours,dt_store=max(300,clamp_opts['time_step']),verbose=False)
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

## Effect of model parameters (non-meteorological)

### Set up consistent conditions across all simulations

temperature = 215.0
rh_ice = 120.0
soot_ei = 1e15
flight_velocity = 237.0
fuel_kg_s = 5.78 * 1.0e-3 * flight_velocity # kg/s
activation_fraction = 1.0
EI_ice_eff = activation_fraction * soot_ei
brunt_vaisala = 0.0115
wingspan = 60.3

f_survival, contrail_height, contrail_width = contrail_init(temperature, rh_ice, EI_ice_eff, brunt_vaisala, wingspan, fuel_kg_s, flight_velocity)

n_clusters = int(1e3)
lapse_rate = -9.8 + (2.5*0.667)
shear_per_km = 4
layer_depth = 500.0
p_flight = 238.5

loss_factor = 1.0 - f_survival

dx = 100
dy = 10

layer_opts   = dict(p_flight=p_flight,shear=shear_per_km*1.0e-3,dx=dx,dy=dy,layer_depth=layer_depth,rng_seed=None,
                    diffusion_limited=True,use_predictor_corrector_for_growth=True,
                    n_crystal_clusters=n_clusters,r_init=1.0e-9,
                    time_step=300.0, reference_temperature=temperature,
                    layer_rhi=rh_ice, subsat_rhi=20.0,
                    soot_ei=soot_ei, lapse_rate=lapse_rate,
                    plume_depth=contrail_height, plume_width=contrail_width,
                    lognorm_standard_deviation=1.5,
                    flight_velocity=flight_velocity,
                    fuel_rate=fuel_kg_s,sinking_loss_factor=loss_factor)

## Set up the simulation length (important!)

n_hours_master = 24
#print('N HOURS FORCED TO 1')

### Set up the parameters to be varied and the RNG draws

# A dedicated RNG is set up to generate the seeds used
# in each test. This ensures that when options are varied
# the same seed is used. The seed was generated offline
# as:
# sequence_seed = np.random.SeedSequence().entropy
n_tests_master = 5
sequence_seed = 43254302908151842433819113585306302423

# The first value in each is the default, to be used
# when not testing that specific parameter. Most options
# are applied as inputs to the simulator constructor.
# If the option begins with AERO., then this is a field
# which needs to be set in the aerosol class and NOT a
# setup option for the simulator.
master_options = {'AERO.max_separation': [2000,1000,np.inf],
                  'AERO.fill_voids': [True, False],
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

# Set up the overarching random number generation
seed_sequence  = np.random.SeedSequence(sequence_seed)

## Run the actual simulations

n_tests = n_tests_master
options = copy.deepcopy(master_options)
n_hours = n_hours_master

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

default_clamp_opts = copy.deepcopy(layer_opts)
default_clamp_opts['aerosol_extra_opts'] = {'n_clusters_max': 1e6}

# Traverse the options to figure out how many runs are going to be needed
# Set up the options while you're at it, and also set the default options
n_tests_total = 0
aero_defaults = {}
for option_name, option_vec in options.items():
    # Set up the default value for each (always the first
    # option in the vector)
    if option_name.startswith('AERO.'):
        aero_defaults[option_name.split('.')[-1]] = option_vec[0]
    else:
        default_clamp_opts[option_name] = option_vec[0]

default_calculation_ready = False
default_data = None
output_dir = 'testing_output'
if not os.path.isdir(output_dir):
    os.mkdir(output_dir)

def copy_case(f_in,f_out,option_name,option_value,is_default=True):
    dataset = np.load(f_in,allow_pickle=True)
    mini_data = dataset['arr_0'].item()
    np.savez(f_out,mini_data,option_name=option_name,option_value=option_value,is_default=is_default)
    
def run_single_case(option_name,first_run_data=None):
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
            mini_data = run_test(n_tests,default_clamp_opts,rng_seeds,is_aero_option,option_name,option_value,option_short_name,None,n_hours)
            np.savez(f_out,mini_data,option_name=option_name,option_value=option_value,is_default=(i_opt == 0))
    return len(option_vec)

if __name__ == '__main__':
    from sys import argv
    option_list = list(options.keys())
    first_opt = option_list[0]
    default_val = options[first_opt][0]
    first_run_data = os.path.join(output_dir,f'O{first_opt}_V{default_val}.npz')
    print(first_run_data,os.path.isfile(first_run_data))
    if not os.path.isfile(first_run_data):
        first_run_data = None
    for option_str in argv[1:]:
        # Zero-based indexing!
        option_num = int(option_str) - 1
        if option_num >= len(option_list):
            print(f'Exceeded max option count ({len(option_list)})')
            continue
        option_name = option_list[option_num]
        print(f'Simulating {option_name}...')
        t0 = time()
        n_cases = run_single_case(option_name,first_run_data=first_run_data)
        t1 = time()
        print(f' --> Completed {n_cases:d} in {t1-t0:.1f} seconds')
