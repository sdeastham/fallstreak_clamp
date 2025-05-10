from clamp import simulator
import numpy as np
from tqdm import tqdm
import copy
import os
import pickle
import gc
from time import time

f_stored = 'stored_reference.npz'
f_compare = 'stored_standard.npz'
f_output = 'stored_test_{:06d}.npz'

# Test run reduces simulation time to one hour
# and prints the options being tested each time
test_run = False
# By default force garbage collection
force_garbage_collection = True
# Leave as False and 0 unless testing a very specific configuration
verbose = False
start_config=0

master_seed = 105161
potential_lapse=2.5
default_opts = dict(p_flight=238.5,shear=4.0e-3,dx=100,dy=10,layer_depth=1000,rng_seed=master_seed,
                    n_crystal_clusters=int(1e3),r_init=1.0e-9,
                    time_step=300.0, reference_temperature=205.0,
                    layer_rhi=1.1, subsat_rhi=0.4,
                    soot_ei=1e15, lapse_rate=-9.81+potential_lapse*0.665,
                    flight_velocity=237.0,fuel_rate=5.78*1.0e-3*237.0,
                    store_point_timeseries=False,gridded_vars=[])

# For each parameter, define:
# * Reference value
# * Minimum value
# * Maximum value
# * Quantity to round to
# * Datatype
# option_params: options set as inputs to setup_case_layer
option_optim_params = {'dx': [20,20,1000,1,int],
                       'dy': [5,5,50,1,int],
                       'time_step': [60,60,600,60,int],
                       'n_crystal_clusters': [2e3,1e2,2e3,1,int],
                       'nx_max': [1000,100,1000,10,int]}

# Defaults for atol and rtol from scipy documentation (accessed 2025-05-03)
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html
aerosol_optim_params = {'ode_solver': ['RK45',['RK23','RK45']],
                        'ode_atol': [1.0e-6,0,1.0e-3,None,float],
                        'ode_rtol': [1.0e-3,1.0e-6,1.0e-3,None,float]}

# These are simulation parameters which should be varied to verify that performance is consistent
option_sim_params = {'layer_depth': [1000,500,1500,None,float],
                     'layer_rhi': [1.1,1.05,1.4,None,float],
                     'subsat_rhi': [0.4,0.4,0.8,None,float],
                     'soot_ei': [1e13,1e12,1e15,None,float],
                     'reference_temperature': [205.0,200.0,225.0,None,float],
                     'shear': [4.0e-3,0.5e-3,8.0e-3,None,float]}

for var, val_full in option_optim_params.items():
    default_opts[var] = val_full[0]
aero_extra = {}
for var, val_full in aerosol_optim_params.items():
    aero_extra[var] = val_full[0]
default_opts['aerosol_extra_opts'] = aero_extra

# Functions
def sample_cases(param_set,n_cases,rng):
    case_data = []
    for i_case in range(n_cases):
        new_case = {}
        for param, data_def in param_set.items():
            if param == 'ode_solver':
                # Special - this has to be chosen from a list
                i_choice = rng.integers(0,len(data_def[1]),1)[0]
                new_case[param] = data_def[1][i_choice]
                continue
            # Everything else has a continuous (or near-continuous) distribution
            (standard, lower, upper, rounding, dtype) = data_def
            # Allow for the exponent to be distributed uniformly instead
            log_scaling = (param == 'soot_ei')
            if log_scaling:
                upper = np.log10(upper)
                lower = np.log10(lower)
            new_val = lower + rng.random(1)[0] * (upper - lower)
            if log_scaling:
                new_val = np.power(10.0,new_val)
            # Round to the nearest value
            if rounding is not None:
                new_val = np.round(new_val/rounding) * rounding
            new_case[param] = dtype(new_val)
            #print(param,dtype(new_val))
        case_data.append(new_case)
    return case_data

def isolated_sim(clamp_opts,verbose,dt_store,n_hours,metric='area'):
    sim = simulator.setup_case_layer(**clamp_opts)
    if sim is None:
        t_run = 0.0
        result = 1.0e-10 # Prevent div-by-zero error later
        history_data = {'t': np.asarray([0.0]), 'mass': np.asarray([0.0])}
    else:
        t_start = time()
        # Force simulations to stop if they are longer than 5 minutes per hour on average
        sim.force_garbage_collection = force_garbage_collection
        if test_run:
            print(clamp_opts)
        sim.run_case(n_seconds=n_hours*3600,verbose=verbose,dt_store=dt_store,max_runtime=n_hours*300.0)
        t_stop = time()
        t_run = t_stop - t_start
        if metric == 'mass':
            result = np.nansum(sim.history.mass) * dt_store / 3600.0 # kg-hours
        elif metric == 'area':
            result = np.nansum(sim.history.area) * dt_store / 3600.0 # m2-hours
        elif metric == 'n':
            result = np.nansum(sim.history.n_total) * dt_store / 3600.0 # number-hours
        history_data = {'t': sim.history.t.copy(), 'mass': sim.history.mass.copy()}
    return t_run,result,history_data

def trial(sim_opts,case_data,verbose=False,n_hours=24,metric='area'):
    # Try out one set of parameters
    dt_store = sim_opts['time_step']
    result_vec = np.zeros(len(case_data)) + np.nan
    timing_vec = np.zeros(len(case_data)) + np.nan
    data_vec = []
    for i_case, case in enumerate(case_data):
        clamp_opts = copy.deepcopy(sim_opts)
        for var, val in case.items():
            clamp_opts[var] = val
        #if verbose:
        #    print(f' --> Test {i_case+1:5d} of {len(case_data):5d}')
        t_run, single_result, extended_data = isolated_sim(clamp_opts,verbose,dt_store,1 if test_run else n_hours,metric=metric)
        result_vec[i_case] = single_result
        timing_vec[i_case] = t_run
        data_vec.append(extended_data)
    return result_vec, timing_vec, data_vec

# Fitness function - must return an overall score as well as the timing and result scores
def fitness_simple(case_results, case_timing, case_data, ref_results, ref_timing, ref_data, error_threshold=0.1):
    if np.all(np.isnan(case_results)):
        # Case failed to finish
        return -np.inf, (-np.inf,-np.inf)
    # Deviation from the true result is always bad
    result_error = np.abs(case_results/ref_results - 1.0)
    # For the result score, we really want to stay within +/- 10%
    # Score a 10% error as being warranted for a 100% reduction in time
    mean_error = np.nanmean(result_error)
    weighted_error = (mean_error/error_threshold)**2
    result_score = 100.0 * (1.0 - weighted_error)
    # Similarly, look for a "percentage time reduction"
    timing_score = 100.0 * (1.0 - (np.sum(case_timing) / np.sum(ref_timing)))
    # The higher the combined score, the better
    return result_score + timing_score, (timing_score,result_score)

def interp_mass(t_vec,m_vec,t_interp):
    return np.interp(t_interp,t_vec,m_vec,right=0.0)

from scipy.stats import linregress
def fitness_r2(case_results, case_timing, case_data, ref_results, ref_timing, ref_data):
    if np.all(np.isnan(case_results)):
        # Case failed to finish
        return -np.inf, (-np.inf,-np.inf)
    # Use r2 as the score, based on interpolation at 5 minute intervals
    t_interval = 300.0
    n_max = 24*int(3600/t_interval)*len(case_results)
    m_all_case = np.zeros(n_max) + np.nan
    m_all_ref = np.zeros(n_max) + np.nan
    i_hi = 0
    for r_data, c_data in zip(ref_data,case_data):
        t_max = max([np.nanmax(r_data['t']),np.nanmax(c_data['t'])])
        # Interpolate at 5 minute intervals
        t_interp = np.arange(0,int(t_max),int(t_interval))
        i_lo = i_hi
        i_hi += t_interp.size
        m_all_case[i_lo:i_hi] = interp_mass(c_data['t'],c_data['mass'],t_interp)
        m_all_ref[i_lo:i_hi] = interp_mass(r_data['t'],r_data['mass'],t_interp)
    m_all_ref[np.isnan(m_all_ref)] = 0.0
    m_all_case[np.isnan(m_all_case)] = 0.0
    slope, intercept, r_value, p_value, std_err = linregress(m_all_ref,m_all_case)
    result_score = 100.0 * (r_value * r_value)
        
    # Similarly, look for a "percentage time reduction"
    timing_score = 100.0 * (1.0 - (np.sum(case_timing) / np.sum(ref_timing)))
    # The higher the combined score, the better
    return result_score + timing_score, (timing_score,result_score)

def choose_fitness_function(fitness = None, data=None, output_dir=None):
    if data is None:
        data = np.load(os.path.join(output_dir,f_stored),allow_pickle=True)
    ref_results = data['results']
    ref_timing = data['timing']
    ref_data = data['data']
    if fitness is None:
        fitness = lambda r, t, d :  fitness_r2(r,t,d,ref_results,ref_timing,ref_data)
    elif type(fitness) == str:
        if fitness.lower() == 'r2':
            fitness = lambda r, t, d :  fitness_r2(r,t,d,ref_results,ref_timing,ref_data)
        elif fitness.lower() == 'simple':
            fitness = lambda r, t, d :  fitness_simple(r,t,d,ref_results,ref_timing,ref_data)
        else:
            raise ValueError(f'Fitness evaluation function {fitness} not recognized.')
    return fitness

def generate_cases(n_cases,n_configs,rng):
    sim_cases = sample_cases(option_sim_params,n_cases,rng) if n_cases is not None else None
    option_configs = sample_cases(option_optim_params,n_configs,rng)
    aerosol_configs = sample_cases(aerosol_optim_params,n_configs,rng)
    return sim_cases, option_configs, aerosol_configs

def check_metric(metric):
    if metric == 'mass':
        summary_units = 'kg-hours'
    elif metric == 'area':
        summary_units = 'm2-hours'
    elif metric == 'n':
        summary_units = 'crystal-hours'
    else:
        raise ValueError(f'Summary metric {mmetric} not recognized')
    return summary_units

# Optimization
def run_reference(sim_cases,seed,force_recalculate=False,metric='area',output_dir=None):
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)
    summary_units = check_metric(metric)
    n_cases = len(sim_cases)
    recalculate = force_recalculate or not os.path.isfile(os.path.join(output_dir,f_stored))
    if not recalculate:
        data = np.load(os.path.join(output_dir,f_stored),allow_pickle=True)
        ref_results = data['results']
        ref_timing = data['timing']
        ref_data = data['data']
        recalculate = recalculate or (len(ref_timing) != n_cases) or (data['seed'] != seed)

    # This can run either because data wasn't stored or it had the wrong setup
    if recalculate:
        print('Regenerating reference data')
        ref_results, ref_timing, ref_data = trial(default_opts,sim_cases,verbose=True,metric=metric)
        np.savez(os.path.join(output_dir,f_stored),results=ref_results,timing=ref_timing,seed=seed,data=ref_data)

    print(f'Reference time to run all {n_cases:d} tests: {np.sum(ref_timing):.1f} seconds')
    print(f'Reference {metric:s}: {np.sum(ref_results):.5f} {summary_units:s}')

    return ref_results, ref_timing, ref_data

def test_generation(sim_cases,option_configs,aerosol_configs,fitness=None,data=None,best_config=None,best_score=0,generation_id="G0",metric='area',output_dir=None):
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)
    # For simplicity
    #fitness = lambda r, t, d :  fitness_simple(r,t,d,ref_results,ref_timing,ref_data)
    #fitness = lambda r, t, d :  fitness_r2(r,t,d,ref_results,ref_timing,ref_data)
    fitness = choose_fitness_function(fitness,data,output_dir)
    n_configs = len(option_configs)
    n_cases = len(sim_cases)

    summary_units = check_metric(metric)

    scores = []
    with tqdm(total=n_configs,disable=verbose) as pbar:
        for i_config in range(start_config,n_configs):
            if verbose:
                print(f'Configuration {i_config+1:5d} of {n_configs:5d}')
            f_output_i = generation_id + f_output.format(i_config)
            # Was the test already run?
            data_available = os.path.isfile(os.path.join(output_dir,f_output_i))
            if data_available:
                saved_data = np.load(os.path.join(output_dir,f_output_i),allow_pickle=True)
                data_test = saved_data['data']
                results = saved_data['results']
                timing = saved_data['timing']
                # Verify that the test was run for the same conditions!
                data_available = (seed == saved_data['seed'] and len(results) == n_cases)
            
            # Generate the option set even if the test wasn't run (needed in case we keep it!)
            clamp_opts = copy.deepcopy(default_opts)
            for param, val in option_configs[i_config].items():
                clamp_opts[param] = val
            clamp_opts['aerosol_extra_opts'] = aerosol_configs[i_config]

            # If the file was not there or if the previous test was not compatible, run the
            # trial and save the results
            if not data_available:
                try:
                    results,timing,data_test = trial(clamp_opts,sim_cases,verbose=verbose,metric=metric)
                except KeyboardInterrupt:
                    # Let these go through!
                    raise
                except:
                    results = np.zeros(n_cases) + np.nan
                    timing = np.zeros(n_cases) + np.inf
                    data_test = []
                # Save every test to allow different fitness scores to be tried out later
                np.savez(os.path.join(output_dir,f_output_i),results=results,timing=timing,seed=seed,data=data_test)

            score, scores_sep = fitness(results,timing,data_test)
            summary_quantity = np.sum(results)
            score_breakdown = ', '.join(['{:7.1%}'.format(x/100.0) for x in scores_sep])
            pbar.write(f'Configuration {i_config:5d} test complete. Score: {score:5.1f} [{np.sum(timing):7.1f} s, {summary_quantity:8.1f} {summary_units:s}; breakdown: {score_breakdown:s}]')
            if score > best_score:
                best_score = score
                best_config = copy.deepcopy(clamp_opts)
                pbar.write(f' --> New best configuration found!')
                with open(os.path.join(output_dir,'best_config.pkl'),'wb+') as f:
                    pickle.dump(best_config,f)
                np.savez(os.path.join(output_dir,f_compare),results=results,timing=timing,seed=seed,data=data_test)
            scores.append(score)
            gc.collect()
            pbar.update(1)
    return best_config, best_score, scores

def reproduce(parent_A, parent_B, mutated, mutation_rate, rng):
    out_dict = {}
    gene_names = list(parent_A.keys())
    choose_A = rng.random(len(gene_names)) < 0.5
    # Whether or not mutation occurs is independent
    mutate = rng.random(len(gene_names)) < mutation_rate
    for i_key, key in enumerate(gene_names):
        if mutate[i_key]:
            out_dict[key] = mutated[key]
        elif choose_A[i_key]:
            out_dict[key] = parent_A[key]
        else:
            out_dict[key] = parent_B[key]
    return out_dict
        

def breed_population(option_configs,aerosol_configs,scores,rng,survival_fraction=0.5,mutation_rate=0.01,keep_parents=False):
    # Breeds the best-performing sets
    assert not keep_parents, 'Retention of previous generation not yet implemented'
    # Mutation rate: independent probability that any given gene will mutate randomly (i.e. is generated at random,
    #                not from the parent genes)
    # Survival fraction: fraction of the previous generation used in the new generation
    # Rank from best to worst
    n_per_generation = len(scores)
    ranking = np.argsort(scores)[::-1]
    # Ensure that we have an even number of parent candidates (prevents asexual reproduction)
    n_breeding = int(np.floor(len(ranking) * survival_fraction * 0.5)) * 2
    breed_order = rng.permutation(ranking[:n_breeding])
    _, option_random, aerosol_random = generate_cases(None,n_per_generation,rng)
    offset = 0
    options_new = []
    aerosol_new = []
    for i_new in range(n_per_generation):
        i_parent = i_new * 2 - offset
        # We get one child per parent pair by default, so allow for
        # repartnering each time we exhaust the pool
        if i_parent >= n_breeding:
            breed_order = rng.permutation(breed_order)
            offset += n_breeding
            i_parent -= n_breeding
        opts_A = option_configs[breed_order[i_parent]]
        opts_B = option_configs[breed_order[i_parent+1]]
        aero_A = aerosol_configs[breed_order[i_parent]]
        aero_B = aerosol_configs[breed_order[i_parent+1]]
        options_new.append(reproduce(opts_A,opts_B,option_random[i_new],mutation_rate,rng))
        aerosol_new.append(reproduce(aero_A,aero_B,aerosol_random[i_new],mutation_rate,rng))
    return options_new, aerosol_new

# Embed in a functiont to avoid accidental overwrite
def default_settings():
    return dict(n_hours=24,n_cases=50,n_configs=100,seed=100100,force_recalculate=False)

if __name__ == '__main__':
    # Generate N test cases
    from sys import argv
    settings = default_settings()
    if len(argv) > 1:
        output_dir = argv[1]
    else:
        output_dir = 'calibration'
    seed = settings['seed']
    rng = np.random.default_rng(seed)
    n_per_generation = settings['n_configs']
    sim_cases, option_configs, aerosol_configs = generate_cases(settings['n_cases'],n_per_generation,rng)
    ref_results, ref_timing, ref_data = run_reference(sim_cases,seed,settings['force_recalculate'],output_dir=output_dir)
    data = dict(results=ref_results,timing=ref_timing,data=ref_data)
    
    # Starting from an initial random choice, breed new candidates
    metric='area'
    best_config = None
    best_score = 0
    G_option_configs = copy.deepcopy(option_configs)
    G_aerosol_configs = copy.deepcopy(aerosol_configs)
    max_runs = 10
    i_generation = 0
    while best_score < 199.9:
        if i_generation >= max_runs:
            break
        generation_id = f'G{i_generation:05d}'
        if i_generation > 0:
            # Breed the best cases together
            G_option_configs, G_aerosol_configs = breed_population(G_option_configs,G_aerosol_configs,scores,mutation_rate=0.01,survival_fraction=0.5,rng=rng,keep_parents=False)
        else:
            # First generation - no identifier
            generation_id=''
        best_config, best_score, scores = test_generation(sim_cases,G_option_configs,G_aerosol_configs,fitness=None,data=data,best_config=best_config,best_score=best_score,generation_id=generation_id,metric=metric,output_dir=output_dir)
        np.savez(os.path.join(output_dir,f'G{i_generation:05d}_configs.npz'),sim_cases=sim_cases,option_configs=G_option_configs,aerosol_configs=G_aerosol_configs,scores=scores)
        i_generation += 1
    print(f'Optimization halted after {i_generation:d} generations. Best score was {best_score:.1f} with configuration as follows:')
    for key, val in best_config.items():
        # Skip simulation parameters
        if key in option_sim_params.keys():
            continue
        print(f' --> {key:20s}: {val}')

def score_all_stored(n_configs = 10000, fitness = None, output_dir = None):
    
    if fitness is None or type(fitness) == str:
        # Load reference data
        data = np.load(os.path.join(output_dir,f_stored),allow_pickle=True)
        fitness = choose_fitness_function(fitness,data,output_dir)

    # Scan over all possible configurations (up to 1e4 by default)
    # Only return 1:N where N is the last valid one 
    scores = []
    r_scores = []
    t_scores = []
    last_valid = 0
    for i_config in range(n_configs):
        f_output_i = f_output.format(i_config)
        # Was the test already run?
        data_available = os.path.isfile(os.path.join(output_dir,f_output_i))
        if not data_available:
            score = np.nan
            scores_sep = (np.nan,np.nan)
        else:
            saved_data = np.load(os.path.join(output_dir,f_output_i),allow_pickle=True)
            data_test = saved_data['data']
            results = saved_data['results']
            timing = saved_data['timing']
            score, scores_sep = fitness(results,timing,data_test)
            last_valid = i_config
        scores.append(score)
        t_scores.append(scores_sep[0])
        r_scores.append(scores_sep[1])

    return scores[:last_valid], t_scores[:last_valid], r_scores[:last_valid]
