import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
import importlib
import copy

from clamp.simulator import simulator_obj, setup_case

default_opts = dict(p_flight=200.0,shear=4.0e-3,dx=100,dy=10,layer_depth=500,rng_seed=None,
                    diffusion_limited=True,use_predictor_corrector_for_growth=True,
                    n_crystal_clusters=int(5e3),r_init=1.0e-9,
                    time_step=300.0, reference_temperature=205.0,
                    layer_rhi=110.0, subsat_rhi=40.0,
                    soot_ei=1e15, lapse_rate=-2.5,
                    plume_depth=300, plume_width=100,
                    lognorm_standard_deviation=1.5)

simulators = {}
#simulators['Default'] = clamp.setup_case(**default_opts)

# Setup based on Lewellen 2014 Part 2 (https://doi.org/10.1175/JAS-D-13-0317.1)
default_opts = dict(p_flight=238.5,shear=4.0e-3,dx=100,dy=10,layer_depth=1000,rng_seed=None,
                    diffusion_limited=True,use_predictor_corrector_for_growth=True,
                    n_crystal_clusters=int(1e3),r_init=1.0e-9,
                    time_step=300.0, reference_temperature=205.0,
                    layer_rhi=110.0, subsat_rhi=40.0,
                    soot_ei=1e15, lapse_rate=-2.5,
                    plume_depth=300, plume_width=100,
                    lognorm_standard_deviation=1.5,
                    flight_velocity=237.0,
                    fuel_rate=5.78/237.0)

temperature_vec = [205,218,225,229]
rhi_vec = [110,130]
shear_vec = [2.0e-3,4.0e-3,8.0e-3]
depth_vec = [500,1000]
ei_vec = [12,13,14,15]
for temperature in temperature_vec:
    for rhi in rhi_vec:
        for depth in depth_vec:
            for shear in shear_vec:
                for ei_power in ei_vec:
                    clamp_opts = copy.deepcopy(default_opts)
                    clamp_opts['shear'] = shear
                    clamp_opts['reference_temperature'] = temperature
                    clamp_opts['layer_rhi'] = rhi
                    clamp_opts['layer_depth'] = depth
                    clamp_opts['soot_ei'] = np.power(10.0,float(ei_power))
                    sim_name = f'S{rhi-100:.0f}T{temperature:.0f}D{depth:.0f}s{shear*1.0e3:.0f}E{ei_power:.0f}'
                    f_name = f'{sim_name:s}.npz'
                    if os.path.isfile(f_name):
                        print(sim_name + ' [skipping]')
                        continue

                    print(sim_name)
                    #simulators[sim_name] = clamp.setup_case(**clamp_opts)
                    simulator = setup_case(**clamp_opts)
                    simulator.run_case(n_hours=24,dt_store=300)
                    #simulator.save(f_name)
