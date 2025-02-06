import numpy as np
import copy
import os
import matplotlib.pyplot as plt

from clamp.contrail_properties import contrail_init
from clamp.aerosol import aerosol
from clamp.simulator import simulator_obj, setup_case
from clamp.grid import grid_obj
from clamp.history import history_data_obj

temperature = 205.0
rh_ice = 120.0
soot_ei = 1e15
flight_velocity = 237.0
fuel_rate = 5.78/flight_velocity
activation_fraction = 1.0
EI_ice_eff = activation_fraction * soot_ei
brunt_vaisala = 0.0115
wingspan = 60.3

f_survival, contrail_height, contrail_width = contrail_init(temperature, rh_ice, EI_ice_eff, brunt_vaisala, wingspan, fuel_rate, flight_velocity)

default_opts = dict(p_flight=238.5,shear=1.0e-3,dx=100,dy=10,layer_depth=1000,rng_seed=None,
                    diffusion_limited=True,use_predictor_corrector_for_growth=True,
                    n_crystal_clusters=int(1e3),r_init=1.0e-9,
                    time_step=300.0, reference_temperature=temperature,
                    layer_rhi=rh_ice, subsat_rhi=20.0,
                    soot_ei=soot_ei, lapse_rate=-9.8 + (2.5*0.667),
                    plume_depth=contrail_height, plume_width=contrail_width,
                    lognorm_standard_deviation=1.5,
                    flight_velocity=flight_velocity,
                    fuel_rate=fuel_rate)

results = {}
for shear in np.arange(8e-3,-8e-3-1e-10,-2e-3):
    print(shear)
    clamp_opts = copy.deepcopy(default_opts)
    clamp_opts['shear'] = shear
    simulator = setup_case(**clamp_opts,store_point_timeseries=True)
    simulator.run_case(n_hours=24,dt_store=300,extension_factor=5,verbose=True)
    hist = simulator.history
    results[shear] = {'t': hist.t.copy(), 'm': hist.mass.copy()}

f, ax = plt.subplots()
for shear, data in results.items():
    ax.plot(data['t'],data['m'],label=shear)
ax.legend()
