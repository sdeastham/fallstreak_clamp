import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
import importlib
import clamp.simulator
import copy

# Arbitrary case data
n_hours = 12
full_config = clamp.simulator.simulator_obj.read_config(['sim_config','contrail_config'])
simulator = clamp.simulator.simulator_obj.init_from_file(['sim_config','contrail_config'])

simulator.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
f,ax_arr = simulator.history.quickplot()

mod_config = copy.deepcopy(full_config)
mod_config['flight']['soot_ei'] *= 5.0
simulator2 = clamp.simulator.simulator_obj.init_from_config(mod_config)
simulator2.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
simulator2.history.quickplot(ax_arr)
plt.show()