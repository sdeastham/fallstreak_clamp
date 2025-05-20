import matplotlib.pyplot as plt
import clamp.simulator
import copy

# Arbitrary case data
n_hours = 24
full_config = clamp.simulator.simulator_obj.read_config(['configs/default_config','configs/simple_contrail'])
simulator = clamp.simulator.simulator_obj.init_from_config(full_config)

simulator.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
f,ax_arr = simulator.history.quickplot()

mod_config = copy.deepcopy(full_config)
mod_config['flight']['soot_ei'] *= 5.0
simulator2 = clamp.simulator.simulator_obj.init_from_config(mod_config)
simulator2.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
simulator2.history.quickplot(ax_arr)

mod_config = copy.deepcopy(full_config)
mod_config['flight']['soot_ei'] /= 5.0
simulator3 = clamp.simulator.simulator_obj.init_from_config(mod_config)
simulator3.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
simulator3.history.quickplot(ax_arr)

# Last quickplot overwrites x limits
for ax in ax_arr.ravel():
    ax.set_xlim(0,24)

plt.show()