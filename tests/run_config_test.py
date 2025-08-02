import matplotlib.pyplot as plt
from fallstreak.clamp import simulator
from fallstreak import standard_config
import copy

# Arbitrary case data
n_hours = 24
full_config = simulator.simulator_obj.read_config([standard_config('default_config',return_filename=True),
                                                   standard_config('simple_contrail',return_filename=True)])
sim = simulator.simulator_obj.init_from_config(full_config)

sim.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
f,ax_arr = sim.history.quickplot()

mod_config = copy.deepcopy(full_config)
mod_config['flight']['soot_ei'] *= 5.0
sim = simulator.simulator_obj.init_from_config(mod_config)
sim.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
sim.history.quickplot(ax_arr)

mod_config = copy.deepcopy(full_config)
mod_config['flight']['soot_ei'] /= 5.0
sim = simulator.simulator_obj.init_from_config(mod_config)
sim.run_case(n_seconds=n_hours*3600.0,dt_store=300.0)
sim.history.quickplot(ax_arr)

# Last quickplot overwrites x limits
for ax in ax_arr.ravel():
    ax.set_xlim(0,24)

plt.show()