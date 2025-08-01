# fallstreak

Low-overhead process models of contrail development. Current models present in fallstreak:
* CLAMP: Contrail Layer Approximation using Multi-crystal Parcels

## CLAMP

### Description

CLAMP approximates the behaviour of contrail ice by simulating ice crystals as Lagrangian super particles ("clusters"). Each cluster typically represents 10^6 - 10^9 crystals using a single radius and location. Water vapour is represented on a coarse 2D grid, and a convex hull is established at each time step around the clusters to determine the volume of air interacting with the crystals. A more complete explanation is being prepared for submission to a scientific journal.

### Requirements

At minimum, CLAMP requires installation of the following packages:

* numpy
* scipy
* ruamel.yaml
* matplotlib (if plotting is desired)
* tqdm
* xarray
* netcdf4

CLAMP has been tested with Python 3.11 and 3.12.

### Operation

#### Input
The configuration for CLAMP is represented as a single `dict` with three items, each another `dict`:

* `met`: Meteorological data. This must specify the type of meteorological input (either a stable `layer` with fixed parameters, or `arbitrary` input to be loaded from a file). Currently only `layer` input is supported through the standard configuration interface. The arguments to the meteorology object are represented by the `arguments` `dict`, itself a member of the `met` `dict`.
* `flight`: Flight parameters. This includes factors such as the flight velocity, local pressure-altitude (in hPa), and relevant emissions indices.
* `simulator`: Simulator parameters. This is where quantities such as grid resolution, number of clusters (super-particles), and solver tolerances are provided. In general these parameters should be kept constant when simulating different contrails.

These can either be loaded from one or more `.yaml` files or defined programmatically. An example of the former is shown in the example below.

#### Example with a simple layer
Running the following code will simulate two contrails forming in stable, supersaturated layers - one at a local RHi of 105%, then one at 110%:

```
import clamp.simulator
import matplotlib.pyplot as plt

# Load simulator, met, and flight parameters
full_config = clamp.simulator.simulator_obj.read_config(['configs/default_config','configs/simple_contrail'])

# Adjust parameters programmatically
full_config['flight']['soot_ei'] = 2.0e13
# Set the RNG seed - not usually necessary but this will
# ensure that your simulation results match the reference exactly
full_config['simulator']['rng_seed'] = 813910

# Axes will be generated on first call
ax_arr = None

# Simulate two different situations: RHi = 105% or 110%
for rhi in [1.05,1.1]:
    # Update the relative humidity programmatically
    full_config['met']['arguments']['layer_rhi'] = rhi

    # Establish the simulator object
    simulator = clamp.simulator.simulator_obj.init_from_config(full_config)

    # Run the simulator for up to 24 hours, showing a progress bar (verbose=True)
    # NB: The storage time step will be the maximum of dt_store and the simulation time step
    simulator.run_case(n_seconds=24*3600.0,dt_store=300.0,verbose=True)

    # Plot the 1D results
    f, ax_arr = simulator.history.quickplot(ax_arr,f'RH$_i$ = {rhi:.1%}')

# quickplot always uses the limits from the last plot
for ax in ax_arr.ravel():
    ax.set_xlim(0,12)

# Show the labels
ax_arr.ravel()[0].legend()

# Show the plot
plt.show()
```

The results should be as shown below.

![Screenshot of the result of running the example](img/reference_result.png)

#### Example with arbitrary meteorology
The following code will achieve the same as the above, but now by setting up an arbitrary meteorology. This
approach can be adapted to either read in data from an outside model or from archived meteorological data,
and can allow an evolving field (try setting `fade_time` to 3.0, for example):

```
import numpy as np
import matplotlib.pyplot as plt
import clamp.simulator
from clamp.met_arbitrary import generate_layer
from atmos_isa_mini import altitude_to_pressure, pressure_to_altitude
config = clamp.simulator.simulator_obj.read_config(['configs/default_config.yaml','configs/simple_contrail'],allow_incomplete=False)
p_flight = config['flight']['p_flight']
T_flight = 217.0
z_flight = pressure_to_altitude(np.asarray([p_flight*100.0]))[0]
p_below = altitude_to_pressure(np.asarray([z_flight-1000.0]))[0] * 0.01
max_rhi = 1.1 # fraction
subsat_rhi = 0.5 # fraction
layer_base_pressure = p_below # hPa
shear = 6.0 # m/s/km

f, ax_arr = None, None
config['simulator']['rng_seed'] = 813910
config['flight']['soot_ei'] = 2.0e13
updraft_cm_s = 0.0
for fade_time in [1.0,np.inf]:
    config['met'] = generate_layer(p_flight=config['flight']['p_flight'],T_flight=T_flight,p_layer_base=layer_base_pressure,
                                    layer_rhi=max_rhi,lapse_rate=-8.14,
                                    shear=shear,subsat_rhi=subsat_rhi,rhi_fade_time=fade_time,updraft_cm_s=updraft_cm_s)
    simulator = clamp.simulator.simulator_obj.init_from_config(config)
    simulator.run_evolving(n_seconds=3600.0*24,t_met=config['met']['data']['time'],rhi_met=config['met']['data']['rhi'],T_met=config['met']['data']['temperature'],shear_met=config['met']['data']['shear'])
    f, ax_arr = simulator.history.quickplot(ax_arr=ax_arr,label=f'Fade: {fade_time:.0f} hours')
ax_arr.ravel()[0].legend()
```