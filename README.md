# fallstreak

Low-overhead process models of contrail development. Current models present in fallstreak:
* CLAMP: Contrail Layer Approximation using Multi-crystal Parcels

## CLAMP

### Description

CLAMP approximates the behaviour of contrail ice by simulating ice crystals as Lagrangian super particles ("clusters"). Each cluster typically represents 10^6 - 10^9 crystals using a single radius and location. Water vapour is represented on a coarse 2D grid, and a convex hull is established at each time step around the clusters to determine the volume of air interacting with the crystals. A more complete explanation is being prepared for submission to a scientific journal.

### Requirements

CLAMP uses Git Large File Storage (LFS) to handle data required for radiative transfer calculations. It is strongly recommended that you download and install git lfs (including running the command `git lfs install`) before cloning the CLAMP repository.

At minimum, CLAMP requires installation of the following Python packages to simulate the physical evolution of a contrail:

* numpy
* scipy
* ruamel.yaml
* matplotlib (if plotting is desired)
* tqdm
* xarray
* netcdf4
* numba

The following packages are required to use the 2nd-order advection solver:

* petsc
* petsc4py

The following packages are required to perform radiative forcing calculations:

* pytz
* pysolar

CLAMP has been tested with Python 3.11 and 3.12.

### Operation

#### Input
The configuration for CLAMP is represented as a single `dict` with three items, each another `dict`:

* `met`: Meteorological data. This must specify the type of meteorological input. If a filepath is provided, it is assumed that this will be an APCEMM-style netCDF file with 2-D data present (time x altitude). An example can be seen in the standard configuration file `met_contrail.yaml`.
* `flight`: Flight parameters. This includes factors such as the flight velocity, local pressure-altitude (in hPa), and relevant emissions indices.
* `simulator`: Simulator parameters. This is where quantities such as grid resolution, number of clusters (super-particles), and solver tolerances are provided. In general these parameters should be kept constant when simulating different contrails.
* `early_plume`: Parameters for the early plume parameterisation.

These can either be loaded from one or more `.yaml` files or defined programmatically. An example of the former is shown in the example below.

#### Example with a simple layer
Running the following code will simulate two contrails forming in stable, supersaturated layers - one at a local RHi of 105%, then one at 110%:

```
from fallstreak.clamp import simulator
from fallstreak import standard_config
import matplotlib.pyplot as plt

# Load simulator, met, and flight parameters. To use a custom config
# file, use simulator.simulator_obj.read_config
full_config = standard_config(model='CLAMP',config_name='fast_ref_config')
met_config = standard_config(model='CLAMP',config_name='simple_contrail')

# Combine the met data setup into the configuration
simulator.merge(full_config,met_config)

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
    sim = simulator.simulator_obj.init_from_config(full_config)

    # Run the simulator for up to 24 hours, showing a progress bar (verbose=True)
    # NB: The storage time step will be the maximum of dt_store and the simulation time step
    sim.run_case(n_seconds=24*3600.0,dt_store=300.0,verbose=True)

    # Plot the 1D results
    f, ax_arr = sim.history.quickplot(ax_arr,f'RH$_i$ = {rhi:.1%}')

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
The following code will achieve the same as the above, but now by setting up an arbitrary meteorology:

```
import numpy as np
import matplotlib.pyplot as plt
import os
from fallstreak.clamp import simulator
from fallstreak import standard_config, data_directory

config = standard_config(model='CLAMP',config_name='fast_ref_config')
met_config = standard_config(model='CLAMP',config_name='met_contrail')
# An example met file included with the CLAMP code
f_met = os.path.join(data_directory(),'sample_met.nc')
met_config['met']['filepath'] = f_met

# Read met data into the configuration
simulator.simulator_obj.read_arbitrary_met(met_config['met'])

# Merge the met configuration in
simulator.merge(config,met_config)

# Run two simulations with different soot EIs
f, ax_arr = None, None
config['simulator']['rng_seed'] = 813910
for soot_ei in [2.0e13,2.0e14]:
    config['flight']['soot_ei'] = soot_ei
    sim = simulator.simulator_obj.init_from_config(config)
    sim.run_evolving(n_seconds=3600.0*24,t_met=config['met']['data']['time'],rhi_met=config['met']['data']['rhi'],T_met=config['met']['data']['temperature'],shear_met=config['met']['data']['shear'])
    f, ax_arr = sim.history.quickplot(ax_arr=ax_arr,label=f'Soot EI: {soot_ei:10.4e} kg$^{{-1}}$')
ax_arr.ravel()[0].legend()
```
