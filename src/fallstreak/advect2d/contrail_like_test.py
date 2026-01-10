import numpy as np
from petsc_2d_solver import AdaptiveAdvectionDiffusion2D
from petsc_2d_split_solver import SplitAdvectionDiffusion2D
from petsc4py import PETSc
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize
import plotly.graph_objects as go

# ====================
# Configuration
# ====================
interactive_plot = True  # Enable live plot updates during simulation

# Run the solver for 1 hour with adaptive time-stepping
total_time = 3600.0  # seconds
eddy_diffusivity = 10.0  # m2/s
p_at_zero = 22632.0  # Pa
T_at_zero = 216.65 # K
#lapse_rate = -9.8 / 1000.0  # K/m
lapse_rate = -1.0 * (223.15 - 216.65) / 1000.0  # K/m
wind_shear = 6.0e-3 # s^-1
# ARKIMEX (implicit-explicit) allows much larger timesteps than explicit RK
# Can use CFL >> 1 since diffusion is implicit
dt = 60.0  # seconds (NB: CFL > 1 if dt > 3 s)
use_split_solver = True

if use_split_solver:
    solver_type = 'split'
else:
    solver_type = 'arkimex'  # ARKIMEX (IMEX): implicit diffusion, explicit advection
    PETSc.Options().setValue("ts_type", solver_type) # type: ignore
    # Relax nonlinear solver tolerances for better convergence
    PETSc.Options().setValue("snes_rtol", 1e-3) # type: ignore
    PETSc.Options().setValue("snes_max_it", 20) # type: ignore
    PETSc.Options().setValue("ts_max_snes_failures", -1) # type: ignore  # Unlimited retries
    PETSc.Options().setValue("snes_linesearch_type", "basic") # type: ignore

def pressure_sample(y: np.ndarray) -> np.ndarray:
    """Sample pressure profile at given y-coordinates (height)."""
    p0 = p_at_zero
    T0 = T_at_zero
    L = lapse_rate
    R = 287.05  # J/(kg·K)
    g = 9.80665  # m/s²
    return p0 * (1 + (L * np.asarray(y)) / T0) ** (-g / (R * L))

def wind_sample(y: np.ndarray) -> np.ndarray:
    """Sample wind profile at given y-coordinates (height)."""
    return wind_shear * np.asarray(y)

class grid_obj:
    def __init__(self,nx:int,ny:int,dx:float,dy:float,x0:float=0.0,y0:float=0.0):
        self.nx = nx
        self.dx = dx
        self.ny = ny
        self.dy = dy
        self.x0 = x0
        self.y0 = y0
        x_lim = [x0, x0 + nx*dx]
        y_lim = [y0, y0 + ny*dy]
        self.x_edge = np.arange(x_lim[0], x_lim[1] + (dx/2), dx)
        self.y_edge = np.arange(y_lim[0], y_lim[1] + (dy/2), dy)
    @property
    def x_cent(self) -> np.ndarray:
        return self.x_edge[:-1] + self.dx/2
    @property
    def y_cent(self) -> np.ndarray:
        return self.y_edge[:-1] + self.dy/2
    @property
    def x_range(self) -> tuple[float,float]:
        return (self.x_edge[0], self.x_edge[-1])
    @property
    def y_range(self) -> tuple[float,float]:
        return (self.y_edge[0], self.y_edge[-1])

grid = grid_obj(
    nx=60,
    ny=170,
    dx=50.0,
    dy=10.0,
    x0=0.0,
    y0=-1700.0,
)
x0 = grid.x_range[0]
y0 = grid.y_range[0]
x_scale = 8  # 60*8=480 cells (more conservative)
y_scale = 2  # 170*2=340 cells
# Temporarily reduce this for testing
#x_scale = 1
#y_scale = 1

if use_split_solver:
    # Split solver: advection and diffusion solved separately
    adsolver = SplitAdvectionDiffusion2D(
        nx=grid.nx,
        ny=grid.ny,
        nx_max=grid.nx * x_scale,
        ny_max=grid.ny * y_scale,
        Lx=grid.nx * grid.dx,
        Ly=grid.ny * grid.dy,
        Dx=eddy_diffusivity,
        Dy=0.0, # No vertical diffusion
        u_face=np.zeros((grid.nx * x_scale + 1,grid.ny * y_scale)),
        v_face=np.zeros((grid.nx * x_scale,grid.ny * y_scale + 1)),
        bc_value=0.0,
        x0=x0,
        y0=y0,
        verbose=False  # Disable debug output
    )
else:
    # Full implicit-explicit solver
    adsolver = AdaptiveAdvectionDiffusion2D(
        nx=grid.nx,
        ny=grid.ny,
        nx_max=grid.nx * x_scale,
        ny_max=grid.ny * y_scale,
        Lx=grid.nx * grid.dx,
        Ly=grid.ny * grid.dy,
        Dx=eddy_diffusivity,
        Dy=0.0, # No vertical diffusion
        u_face=np.zeros((grid.nx * x_scale + 1,grid.ny * y_scale)),
        v_face=np.zeros((grid.nx * x_scale,grid.ny * y_scale + 1)),
        bc_value=0.0,
        x0=x0,
        y0=y0
    )

# Get full y-coordinate data so that we can determine the boundary conditions from the met
y_mid_full = adsolver.y_centers_full
# The quantity to be advected is the mixing ratio of water vapour
p_at_y = pressure_sample(y_mid_full) * 100.0 # Pa
T_at_y = T_at_zero - lapse_rate * y_mid_full # K

adsolver.update_boundary_condition(np.ones(adsolver.ny_max))  # Value of one at boundaries
# nx x ny
h2o_field = np.ones((adsolver.nx_active,adsolver.ny_active))
adsolver.set_initial_condition(h2o_field)

# Remove a square contrail-like region in the center
contrail_width = 500.0  # meters
contrail_height = 200.0  # meters
x_center = (grid.x_range[0] + grid.x_range[1]) / 2
y_center = (grid.y_range[0] + grid.y_range[1]) / 2
x_min = x_center - contrail_width / 2
x_max = x_center + contrail_width / 2
y_min = y_center - contrail_height / 2
y_max = y_center + contrail_height / 2

x_buffer = np.abs(wind_shear * y_min * dt * 2.0)  # Buffer distance based on wind shear and height
print(f'Buffer distance given this level of wind shear and time step: {x_buffer} m')

# Determine time at which we expect the contrail to exit the domain
t_lost = x_max / (wind_shear * (-y_min))
print(f'Expected departure time: {t_lost/60.0:.0f} minutes')

x_indices = np.where((adsolver.x_centers >= x_min) & (adsolver.x_centers <= x_max))[0]
y_indices = np.where((adsolver.y_centers >= y_min) & (adsolver.y_centers <= y_max))[0]
print(f'Removing contrail region: x [{x_min},{x_max}] m, y [{y_min},{y_max}] m')
print(f'x indices: {x_indices}, y indices: {y_indices}')
for ix in x_indices:
    for iy in y_indices:
        if ix < adsolver.nx_active and iy < adsolver.ny_active:
            h2o_field[ix,iy] = 0.0
adsolver.set_initial_condition(h2o_field)

# Setup visualization
# Enable interactive mode for live updates
if interactive_plot:
    try:
        import os
        # Check if DISPLAY is set (required for interactive plotting)
        if 'DISPLAY' not in os.environ:
            raise RuntimeError("No DISPLAY environment variable")
        plt.ion()
    except:
        print("Warning: Could not enable interactive mode (no display available)")
        print("Falling back to non-interactive 'Agg' backend")
        interactive_plot = False
        plt.switch_backend('Agg')
else:
    plt.switch_backend('Agg')

fig, ax = plt.subplots(figsize=(12, 8))
frames = []  # Store frames for video
times = []  # Store time points
solutions = []  # Store solution data for plotly animation

current_time = 0.0
plot_interval = 60.0  # Update plot every 60 seconds
last_plot_time = -plot_interval

while current_time < total_time:

    # Is the "contrail" too close to the boundary?
    # Find leftmost and rightmost columns with values < 0.95
    solution = adsolver.get_solution()
    initial_min, initial_max = solution.min(), solution.max()
    print(f'Range before domain check: [{initial_min:.6f}, {initial_max:.6f}]')
    left_col_idx = None
    right_col_idx = None

    for i in range(solution.shape[0]):
        if np.any(solution[i, :] < 0.95):
            left_col_idx = i
            break

    for i in range(solution.shape[0] - 1, -1, -1):
        if np.any(solution[i, :] < 0.95):
            right_col_idx = i
            break

    n_buffer = int(np.ceil(x_buffer / grid.dx)) # Number of grid cells in buffer zone
    
    domain_extended = False
    if left_col_idx is not None and left_col_idx < n_buffer:
        print(f'Extending grid to the left at time {current_time:.1f} s')
        print(f'Current domain x-range: [{adsolver.x0}, {adsolver.x1}] m')
        x0_new = adsolver.x0 - n_buffer * grid.dx
        domain_valid = adsolver.extend_to_domain(
            [x0_new, adsolver.x1],
            [adsolver.y0, adsolver.y1]
        )
        print(f'New domain x-range: [{adsolver.x0}, {adsolver.x1}] m')
        if not domain_valid:
            raise ValueError('Advection-diffusion solver could not be extended to new domain size')
        domain_extended = True
    if right_col_idx is not None and right_col_idx > (adsolver.nx_active - n_buffer):
        print(f'Extending grid to the right at time {current_time:.1f} s')
        x1_new = adsolver.x1 + n_buffer * grid.dx
        domain_valid = adsolver.extend_to_domain(
            [adsolver.x0, x1_new],
            [adsolver.y0, adsolver.y1]
        )
        if not domain_valid:
            raise ValueError('Advection-diffusion solver could not be extended to new domain size')
        domain_extended = True
    elif right_col_idx is not None and right_col_idx < (adsolver.nx_active - n_buffer * 2):
        print(f'Contracting grid on the right at time {current_time:.1f} s')
        x1_new = adsolver.x1 - n_buffer * grid.dx
        domain_valid = adsolver.extend_to_domain(
            [adsolver.x0, x1_new],
            [adsolver.y0, adsolver.y1]
        )
        if not domain_valid:
            raise ValueError('Advection-diffusion solver could not be contracted to new domain size')
        domain_extended = True
    
    if domain_extended:
        # Regenerate grid
        grid = grid_obj(
            nx=adsolver.nx_active,
            ny=adsolver.ny_active,
            dx=grid.dx,
            dy=grid.dy,
            x0=adsolver.x0,
            y0=adsolver.y0
        )
        solution = adsolver.get_solution()
        post_extension_min, post_extension_max = solution.min(), solution.max()
        print(f'Range after extension: [{post_extension_min:.6f}, {post_extension_max:.6f}]')
        assert np.isclose(initial_min, post_extension_min) and np.isclose(initial_max, post_extension_max), \
            "Solution range changed after domain extension!"
    
    # Check if the grid has changed size
    if adsolver.ny_active != grid.ny or adsolver.nx_active != grid.nx or \
        adsolver.x0 != grid.x_edge[0] or adsolver.y0 != grid.y_edge[0] or \
        adsolver.x1 != grid.x_edge[-1] or adsolver.y1 != grid.y_edge[-1]: # type: ignore
        x0 = grid.x_edge[0]
        y0 = grid.y_edge[0]
        x1 = grid.x_edge[-1]
        y1 = grid.y_edge[-1]
        domain_valid = adsolver.extend_to_domain([x0,x1],[y0,y1])
        if not domain_valid:
            raise ValueError('Advection-diffusion solver could not be extended to new domain size')
    
    # Update the initial condition
    #adsolver.set_initial_condition((self.h2o_molec_density / self.air_molec_density_2D).T)
    # Set the velocity field
    wind_speed = wind_sample(adsolver.y_centers_full)
    adsolver.update_velocity(u_face = wind_speed[None,:] * np.ones((adsolver.nx_max+1,1)))
    # Diagnose CFL number
    u_max = np.max(np.abs(wind_speed))
    dx = grid.dx
    cfl = u_max * dt / dx
    print(f'PETSc advection: u_max={u_max:.2f} m/s, dx={dx:.1f}m, dt={dt:.1f}s → CFL={cfl:.3f}')
    # Update the diffusivities
    adsolver.Dx = eddy_diffusivity
    adsolver.Dy = 0.0 # No vertical diffusion
    # Use adaptive time-stepping with smaller initial dt for ARKIMEX startup
    dt_init = 0.1  # Start very small for first step
    _, h2o_vmr_new = adsolver.solve(
        t0=0, tf=dt, dt=dt_init, 
        adaptive=True, rtol=1e-2, atol=1e-5,
        dt_min=0.01, dt_max=dt
    )
    
    current_time += dt
    
    # Plotting!
    # Update visualization at regular intervals
    if current_time - last_plot_time >= plot_interval or current_time >= total_time:
        last_plot_time = current_time
        
        # Get current solution
        solution = adsolver.get_solution()
        x_coords = adsolver.x_centers
        y_coords = adsolver.y_centers
        
        # Clear and update plot
        ax.clear()
        im = ax.contourf(x_coords, y_coords, solution.T, levels=np.linspace(0,1,21), cmap='RdYlBu_r', vmin=0,vmax=1)
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_title(f'H2O Mixing Ratio at t = {current_time:.0f} s ({current_time/60:.1f} min)', fontsize=14)
        if len(frames) == 0:  # Add colorbar only once
            cb = plt.colorbar(im, ax=ax, label='H2O VMR')
        ax.grid(True, alpha=0.3)
        
        # Store frame for video
        fig.canvas.draw()
        if interactive_plot:
            try:
                plt.pause(0.01)  # Allow GUI to update
            except:
                pass  # Ignore errors if no display available
        # Use buffer_rgba() for newer matplotlib versions
        buf = fig.canvas.buffer_rgba()
        frame = np.asarray(buf)
        frames.append(frame.copy())
        times.append(current_time)
        solutions.append(solution.copy())  # Store solution data
        
        # Check monotonicity
        sol_min, sol_max = solution.min(), solution.max()
        print(f'Time: {current_time:.0f}s ({current_time/60:.1f} min) | Range: [{sol_min:.6f}, {sol_max:.6f}]')

# Print performance summary
if use_split_solver and hasattr(adsolver, 'print_timing_summary'):
    adsolver.print_timing_summary()

# Turn off interactive mode before saving
if interactive_plot:
    plt.ioff()

# Save frames as images (always works)
print('\nSaving frames as images...')
import os
frames_dir = 'contrail_frames'
os.makedirs(frames_dir, exist_ok=True)
for i, (frame, t) in enumerate(zip(frames, times)):
    # Convert RGBA to RGB
    from PIL import Image
    img = Image.fromarray(frame)
    img.save(f'{frames_dir}/frame_{i:03d}_t{int(t)}s.png')
print(f'Saved {len(frames)} frames to {frames_dir}/')

# Try to save as video (requires ffmpeg)
try:
    print('\nSaving video...')
    from matplotlib.animation import FFMpegWriter
    writer = FFMpegWriter(fps=5, metadata=dict(artist='Contrail Simulation'), bitrate=1800)
    
    fig_video, ax_video = plt.subplots(figsize=(12, 8))
    
    def animate(frame_idx):
        ax_video.clear()
        ax_video.imshow(frames[frame_idx])
        ax_video.axis('off')
        ax_video.set_title(f't = {times[frame_idx]:.0f} s', fontsize=14)
        return ax_video,
    
    ani = animation.FuncAnimation(fig_video, animate, frames=len(frames), interval=200, blit=False)
    ani.save('contrail_simulation.mp4', writer=writer)
    print('Video saved as contrail_simulation.mp4')
    plt.close(fig_video)
except Exception as e:
    print(f'Could not save video (ffmpeg may not be available): {e}')
    print('Frames are saved as individual images in the contrail_frames/ directory')

# Create interactive HTML with plotly (animated)
print('Creating interactive animated HTML...')
x_coords = adsolver.x_centers_full[:adsolver.nx_active]
y_coords = adsolver.y_centers_full[:adsolver.ny_active]

# Create frames for plotly animation
plotly_frames = []
for i, (sol, t) in enumerate(zip(solutions, times)):
    plotly_frames.append(
        go.Frame(
            data=[go.Heatmap(
                z=sol.T,
                x=x_coords,
                y=y_coords,
                colorscale='RdYlBu_r',
                zmin=0,
                zmax=1,
                colorbar=dict(title='H2O VMR')
            )],
            name=f'frame_{i}',
            layout=go.Layout(title=f'H2O Mixing Ratio at t = {t:.0f} s ({t/60:.1f} min)')
        )
    )

# Create initial figure
fig_plotly = go.Figure(
    data=[go.Heatmap(
        z=solutions[0].T,
        x=x_coords,
        y=y_coords,
        colorscale='RdYlBu_r',
        zmin=0,
        zmax=1,
        colorbar=dict(title='H2O VMR')
    )],
    frames=plotly_frames
)

# Add play and pause buttons
fig_plotly.update_layout(
    title=f'H2O Mixing Ratio at t = {times[0]:.0f} s',
    xaxis_title='X (m)',
    yaxis_title='Y (m)',
    width=1000,
    height=700,
    updatemenus=[dict(
        type='buttons',
        showactive=False,
        buttons=[
            dict(label='Play',
                 method='animate',
                 args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=True)]),
            dict(label='Pause',
                 method='animate',
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode='immediate')])
        ],
        x=0.1,
        y=1.15
    )],
    sliders=[dict(
        active=0,
        yanchor='top',
        y=-0.1,
        xanchor='left',
        currentvalue=dict(prefix='Time: ', visible=True, xanchor='right'),
        steps=[dict(
            args=[[f'frame_{i}'], dict(frame=dict(duration=0, redraw=True), mode='immediate')],
            label=f'{t:.0f}s',
            method='animate'
        ) for i, t in enumerate(times)]
    )]
)

fig_plotly.write_html('contrail_simulation.html')
print('Interactive animated plot saved as contrail_simulation.html')

# Note: When interactive_plot=True, figures were already displayed during simulation
# plt.show() can cause issues after interactive drawing, so we skip it
if not interactive_plot:
    # Close figure to free memory in non-interactive mode
    plt.close(fig)