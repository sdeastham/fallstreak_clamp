#!/usr/bin/env python3
"""
Minimal demo of the 2D advection-diffusion solver with adaptive grid.
"""

import numpy as np
from petsc4py import PETSc
from petsc_2d_solver import AdaptiveAdvectionDiffusion2D

# Initialize PETSc
PETSc.Sys.popErrorHandler()

# Problem setup
nx, ny = 32, 32              # Initial grid
nx_max, ny_max = 128, 128    # Pre-allocated maximum
Lx, Ly = 10.0, 10.0          # Domain size

# Create uniform velocity field (flow in x-direction)
u_face = np.ones((nx_max+1, ny_max)) * 1.0
v_face = np.zeros((nx_max, ny_max+1))

# Create solver
solver = AdaptiveAdvectionDiffusion2D(
    nx=nx, ny=ny, 
    nx_max=nx_max, ny_max=ny_max,
    Lx=Lx, Ly=Ly,
    Dx=0.05, Dy=0.05,
    u_face=u_face, 
    v_face=v_face,
    bc_value=0.0
    # verbose=True  # Uncomment for detailed progress output
)

# Set initial condition (Gaussian blob)
def gaussian_ic(X, Y):
    return np.exp(-((X - 2.0)**2 + (Y - 5.0)**2) / 0.5)

solver.set_initial_condition(gaussian_ic)

# Solve
print("Solving 2D advection-diffusion with adaptive grid...")
print(f"Initial domain: {solver.get_domain_extent()}")

t, u = solver.solve(t0=0.0, tf=2.0, dt=0.05)

print(f"Completed at t={t:.2f}")
print(f"Solution range: [{u.min():.3e}, {u.max():.3e}]")
print(f"Grid size: {u.shape}")

# Optionally extend domain and continue
print("\nExtending domain to the right...")
solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 10.0))
t, u = solver.solve(t0=t, tf=4.0, dt=0.05)

print(f"Completed at t={t:.2f}")
print(f"Solution range: [{u.min():.3e}, {u.max():.3e}]")
print(f"Grid size: {u.shape}")

# Cleanup
solver.cleanup()
print("\nDone!")
