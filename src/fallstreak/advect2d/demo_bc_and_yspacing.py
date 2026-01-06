#!/usr/bin/env python3
"""
Demo of 1D boundary conditions and y-spacing updates
"""

import numpy as np
from petsc_2d_solver import AdaptiveAdvectionDiffusion2D

def main():
    print("=" * 60)
    print("Demo: 1D Boundary Conditions & Y-Spacing Updates")
    print("=" * 60)
    
    # Setup with vertical BC profile
    nx, ny = 16, 16
    nx_max, ny_max = 32, 32
    
    # Create a vertical BC profile (e.g., atmospheric pressure profile)
    # Higher values at bottom (surface), lower at top
    bc_profile = 1.0 * np.exp(-np.linspace(0, 5, ny_max))  # Exponential decay
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny,
        nx_max=nx_max, ny_max=ny_max,
        Lx=10.0, Ly=10.0,
        Dx=0.1, Dy=0.1,
        bc_value=bc_profile,
        verbose=True
    )
    
    print(f"\nInitial BC profile (first 5 values): {bc_profile[:5]}")
    print(f"Initial grid: dy = {solver.dy:.4f}, Ly = {solver.Ly:.4f}")
    
    # Set initial condition
    def gaussian(X, Y):
        return np.exp(-((X - 5.0)**2 + (Y - 5.0)**2) / 2.0)
    
    solver.set_initial_condition(gaussian)
    print("\nInitial condition set")
    
    # Solve for a bit
    t, u = solver.solve(t0=0.0, tf=1.0, dt=0.05)
    print(f"Solved to t = {t:.2f}")
    print(f"Solution range: [{u.min():.4f}, {u.max():.4f}]")
    
    # Simulate vertical motion: update y-spacing
    # E.g., domain rises and expands (pressure decreases)
    print("\n" + "-" * 60)
    print("Simulating vertical motion: domain expands")
    print("-" * 60)
    
    # Increase spacing by 20%
    dy_new = solver.dy * 1.2
    solver.update_y_spacing(dy_new=dy_new)
    print(f"Updated: dy = {solver.dy:.4f}, Ly = {solver.Ly:.4f}")
    
    # Update BC for new altitude (example: decrease all values)
    bc_profile_new = bc_profile * 0.9
    solver.update_boundary_condition(bc_profile_new)
    print(f"Updated BC profile (first 5 values): {solver.bc_value[:5]}")
    
    # Continue solving
    t, u = solver.solve(t0=t, tf=2.0, dt=0.05)
    print(f"\nSolved to t = {t:.2f}")
    print(f"Solution range: [{u.min():.4f}, {u.max():.4f}]")
    
    # Extend domain vertically
    print("\n" + "-" * 60)
    print("Extending domain vertically (adding cells above)")
    print("-" * 60)
    
    solver.extend_to_domain(x_extent=(0.0, 10.0), y_extent=(0.0, 15.0))
    u = solver.get_solution()
    print(f"New grid size: {u.shape}")
    print(f"New cells use BC values from profile")
    
    # Cleanup
    solver.cleanup()
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
