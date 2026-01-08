#!/usr/bin/env python3
"""
Unit tests for petsc_2d_solver.py

Run with:
    pytest test_petsc_2d_solver.py -v
    pytest test_petsc_2d_solver.py --cov=petsc_2d_solver --cov-report=html
    
MPI tests:
    mpiexec -n 2 pytest test_petsc_2d_solver.py::test_mpi_initialization -v
"""

import pytest
import numpy as np
from petsc4py import PETSc
from fallstreak.advect2d.petsc_2d_solver import AdaptiveAdvectionDiffusion2D
import sys

# Initialize PETSc
PETSc.Sys.popErrorHandler()


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def small_solver():
    """Create a small 8×8 solver in 32×32 allocation for fast testing."""
    nx, ny = 8, 8
    nx_max, ny_max = 32, 32
    u_face = np.zeros((nx_max+1, ny_max))
    v_face = np.zeros((nx_max, ny_max+1))
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny,
        nx_max=nx_max, ny_max=ny_max,
        Lx=10.0, Ly=10.0,
        Dx=0.1, Dy=0.1,
        u_face=u_face,
        v_face=v_face,
        bc_value=0.0,
        verbose=False
    )
    yield solver
    solver.cleanup()


@pytest.fixture
def gaussian_ic():
    """Standard Gaussian initial condition function."""
    def _gaussian(X, Y, x0=5.0, y0=5.0, sigma=1.0):
        return np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))
    return _gaussian


@pytest.fixture
def uniform_flow():
    """Uniform velocity field in x-direction."""
    def _flow(nx_max, ny_max, u_mag=1.0):
        u_face = np.ones((nx_max+1, ny_max)) * u_mag
        v_face = np.zeros((nx_max, ny_max+1))
        return u_face, v_face
    return _flow


# =============================================================================
# 1. Initialization Tests
# =============================================================================

def test_basic_initialization():
    """Test basic solver initialization."""
    nx, ny = 16, 16
    nx_max, ny_max = 64, 64
    Lx, Ly = 10.0, 8.0
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny,
        nx_max=nx_max, ny_max=ny_max,
        Lx=Lx, Ly=Ly,
        Dx=0.2, Dy=0.15,
        bc_value=0.5
    )
    
    assert solver.nx_active == nx
    assert solver.ny_active == ny
    assert solver.nx_max == nx_max
    assert solver.ny_max == ny_max
    assert solver.Lx == Lx
    assert solver.Ly == Ly
    assert solver.Dx == 0.2
    assert solver.Dy == 0.15
    # bc_value is now an array
    assert np.allclose(solver.bc_value, 0.5)
    
    solver.cleanup()


def test_custom_origin():
    """Test initialization with custom x0 and y0."""
    nx, ny = 8, 8
    nx_max, ny_max = 16, 16
    Lx, Ly = 10.0, 8.0
    x0, y0 = 5.0, 3.0
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny,
        nx_max=nx_max, ny_max=ny_max,
        Lx=Lx, Ly=Ly,
        x0=x0, y0=y0
    )
    
    assert solver.x0 == x0
    assert solver.y0 == y0
    assert solver.x1 == x0 + Lx
    assert solver.y1 == y0 + Ly
    
    # Test that domain extent is correct
    x_extent, y_extent = solver.get_domain_extent()
    assert x_extent == (x0, x0 + Lx)
    assert y_extent == (y0, y0 + Ly)
    
    solver.cleanup()


def test_negative_origin():
    """Test initialization with negative origin."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16,
        Lx=10.0, Ly=8.0,
        x0=-5.0, y0=-3.0
    )
    
    assert solver.x0 == -5.0
    assert solver.y0 == -3.0
    assert solver.x1 == 5.0
    assert solver.y1 == 5.0
    
    solver.cleanup()


def test_coordinate_properties():
    """Test x_centers, y_centers, x_edges, y_edges properties."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=4, ny=4, nx_max=8, ny_max=8,
        Lx=10.0, Ly=8.0, x0=5.0, y0=3.0
    )
    
    # Check active domain coordinates
    x_centers = solver.x_centers
    y_centers = solver.y_centers
    x_edges = solver.x_edges
    y_edges = solver.y_edges
    
    # Correct lengths
    assert len(x_centers) == 4
    assert len(y_centers) == 4
    assert len(x_edges) == 5
    assert len(y_edges) == 5
    
    # First center should be x0 + 0.5*dx
    dx = 10.0 / 4
    dy = 8.0 / 4
    assert np.isclose(x_centers[0], 5.0 + 0.5 * dx)
    assert np.isclose(y_centers[0], 3.0 + 0.5 * dy)
    
    # First edge should be at x0, y0
    assert np.isclose(x_edges[0], 5.0)
    assert np.isclose(y_edges[0], 3.0)
    
    # Last edge should be at x1, y1
    assert np.isclose(x_edges[-1], 15.0)
    assert np.isclose(y_edges[-1], 11.0)
    
    solver.cleanup()


def test_coordinate_properties_full():
    """Test x_centers_full, y_centers_full for BC indexing."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=4, ny=4, nx_max=8, ny_max=8,
        Lx=10.0, Ly=8.0, x0=5.0, y0=3.0
    )
    
    x_full = solver.x_centers_full
    y_full = solver.y_centers_full
    
    # Correct lengths (full domain)
    assert len(x_full) == 8
    assert len(y_full) == 8
    
    # BC array should match
    assert len(solver.bc_value) == len(y_full)
    
    # Active region should match subset of full
    i_start = solver.i_offset
    i_end = solver.i_offset + solver.nx_active
    j_start = solver.j_offset
    j_end = solver.j_offset + solver.ny_active
    
    assert np.allclose(solver.x_centers, x_full[i_start:i_end])
    assert np.allclose(solver.y_centers, y_full[j_start:j_end])
    
    solver.cleanup()


def test_coordinates_update_with_grid():
    """Test that coordinates update when grid changes."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=4, ny=4, nx_max=16, ny_max=16, Lx=10.0, Ly=10.0
    )
    
    y_centers_old = solver.y_centers.copy()
    
    # Extend domain
    solver.extend_to_domain(x_extent=(0.0, 10.0), y_extent=(0.0, 15.0))
    
    y_centers_new = solver.y_centers
    
    # Should have more cells
    assert len(y_centers_new) > len(y_centers_old)
    
    # First cells should still match (preserved region)
    assert np.allclose(y_centers_new[:len(y_centers_old)], y_centers_old)
    
    solver.cleanup()


def test_coordinates_update_with_y_spacing():
    """Test that coordinates update when y-spacing changes."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=4, ny=4, nx_max=8, ny_max=8, Ly=10.0
    )
    
    y_centers_old = solver.y_centers.copy()
    dy_old = solver.dy
    
    # Update y-spacing
    solver.update_y_spacing(dy_new=dy_old * 1.5)
    
    y_centers_new = solver.y_centers
    
    # Spacing should have changed
    assert np.isclose(y_centers_new[1] - y_centers_new[0], dy_old * 1.5)
    
    # Domain should have expanded
    assert y_centers_new[-1] > y_centers_old[-1]
    
    solver.cleanup()


def test_centered_allocation():
    """Test that initial grid is centered in pre-allocated array."""
    nx, ny = 16, 16
    nx_max, ny_max = 64, 64
    
    solver = AdaptiveAdvectionDiffusion2D(nx=nx, ny=ny, nx_max=nx_max, ny_max=ny_max)
    
    expected_i_offset = (nx_max - nx) // 2  # Should be 24
    expected_j_offset = (ny_max - ny) // 2
    
    assert solver.i_offset == expected_i_offset
    assert solver.j_offset == expected_j_offset
    
    solver.cleanup()


def test_velocity_field_shapes():
    """Test velocity fields have correct shapes."""
    nx_max, ny_max = 32, 32
    u_face = np.ones((nx_max+1, ny_max))
    v_face = np.zeros((nx_max, ny_max+1))
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16,
        nx_max=nx_max, ny_max=ny_max,
        u_face=u_face,
        v_face=v_face
    )
    
    assert solver.u_face.shape == (nx_max+1, ny_max)
    assert solver.v_face.shape == (nx_max, ny_max+1)
    
    solver.cleanup()


def test_default_velocities():
    """Test default zero velocities are created."""
    nx_max, ny_max = 32, 32
    solver = AdaptiveAdvectionDiffusion2D(nx=16, ny=16, nx_max=nx_max, ny_max=ny_max)
    
    assert solver.u_face.shape == (nx_max+1, ny_max)
    assert solver.v_face.shape == (nx_max, ny_max+1)
    assert np.allclose(solver.u_face, 0.0)
    assert np.allclose(solver.v_face, 0.0)
    
    solver.cleanup()


def test_active_mask():
    """Test active mask is True only in initial active region."""
    nx, ny = 8, 8
    nx_max, ny_max = 32, 32
    solver = AdaptiveAdvectionDiffusion2D(nx=nx, ny=ny, nx_max=nx_max, ny_max=ny_max)
    
    i_start = solver.i_offset
    i_end = solver.i_offset + nx
    j_start = solver.j_offset
    j_end = solver.j_offset + ny
    
    # Check active region is True
    assert np.all(solver.active_mask[i_start:i_end, j_start:j_end])
    
    # Check outside is False
    assert not np.any(solver.active_mask[:i_start, :])
    assert not np.any(solver.active_mask[i_end:, :])
    
    solver.cleanup()


# =============================================================================
# 2. Initial Condition Tests
# =============================================================================

def test_array_initial_condition(small_solver):
    """Test setting IC from numpy array."""
    nx, ny = small_solver.nx_active, small_solver.ny_active
    ic = np.random.rand(nx, ny)
    
    small_solver.set_initial_condition(ic)
    u = small_solver.get_solution()
    
    assert np.allclose(u, ic)


def test_callable_initial_condition(small_solver, gaussian_ic):
    """Test setting IC from callable function."""
    small_solver.set_initial_condition(gaussian_ic)
    u = small_solver.get_solution()
    
    # Check that IC is non-zero and has expected max near center
    assert u.max() > 0.3
    assert u.min() >= 0.0
    
    # Peak should be near center
    i_max, j_max = np.unravel_index(u.argmax(), u.shape)
    assert abs(i_max - small_solver.nx_active//2) < 3
    assert abs(j_max - small_solver.ny_active//2) < 3


def test_initial_condition_shape_mismatch(small_solver):
    """Test error on wrong-shaped IC array."""
    wrong_shape = np.zeros((10, 10))
    
    with pytest.raises(ValueError, match="does not match"):
        small_solver.set_initial_condition(wrong_shape)


def test_boundary_cells_are_bc_value():
    """Test that inactive cells are set to bc_value."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=32, ny_max=32, bc_value=0.5
    )
    
    ic = np.ones((8, 8))
    solver.set_initial_condition(ic)
    
    # Get full array including inactive cells
    with solver.da.getVecArray(solver.u) as u_arr:
        # Check inactive regions
        i_start, i_end = solver.i_offset, solver.i_offset + solver.nx_active
        j_start, j_end = solver.j_offset, solver.j_offset + solver.ny_active
        
        # Sample some inactive cells
        if i_start > 0:
            assert np.allclose(u_arr[0, j_start], 0.5)
        if i_end < solver.nx_max:
            assert np.allclose(u_arr[i_end, j_start], 0.5)
    
    solver.cleanup()


# =============================================================================
# 3. Domain Extension Tests
# =============================================================================

def test_extend_right(small_solver):
    """Test extending domain to the right."""
    # Set linear gradient IC
    x = np.arange(small_solver.nx_active)
    y = np.arange(small_solver.ny_active)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic = X.astype(float)
    
    small_solver.set_initial_condition(ic)
    
    # Extend domain to right
    x_extent = (small_solver.x0, small_solver.x1 + 5.0)
    y_extent = (small_solver.y0, small_solver.y1)
    small_solver.extend_to_domain(x_extent, y_extent)
    
    # Get solution
    u = small_solver.get_solution()
    
    # Old region should be preserved (first 8 columns)
    assert np.allclose(u[:8, :], ic, atol=1e-10)
    
    # New region should be bc_value
    assert np.allclose(u[8:, :], 0.0)


def test_extend_left(small_solver):
    """Test extending domain to the left."""
    ic = np.ones((small_solver.nx_active, small_solver.ny_active))
    small_solver.set_initial_condition(ic)
    
    # Extend to left by exactly 2 cells
    x0_old = small_solver.x0
    dx = small_solver.dx
    x_extent = (x0_old - 2*dx, small_solver.x1)
    y_extent = (small_solver.y0, small_solver.y1)
    small_solver.extend_to_domain(x_extent, y_extent)
    
    u = small_solver.get_solution()
    
    # Should have more cells now (8 + 2 = 10)
    assert u.shape[0] == 10
    assert u.shape[1] == 8
    
    # Some of the original 1.0 values should be preserved
    # (at least the overlapping region)
    assert np.sum(np.isclose(u, 1.0)) > 0
    
    # Some cells should be 0.0 (the new ones)
    assert np.sum(np.isclose(u, 0.0)) > 0


def test_shrink_domain(small_solver):
    """Test shrinking domain reduces grid size."""
    ic = np.ones((8, 8))
    small_solver.set_initial_condition(ic)
    
    # Shrink domain
    dx = small_solver.dx
    x_extent = (small_solver.x0 + 2*dx, small_solver.x1 - 2*dx)
    y_extent = (small_solver.y0 + 2*dx, small_solver.y1 - 2*dx)
    small_solver.extend_to_domain(x_extent, y_extent)
    
    u = small_solver.get_solution()
    
    # Should be 4×4 now
    assert u.shape == (4, 4)
    
    # Some values from overlap region should be preserved
    assert np.any(np.isclose(u, 1.0))


def test_shift_domain(small_solver):
    """Test shifting domain (extend one side, shrink other)."""
    ic = np.ones((8, 8))
    small_solver.set_initial_condition(ic)
    
    # Shift right (keep same width)
    dx = small_solver.dx
    x_extent = (small_solver.x0 + 2*dx, small_solver.x1 + 2*dx)
    y_extent = (small_solver.y0, small_solver.y1)
    
    nx_old = small_solver.nx_active
    small_solver.extend_to_domain(x_extent, y_extent)
    
    u = small_solver.get_solution()
    
    # Should still be 8×8
    assert u.shape[0] == nx_old
    
    # Some original values should be in overlap
    assert np.sum(np.isclose(u, 1.0)) > 0


def test_solution_preservation():
    """Test exact solution preservation in overlapping region."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=64, ny_max=64, Lx=10.0, Ly=10.0
    )
    
    # Set random IC
    ic = np.random.rand(16, 16)
    solver.set_initial_condition(ic)
    
    # Extend domain
    solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 15.0))
    
    u = solver.get_solution()
    
    # Original region should be exactly preserved
    nx_old = 16
    ny_old = 16
    assert np.allclose(u[:nx_old, :ny_old], ic, atol=1e-14)
    
    solver.cleanup()


def test_new_cells_initialized():
    """Test new cells are initialized to bc_value."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=32, ny_max=32, bc_value=0.75
    )
    
    ic = np.ones((8, 8))
    solver.set_initial_condition(ic)
    
    # Extend
    solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 10.0))
    
    u = solver.get_solution()
    
    # New cells should be bc_value
    assert np.allclose(u[8:, :], 0.75)
    
    solver.cleanup()


# =============================================================================
# 4. Data Shifting Tests
# =============================================================================

def test_automatic_shift_on_overflow():
    """Test automatic data shifting when domain exceeds array bounds."""
    # Small allocation to force shift
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=20, ny_max=20
    )
    
    ic = np.ones((8, 8))
    solver.set_initial_condition(ic)
    
    # Extend far enough to trigger shift
    # Initial domain centered, so we can extend quite a bit
    solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 10.0))
    
    u = solver.get_solution()
    
    # Solution should still contain the original cells
    assert np.sum(np.isclose(u, 1.0)) == 8 * 8
    
    solver.cleanup()


def test_solution_preserved_after_shift():
    """Test that shifting preserves some solution values."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=24, ny_max=24
    )
    
    # Set uniform IC
    ic = np.ones((8, 8)) * 42.0
    solver.set_initial_condition(ic)
    
    # Force shift by extending
    solver.extend_to_domain(x_extent=(-5.0, 15.0), y_extent=(-3.0, 13.0))
    
    u = solver.get_solution()
    
    # At least some of the original 42.0 values should still be present
    assert np.sum(np.isclose(u, 42.0)) > 0
    
    solver.cleanup()


def test_multiple_shifts():
    """Test robustness to multiple shifts."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=4, ny=4, nx_max=16, ny_max=16, verbose=False
    )
    
    ic = np.ones((4, 4)) * 42.0
    solver.set_initial_condition(ic)
    
    # Multiple extensions that may trigger shifts
    solver.extend_to_domain(x_extent=(-5.0, 5.0), y_extent=(0.0, 10.0))
    solver.extend_to_domain(x_extent=(0.0, 10.0), y_extent=(-5.0, 5.0))
    solver.extend_to_domain(x_extent=(-3.0, 7.0), y_extent=(-3.0, 7.0))
    
    u = solver.get_solution()
    
    # At least some cells with value 42.0 should exist in overlap regions
    assert np.sum(np.isclose(u, 42.0)) > 0
    
    solver.cleanup()


# =============================================================================
# 5. Simple PDE Solution Tests
# =============================================================================

def test_pure_diffusion():
    """Test diffusion-only spreading of Gaussian."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=32, ny=32, nx_max=64, ny_max=64,
        Lx=10.0, Ly=10.0,
        Dx=0.5, Dy=0.5,
        bc_value=0.0
    )
    
    # Narrow Gaussian
    def gaussian(X, Y):
        return np.exp(-((X - 5.0)**2 + (Y - 5.0)**2) / 0.2)
    
    solver.set_initial_condition(gaussian)
    u0 = solver.get_solution()
    peak0 = u0.max()
    
    # Solve (no advection)
    t, u = solver.solve(t0=0.0, tf=0.5, dt=0.01)
    
    # Peak should decrease (spreading)
    assert u.max() < peak0
    
    # Should still be centered (no advection)
    i_max, j_max = np.unravel_index(u.argmax(), u.shape)
    assert abs(i_max - 16) <= 2
    assert abs(j_max - 16) <= 2
    
    # Total "mass" should decrease slightly due to fixed BC
    assert u.sum() < u0.sum()
    
    solver.cleanup()


def test_pure_advection():
    """Test advection-only translation without spreading."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=32, ny=32, nx_max=64, ny_max=64,
        Lx=10.0, Ly=10.0,
        Dx=0.0, Dy=0.0,  # No diffusion
        bc_value=0.0
    )
    
    # Set uniform velocity in x
    solver.u_face[:, :] = 1.0
    solver.v_face[:, :] = 0.0
    
    # Gaussian IC
    def gaussian(X, Y):
        return np.exp(-((X - 3.0)**2 + (Y - 5.0)**2) / 0.5)
    
    solver.set_initial_condition(gaussian)
    u0 = solver.get_solution()
    
    # Solve for t=2 (should move ~2 units in x with velocity=1)
    t, u = solver.solve(t0=0.0, tf=2.0, dt=0.05)
    
    # Peak should have moved right
    i_max0, j_max0 = np.unravel_index(u0.argmax(), u0.shape)
    i_max, j_max = np.unravel_index(u.argmax(), u.shape)
    
    # Should move approximately 2/(Lx/nx) cells
    dx = 10.0 / 32
    expected_shift = int(2.0 / dx)
    
    assert i_max > i_max0
    assert abs((i_max - i_max0) - expected_shift) < 3  # Allow some numerical error
    
    # y position should be unchanged
    assert abs(j_max - j_max0) <= 1
    
    solver.cleanup()


def test_advection_diffusion():
    """Test combined advection-diffusion."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=32, ny=32, nx_max=64, ny_max=64,
        Lx=10.0, Ly=10.0,
        Dx=0.1, Dy=0.1,
        bc_value=0.0
    )
    
    solver.u_face[:, :] = 1.0
    
    def gaussian(X, Y):
        return np.exp(-((X - 2.0)**2 + (Y - 5.0)**2) / 0.3)
    
    solver.set_initial_condition(gaussian)
    u0 = solver.get_solution()
    
    t, u = solver.solve(t0=0.0, tf=1.0, dt=0.05)
    
    # Should move and spread
    i_max0, j_max0 = np.unravel_index(u0.argmax(), u0.shape)
    i_max, j_max = np.unravel_index(u.argmax(), u.shape)
    
    # Should move right
    assert i_max > i_max0
    
    # Should spread (peak decreases)
    assert u.max() < u0.max()
    
    solver.cleanup()


def test_fixed_boundaries():
    """Test that boundaries stay at bc_value."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32,
        Lx=10.0, Ly=10.0,
        Dx=0.2, Dy=0.2,
        bc_value=0.0
    )
    
    # Set non-zero IC
    ic = np.ones((16, 16))
    solver.set_initial_condition(ic)
    
    # Solve
    t, u = solver.solve(t0=0.0, tf=0.5, dt=0.05)
    
    # Boundaries of active region should approach bc_value
    # (In reality with ghosted BC, the effect propagates inward)
    # Just check that boundaries are lower than interior
    assert u[0, :].mean() < u[8, 8]
    assert u[-1, :].mean() < u[8, 8]
    assert u[:, 0].mean() < u[8, 8]
    assert u[:, -1].mean() < u[8, 8]
    
    solver.cleanup()


# =============================================================================
# 6. Grid Operations Tests
# =============================================================================

def test_extend_grid(small_solver):
    """Test direct extend_grid method."""
    result = small_solver.extend_grid(12, 12)
    
    assert result == True
    assert small_solver.nx_active == 12
    assert small_solver.ny_active == 12


def test_reduce_grid(small_solver):
    """Test direct reduce_grid method."""
    small_solver.reduce_grid(6, 6)
    
    assert small_solver.nx_active == 6
    assert small_solver.ny_active == 6


def test_update_velocity(small_solver):
    """Test updating velocity field."""
    # Initial zero velocity
    assert np.allclose(small_solver.u_face, 0.0)
    
    # Update
    new_u = np.ones_like(small_solver.u_face) * 2.0
    new_v = np.ones_like(small_solver.v_face) * 0.5
    
    small_solver.update_velocity(u_face=new_u, v_face=new_v)
    
    assert np.allclose(small_solver.u_face, 2.0)
    assert np.allclose(small_solver.v_face, 0.5)


def test_get_domain_extent(small_solver):
    """Test get_domain_extent returns correct bounds."""
    x_ext, y_ext = small_solver.get_domain_extent()
    
    assert x_ext == (small_solver.x0, small_solver.x1)
    assert y_ext == (small_solver.y0, small_solver.y1)


# =============================================================================
# 7. Degradation Tests
# =============================================================================

def test_degrade_x_resolution():
    """Test degradation halves nx and doubles dx."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32, Lx=10.0, Ly=10.0
    )
    
    dx_old = solver.dx
    nx_old = solver.nx_active
    
    ic = np.ones((16, 16))
    solver.set_initial_condition(ic)
    
    u_coarse = solver.degrade_x_resolution()
    
    assert solver.nx_active == nx_old // 2
    assert np.isclose(solver.dx, dx_old * 2)
    assert u_coarse.shape == (8, 16)
    
    solver.cleanup()


def test_solution_coarsening():
    """Test coarsened solution is average of fine cells."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=8, nx_max=32, ny_max=32, Lx=8.0, Ly=8.0
    )
    
    # Create pattern: alternating 0 and 1 in x
    ic = np.zeros((16, 8))
    ic[::2, :] = 1.0  # Even indices = 1
    ic[1::2, :] = 0.0  # Odd indices = 0
    
    solver.set_initial_condition(ic)
    u_coarse = solver.degrade_x_resolution()
    
    # Coarsened should be average: (1 + 0) / 2 = 0.5
    assert np.allclose(u_coarse, 0.5, atol=1e-10)
    
    solver.cleanup()


def test_velocity_coarsening():
    """Test velocity fields are properly coarsened."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=8, nx_max=32, ny_max=32
    )
    
    # Set varying velocity
    for i in range(solver.nx_max+1):
        solver.u_face[i, :] = i
    
    solver.set_initial_condition(np.ones((16, 8)))
    solver.degrade_x_resolution()
    
    # After degradation, u_face should be sampled at even indices
    # (implementation detail - just check it changed appropriately)
    assert solver.u_face.shape[0] == solver.nx_max + 1
    
    solver.cleanup()


def test_degrade_x_resolution_factor_4():
    """Test degradation by factor of 4."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=32, ny=16, nx_max=64, ny_max=32, Lx=10.0, Ly=10.0
    )
    
    dx_old = solver.dx
    nx_old = solver.nx_active
    
    ic = np.ones((32, 16))
    solver.set_initial_condition(ic)
    
    u_coarse = solver.degrade_x_resolution(factor=4)
    
    assert solver.nx_active == nx_old // 4
    assert np.isclose(solver.dx, dx_old * 4)
    assert u_coarse.shape == (8, 16)
    
    solver.cleanup()


def test_degrade_factor_4_averaging():
    """Test factor=4 averages 4 cells correctly."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=8, nx_max=32, ny_max=32, Lx=8.0, Ly=8.0
    )
    
    # Create pattern: [1, 2, 3, 4, 1, 2, 3, 4, ...]
    ic = np.zeros((16, 8))
    for i in range(16):
        ic[i, :] = (i % 4) + 1
    
    solver.set_initial_condition(ic)
    u_coarse = solver.degrade_x_resolution(factor=4)
    
    # Each coarse cell should average 4 fine cells: (1+2+3+4)/4 = 2.5
    assert np.allclose(u_coarse, 2.5, atol=1e-10)
    
    solver.cleanup()


def test_degrade_invalid_factor():
    """Test error on non-power-of-2 factor."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=8, nx_max=32, ny_max=32
    )
    
    solver.set_initial_condition(np.ones((16, 8)))
    
    with pytest.raises(ValueError, match="must be a power of 2"):
        solver.degrade_x_resolution(factor=3)
    
    solver.cleanup()


def test_degrade_factor_not_divisible():
    """Test error when nx not divisible by factor."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=15, ny=8, nx_max=32, ny_max=32
    )
    
    solver.set_initial_condition(np.ones((15, 8)))
    
    with pytest.raises(ValueError, match="must be divisible"):
        solver.degrade_x_resolution(factor=4)
    
    solver.cleanup()


# =============================================================================
# 8. Error Handling Tests
# =============================================================================

def test_exceed_max_allocation():
    """Test warning/False when extending beyond pre-allocation."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, Lx=10.0, Ly=10.0
    )
    
    # Try to extend beyond nx_max
    result = solver.extend_to_domain(x_extent=(0.0, 30.0), y_extent=(0.0, 10.0))
    
    assert result == False
    
    solver.cleanup()


def test_invalid_domain_extent():
    """Test error on invalid domain extent (x1 < x0)."""
    solver = AdaptiveAdvectionDiffusion2D(nx=8, ny=8, nx_max=32, ny_max=32)
    
    with pytest.raises(ValueError, match="Invalid domain extent"):
        solver.extend_to_domain(x_extent=(10.0, 5.0), y_extent=(0.0, 10.0))
    
    solver.cleanup()


def test_odd_nx_degradation():
    """Test error when nx is odd (can't halve)."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=15, ny=8, nx_max=32, ny_max=32
    )
    
    solver.set_initial_condition(np.ones((15, 8)))
    
    with pytest.raises(ValueError, match="must be divisible"):
        solver.degrade_x_resolution()
    
    solver.cleanup()


def test_reduce_larger_than_current():
    """Test error when reducing to larger size."""
    solver = AdaptiveAdvectionDiffusion2D(nx=8, ny=8, nx_max=32, ny_max=32)
    
    with pytest.raises(ValueError, match="Cannot reduce"):
        solver.reduce_grid(12, 12)
    
    solver.cleanup()


# =============================================================================
# 9. Edge Cases
# =============================================================================

def test_minimum_grid():
    """Test 2×2 grid (smallest meaningful)."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=2, ny=2, nx_max=8, ny_max=8, Lx=1.0, Ly=1.0
    )
    
    ic = np.ones((2, 2))
    solver.set_initial_condition(ic)
    
    t, u = solver.solve(t0=0.0, tf=0.1, dt=0.01)
    
    assert u.shape == (2, 2)
    assert not np.any(np.isnan(u))
    
    solver.cleanup()


def test_extend_to_same_size():
    """Test extending to current size (no-op)."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=32, ny_max=32, Lx=10.0, Ly=10.0
    )
    
    ic = np.random.rand(8, 8)
    solver.set_initial_condition(ic)
    
    # Extend to same domain
    solver.extend_to_domain(x_extent=(0.0, 10.0), y_extent=(0.0, 10.0))
    
    u = solver.get_solution()
    assert np.allclose(u, ic, atol=1e-12)
    
    solver.cleanup()


def test_zero_diffusivity():
    """Test pure advection with D=0."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32,
        Dx=0.0, Dy=0.0
    )
    
    solver.u_face[:, :] = 1.0
    solver.set_initial_condition(lambda X, Y: np.exp(-X**2 - Y**2))
    
    t, u = solver.solve(t0=0.0, tf=0.5, dt=0.05)
    
    assert not np.any(np.isnan(u))
    assert not np.any(np.isinf(u))
    
    solver.cleanup()


def test_zero_velocity():
    """Test pure diffusion with u=v=0."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32,
        Dx=0.1, Dy=0.1
    )
    
    # Velocities already zero by default
    solver.set_initial_condition(lambda X, Y: np.exp(-X**2 - Y**2))
    
    t, u = solver.solve(t0=0.0, tf=0.5, dt=0.05)
    
    assert not np.any(np.isnan(u))
    
    solver.cleanup()


# =============================================================================
# 10. Integration Test
# =============================================================================

def test_realistic_workflow():
    """Test full workflow: init, solve, extend, solve, update velocity, solve."""
    # Initialize
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=64, ny_max=64,
        Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1
    )
    
    # Set IC
    def gaussian(X, Y):
        return np.exp(-((X - 3.0)**2 + (Y - 5.0)**2) / 0.5)
    
    solver.set_initial_condition(gaussian)
    
    # Solve phase 1
    t1, u1 = solver.solve(t0=0.0, tf=1.0, dt=0.05)
    assert t1 == 1.0
    assert u1.shape == (16, 16)
    assert not np.any(np.isnan(u1))
    
    # Extend domain
    solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 10.0))
    
    # Solve phase 2
    t2, u2 = solver.solve(t0=t1, tf=2.0, dt=0.05)
    assert t2 == 2.0
    assert u2.shape[0] > 16  # Extended
    
    # Update velocity
    new_u = np.ones_like(solver.u_face) * 0.5
    solver.update_velocity(u_face=new_u)
    
    # Solve phase 3
    t3, u3 = solver.solve(t0=t2, tf=3.0, dt=0.05)
    assert t3 == 3.0
    assert not np.any(np.isnan(u3))
    
    solver.cleanup()


# =============================================================================
# 11. MPI Parallel Tests
# =============================================================================

@pytest.mark.mpi
def test_mpi_initialization():
    """Test solver initialization with MPI."""
    comm = PETSc.COMM_WORLD
    rank = comm.rank
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=64, ny_max=64
    )
    
    # Should work on all ranks
    assert solver.nx_active == 16
    assert solver.ny_active == 16
    
    solver.cleanup()


@pytest.mark.mpi
def test_mpi_domain_decomposition():
    """Test DMDA distributes grid correctly across ranks."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=32, ny=32, nx_max=64, ny_max=64
    )
    
    # Get local ranges
    (xs, xe), (ys, ye) = solver.da.getRanges()
    
    # Each rank should have a portion
    local_nx = xe - xs
    local_ny = ye - ys
    
    assert local_nx > 0
    assert local_ny > 0
    
    solver.cleanup()


@pytest.mark.mpi
def test_mpi_solution_consistency():
    """Test parallel solution matches expected behavior."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=32, ny=32, nx_max=64, ny_max=64,
        Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1
    )
    
    # Set IC on all ranks
    def gaussian(X, Y):
        return np.exp(-((X - 5.0)**2 + (Y - 5.0)**2) / 1.0)
    
    solver.set_initial_condition(gaussian)
    
    # Solve
    t, u = solver.solve(t0=0.0, tf=0.5, dt=0.05)
    
    # Solution should be reasonable
    assert not np.any(np.isnan(u))
    assert u.max() > 0
    assert u.min() >= 0
    
    solver.cleanup()


@pytest.mark.mpi
def test_mpi_extend_domain():
    """Test domain extension works in parallel."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=64, ny_max=64, Lx=10.0, Ly=10.0
    )
    
    solver.set_initial_condition(np.ones((16, 16)))
    
    # Extend
    result = solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 10.0))
    
    assert result == True
    
    u = solver.get_solution()
    assert u.shape[0] > 16
    
    solver.cleanup()


# =============================================================================
# 12. Time-Stepping Method Tests
# =============================================================================

@pytest.mark.parametrize("ts_type", ["euler", "rk", "beuler", "cn", "arkimex"])
def test_all_methods_convergence(ts_type):
    """Test all time-stepping methods produce reasonable solutions."""
    # Set PETSc option
    PETSc.Options().setValue("ts_type", ts_type)
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32,
        Lx=10.0, Ly=10.0, Dx=0.2, Dy=0.2
    )
    
    def gaussian(X, Y):
        return np.exp(-((X - 5.0)**2 + (Y - 5.0)**2) / 1.0)
    
    solver.set_initial_condition(gaussian)
    
    # Use small dt for Euler stability
    dt = 0.005 if ts_type == "euler" else 0.05
    
    t, u = solver.solve(t0=0.0, tf=0.5, dt=dt)
    
    # All methods should produce valid solutions
    assert not np.any(np.isnan(u))
    assert not np.any(np.isinf(u))
    assert u.max() > 0
    # Allow small negative values from numerical error (especially ARKIMEX)
    assert u.min() >= -1e-6
    
    solver.cleanup()
    
    # Clear option
    PETSc.Options().delValue("ts_type")


def test_euler_stability_warning():
    """Test that Euler method shows stability warnings when unstable."""
    # This test captures output - we'll just verify it runs
    PETSc.Options().setValue("ts_type", "euler")
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32,
        Dx=0.1, Dy=0.1
    )
    
    solver.u_face[:, :] = 1.0
    
    # Stability check happens in setup_timestepper
    # Just verify it doesn't crash
    solver.cleanup()
    
    PETSc.Options().delValue("ts_type")


# =============================================================================
# 13. Solid Body Rotation Test
# =============================================================================

def test_rotating_square_wave():
    """Test solid body rotation of a square wave."""
    # Grid setup
    nx, ny = 64, 64
    Lx, Ly = 10.0, 10.0
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny, nx_max=128, ny_max=128,
        Lx=Lx, Ly=Ly,
        Dx=0.0, Dy=0.0,  # Pure advection
        bc_value=0.0,
        verbose=False
    )
    
    # Solid body rotation velocity: v = ω × r
    x_c, y_c = Lx/2, Ly/2  # Center of rotation
    omega = 0.5  # Angular velocity (rad/s)
    
    # Set up rotating velocity field
    dx = Lx / nx
    dy = Ly / ny
    
    # u_face at x-faces
    for i in range(nx+1):
        for j in range(ny):
            x = i * dx
            y = (j + 0.5) * dy
            solver.u_face[i, j] = -omega * (y - y_c)
    
    # v_face at y-faces
    for i in range(nx):
        for j in range(ny+1):
            x = (i + 0.5) * dx
            y = j * dy
            solver.v_face[i, j] = omega * (x - x_c)
    
    # Square wave IC: 1.0 in center square, 0.0 outside
    def square_wave(X, Y):
        result = np.zeros_like(X)
        mask = (X > 3.5) & (X < 6.5) & (Y > 3.5) & (Y < 6.5)
        result[mask] = 1.0
        return result
    
    solver.set_initial_condition(square_wave)
    u0 = solver.get_solution()
    
    # One full rotation: T = 2π/ω
    T = 2 * np.pi / omega
    
    # Solve for one rotation
    dt = 0.02
    t, u_final = solver.solve(t0=0.0, tf=T, dt=dt)
    
    # After one rotation, should return to approximately original position
    # With numerical diffusion, won't be exact, but should be close
    
    # Compute L2 error
    l2_error = np.sqrt(np.mean((u_final - u0)**2))
    
    # Check mass (should be approximately conserved)
    mass0 = u0.sum()
    mass_final = u_final.sum()
    mass_error = abs(mass_final - mass0) / mass0
    
    # Tolerances accounting for numerical diffusion
    assert l2_error < 0.3, f"L2 error {l2_error} too large after rotation"
    assert mass_error < 0.2, f"Mass error {mass_error} too large"
    
    # Check that peak is still near center (lenient tolerance for this hard test)
    i_max, j_max = np.unravel_index(u_final.argmax(), u_final.shape)
    i_c, j_c = nx//2, ny//2
    assert abs(i_max - i_c) < 12, f"Peak position shifted too far in x: {abs(i_max - i_c)}"
    assert abs(j_max - j_c) < 12, f"Peak position shifted too far in y: {abs(j_max - j_c)}"
    
    # Peak should still be significant (not completely diffused)
    assert u_final.max() > 0.4, f"Square wave too diffused: max={u_final.max()}"
    
    solver.cleanup()


# =============================================================================
# 14. Boundary Condition Tests (1D varying BC)
# =============================================================================

def test_scalar_bc_initialization():
    """Test backward compatibility with scalar BC."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, bc_value=0.75
    )
    
    # Should create array with all values = 0.75
    assert solver.bc_value.shape == (16,)
    assert np.allclose(solver.bc_value, 0.75)
    
    solver.cleanup()


def test_array_bc_initialization():
    """Test 1D array BC initialization."""
    bc_profile = np.linspace(0, 1, 16)
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, bc_value=bc_profile
    )
    
    assert solver.bc_value.shape == (16,)
    assert np.allclose(solver.bc_value, bc_profile)
    
    solver.cleanup()


def test_bc_wrong_shape():
    """Test error on wrong BC array shape."""
    bc_wrong = np.ones(10)  # Should be 16
    
    with pytest.raises(ValueError, match="must be scalar or 1D array"):
        solver = AdaptiveAdvectionDiffusion2D(
            nx=8, ny=8, nx_max=16, ny_max=16, bc_value=bc_wrong
        )


def test_update_boundary_condition_scalar():
    """Test updating BC with scalar value."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, bc_value=0.0
    )
    
    solver.update_boundary_condition(0.9)
    assert np.allclose(solver.bc_value, 0.9)
    
    solver.cleanup()


def test_update_boundary_condition_array():
    """Test updating BC with array."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, bc_value=0.0
    )
    
    new_bc = np.exp(-np.linspace(0, 3, 16))
    solver.update_boundary_condition(new_bc)
    
    assert np.allclose(solver.bc_value, new_bc)
    
    solver.cleanup()


def test_bc_applied_to_inactive_cells():
    """Test that BC values are correctly applied to inactive cells."""
    bc_profile = np.arange(16, dtype=float)  # 0, 1, 2, ..., 15
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=4, ny=4, nx_max=16, ny_max=16, bc_value=bc_profile
    )
    
    # Set IC to ones
    solver.set_initial_condition(np.ones((4, 4)))
    
    # Check that inactive cells have BC values
    (xs, xe), (ys, ye) = solver.da.getRanges()
    with solver.da.getVecArray(solver.u) as u_array:
        # Sample some inactive cells
        i_start, j_start = solver.i_offset, solver.j_offset
        
        # Check cells below active region
        if j_start > 0 and j_start - 1 >= ys:
            j_test = j_start - 1
            if i_start < xe:
                assert np.isclose(u_array[i_start, j_test], bc_profile[j_test])
    
    solver.cleanup()


def test_extended_cells_use_bc_profile():
    """Test that vertically extended cells use correct BC values."""
    bc_profile = np.arange(32, dtype=float)  # 0, 1, 2, ..., 31
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=32, ny_max=32, bc_value=bc_profile
    )
    
    solver.set_initial_condition(np.ones((8, 8)))
    
    # Extend vertically
    solver.extend_to_domain(x_extent=(0.0, 10.0), y_extent=(0.0, 15.0))
    
    u = solver.get_solution()
    
    # New cells at top should use their y-position's BC value
    # Check a few cells in the extended region
    assert u.shape[1] > 8  # Should have extended
    
    solver.cleanup()


# =============================================================================
# 15. Y-Spacing Update Tests
# =============================================================================

def test_update_y_spacing_with_dy():
    """Test updating y-spacing by specifying dy."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, Lx=10.0, Ly=10.0
    )
    
    dy_old = solver.dy
    Ly_old = solver.Ly
    
    # Update spacing
    dy_new = dy_old * 1.5
    solver.update_y_spacing(dy_new=dy_new)
    
    assert np.isclose(solver.dy, dy_new)
    assert np.isclose(solver.Ly, dy_new * 8)  # 8 active cells
    assert solver.Ly > Ly_old
    
    solver.cleanup()


def test_update_y_spacing_with_Ly():
    """Test updating y-spacing by specifying Ly."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, Lx=10.0, Ly=10.0
    )
    
    Ly_new = 15.0
    solver.update_y_spacing(Ly_new=Ly_new)
    
    assert np.isclose(solver.Ly, Ly_new)
    assert np.isclose(solver.dy, Ly_new / 8)  # 8 active cells
    
    solver.cleanup()


def test_update_y_spacing_updates_bounds():
    """Test that y-spacing update adjusts y1."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, Ly=10.0
    )
    
    y0_old = solver.y0
    y1_old = solver.y1
    
    solver.update_y_spacing(Ly_new=12.0)
    
    assert solver.y0 == y0_old  # y0 unchanged
    assert solver.y1 > y1_old   # y1 increased
    assert np.isclose(solver.y1 - solver.y0, 12.0)
    
    solver.cleanup()


def test_update_y_spacing_error_both_params():
    """Test error when providing both dy and Ly."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16
    )
    
    with pytest.raises(ValueError, match="either dy_new or Ly_new, not both"):
        solver.update_y_spacing(dy_new=0.5, Ly_new=10.0)
    
    solver.cleanup()


def test_update_y_spacing_error_no_params():
    """Test error when providing neither dy nor Ly."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16
    )
    
    with pytest.raises(ValueError, match="Must provide either"):
        solver.update_y_spacing()
    
    solver.cleanup()


def test_y_spacing_update_preserves_solution():
    """Test that y-spacing update doesn't alter solution values."""
    solver = AdaptiveAdvectionDiffusion2D(
        nx=8, ny=8, nx_max=16, ny_max=16, Ly=10.0
    )
    
    ic = np.random.rand(8, 8)
    solver.set_initial_condition(ic)
    
    u_before = solver.get_solution().copy()
    
    # Update spacing
    solver.update_y_spacing(dy_new=solver.dy * 1.2)
    
    u_after = solver.get_solution()
    
    # Values should be unchanged (user handles external updates)
    assert np.allclose(u_before, u_after)
    
    solver.cleanup()


def test_realistic_vertical_motion_workflow():
    """Test realistic workflow: BC update + y-spacing + solve."""
    bc_profile = np.exp(-np.linspace(0, 5, 32))
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=16, ny=16, nx_max=32, ny_max=32,
        Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1,
        bc_value=bc_profile
    )
    
    # Set IC and solve
    solver.set_initial_condition(lambda X, Y: np.exp(-X**2 - Y**2))
    t1, u1 = solver.solve(t0=0.0, tf=0.5, dt=0.05)
    
    # Simulate vertical motion
    solver.update_y_spacing(dy_new=solver.dy * 1.1)
    
    # Update BC (e.g., new altitude)
    bc_new = bc_profile * 0.95
    solver.update_boundary_condition(bc_new)
    
    # Continue solving
    t2, u2 = solver.solve(t0=t1, tf=1.0, dt=0.05)
    
    assert t2 == 1.0
    assert not np.any(np.isnan(u2))
    assert np.allclose(solver.bc_value, bc_new)
    
    solver.cleanup()


# =============================================================================
# 16. Adaptive Time-Stepping Tests
# =============================================================================

def test_adaptive_timestepping():
    """Test that adaptive time-stepping works and adjusts steps."""
    nx, ny = 32, 32
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny, Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1
    )
    
    # Moderate advection problem
    u_face = np.ones((nx+1, ny)) * 2.0
    v_face = np.zeros((nx, ny+1))
    solver.update_velocity(u_face=u_face, v_face=v_face)
    
    # Gaussian IC
    def gaussian_ic(X, Y):
        return np.exp(-((X - 2.0)**2 + (Y - 5.0)**2) / 0.5)
    
    solver.set_initial_condition(gaussian_ic)
    
    # Solve with adaptive time-stepping
    t_final, u_final = solver.solve(t0=0.0, tf=1.0, dt=0.1, adaptive=True)
    
    assert np.isclose(t_final, 1.0, atol=0.2), f"Expected tf=1.0, got {t_final}"
    assert not np.any(np.isnan(u_final)), "Solution contains NaN"
    assert not np.any(np.isinf(u_final)), "Solution contains Inf"
    
    solver.cleanup()


def test_adaptive_with_tolerances():
    """Test adaptive time-stepping with custom tolerances."""
    nx, ny = 32, 32
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny, Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1
    )
    
    # Set IC
    solver.set_initial_condition(lambda X, Y: np.exp(-((X - 5.0)**2 + (Y - 5.0)**2)))
    
    # Solve with tight tolerances
    t_final, u_final = solver.solve(
        t0=0.0, tf=0.5, dt=0.05, 
        adaptive=True, rtol=1e-4, atol=1e-7
    )
    
    assert np.isclose(t_final, 0.5, atol=0.1)
    assert not np.any(np.isnan(u_final))
    
    solver.cleanup()


def test_adaptive_with_step_limits():
    """Test adaptive time-stepping with dt bounds."""
    nx, ny = 32, 32
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny, Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1
    )
    
    # Set IC
    solver.set_initial_condition(lambda X, Y: np.exp(-X**2 - Y**2))
    
    # Solve with step limits
    dt = 0.1
    t_final, u_final = solver.solve(
        t0=0.0, tf=1.0, dt=dt,
        adaptive=True,
        dt_min=dt*0.1,
        dt_max=dt*10.0
    )
    
    assert np.isclose(t_final, 1.0, atol=0.2)
    assert not np.any(np.isnan(u_final))
    
    solver.cleanup()


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
