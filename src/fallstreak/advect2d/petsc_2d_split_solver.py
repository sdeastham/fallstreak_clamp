#!/usr/bin/env python3
"""
Operator-Split 2D Advection-Diffusion Solver with Adaptive Grid
================================================================

Solves: du/dt = -u*du/dx - v*du/dy + Dx*d²u/dx² + Dy*d²u/dy²

Using operator splitting:
  Step 1: Solve advection explicitly (upwind scheme, CFL-limited)
  Step 2: Solve diffusion implicitly (unconditionally stable)

Features:
- Operator splitting for advection-dominated flows
- Fixed boundary conditions (Dirichlet)
- Dynamic grid extension/reduction via masking
- Face-centered non-uniform velocities
- Anisotropic diffusion
- Semi-Lagrangian advection ready (future)
"""

import numpy as np
from petsc4py import PETSc
import sys
import time
from numba import jit


@jit(nopython=True, cache=False)
def _compute_gradients(u_in, i, j, nx_max, ny_max, dx, dy):
    """Compute limited gradients for linear reconstruction."""
    # Central differences with van Leer limiting for monotonicity
    grad_x = 0.0
    grad_y = 0.0
    
    if i > 0 and i < nx_max - 1:
        # Central difference
        grad_c = (u_in[i+1, j] - u_in[i-1, j]) / (2.0 * dx)
        # Forward/backward differences
        grad_f = (u_in[i+1, j] - u_in[i, j]) / dx
        grad_b = (u_in[i, j] - u_in[i-1, j]) / dx
        # Van Leer limiter: if signs differ, set to zero; else use harmonic mean
        if grad_f * grad_b > 0:
            grad_x = 2.0 * grad_f * grad_b / (grad_f + grad_b)
        else:
            grad_x = 0.0
    
    if j > 0 and j < ny_max - 1:
        grad_c = (u_in[i, j+1] - u_in[i, j-1]) / (2.0 * dy)
        grad_f = (u_in[i, j+1] - u_in[i, j]) / dy
        grad_b = (u_in[i, j] - u_in[i, j-1]) / dy
        if grad_f * grad_b > 0:
            grad_y = 2.0 * grad_f * grad_b / (grad_f + grad_b)
        else:
            grad_y = 0.0
    
    return grad_x, grad_y


@jit(nopython=True, cache=False)
def _integrate_linear_overlap(u_center, grad_x, grad_y, dx, dy,
                              x_overlap_min, x_overlap_max,
                              y_overlap_min, y_overlap_max,
                              x_cell_center, y_cell_center):
    """
    Integrate linear reconstruction over overlap region.
    u(x,y) = u_center + grad_x*(x-x_center) + grad_y*(y-y_center)
    """
    # Area of overlap
    Lx = x_overlap_max - x_overlap_min
    Ly = y_overlap_max - y_overlap_min
    area = Lx * Ly
    
    if area <= 0:
        return 0.0
    
    # Centroid of overlap region
    x_centroid = 0.5 * (x_overlap_min + x_overlap_max)
    y_centroid = 0.5 * (y_overlap_min + y_overlap_max)
    
    # Value at centroid (linear approximation)
    u_at_centroid = u_center + grad_x * (x_centroid - x_cell_center) + grad_y * (y_centroid - y_cell_center)
    
    # Integrated mass (value * area)
    return u_at_centroid * area


@jit(nopython=True, cache=False)
def _advect_semilag_kernel(u_in, u_out, u_face, v_face, active_mask,
                           i_start, i_end, j_start, j_end,
                           nx_max, ny_max, dx, dy, dt):
    """
    Numba-compiled conservative semi-Lagrangian advection kernel.
    Piecewise constant (0th order) for guaranteed mass conservation.
    """
    for i in range(i_start, i_end):
        for j in range(j_start, j_end):
            # Skip inactive or boundary cells
            if not active_mask[i, j]:
                continue
            if i == i_start or i == i_end-1 or j == j_start or j == j_end-1:
                continue
            
            # Cell center velocity (face-averaged)
            u_vel = 0.5 * (u_face[i, j] + u_face[i+1, j])
            v_vel = 0.5 * (v_face[i, j] + v_face[i, j+1])
            
            # Departure point (where this cell's center was at t-dt)
            x_departure = -u_vel * dt
            y_departure = -v_vel * dt
            
            # Departure region edges (in local cell coordinates)
            x_dep_min = x_departure - 0.5 * dx
            x_dep_max = x_departure + 0.5 * dx
            y_dep_min = y_departure - 0.5 * dy
            y_dep_max = y_departure + 0.5 * dy
            
            # Find range of upstream cells that overlap with departure region
            i_dep_min = int(np.floor(x_dep_min / dx))
            i_dep_max = int(np.ceil(x_dep_max / dx))
            j_dep_min = int(np.floor(y_dep_min / dy))
            j_dep_max = int(np.ceil(y_dep_max / dy))
            
            # Accumulate mass-weighted sum from overlapping upstream cells
            mass_sum = 0.0
            area_sum = 0.0
            
            for i_up in range(max(0, i + i_dep_min), min(nx_max, i + i_dep_max + 1)):
                for j_up in range(max(0, j + j_dep_min), min(ny_max, j + j_dep_max + 1)):
                    # Upstream cell edges in local coordinates
                    i_rel = i_up - i
                    j_rel = j_up - j
                    x_up_min = i_rel * dx - 0.5 * dx
                    x_up_max = i_rel * dx + 0.5 * dx
                    y_up_min = j_rel * dy - 0.5 * dy
                    y_up_max = j_rel * dy + 0.5 * dy
                    
                    # Compute overlap between departure region and upstream cell
                    x_overlap_min = max(x_dep_min, x_up_min)
                    x_overlap_max = min(x_dep_max, x_up_max)
                    y_overlap_min = max(y_dep_min, y_up_min)
                    y_overlap_max = min(y_dep_max, y_up_max)
                    
                    if x_overlap_max > x_overlap_min and y_overlap_max > y_overlap_min:
                        # Overlap area (piecewise constant: u_in value * overlap area)
                        overlap_area = (x_overlap_max - x_overlap_min) * (y_overlap_max - y_overlap_min)
                        
                        # Add weighted contribution
                        mass_sum += u_in[i_up, j_up] * overlap_area
                        area_sum += overlap_area
            
            # Conservative update
            if area_sum > 0:
                u_out[i, j] = mass_sum / area_sum


class SplitAdvectionDiffusion2D:
    """
    Operator-split 2D advection-diffusion solver with adaptive grid.
    
    Uses Strang splitting for second-order accuracy:
    u^{n+1} = D(dt/2) * A(dt) * D(dt/2) * u^n
    where A = advection operator, D = diffusion operator
    
    Parameters
    ----------
    nx, ny : int
        Active grid points (can be extended)
    nx_max, ny_max : int
        Maximum allocated grid size (for pre-allocation strategy)
    Lx, Ly : float
        Physical domain size
    Dx, Dy : float
        Diffusivity coefficients
    u_face : ndarray, optional
        x-velocity on faces, shape (nx_max+1, ny_max)
    v_face : ndarray, optional
        y-velocity on faces, shape (nx_max, ny_max+1)
    bc_value : float or ndarray, optional
        Fixed boundary condition value. Can be:
        - scalar: same BC for all boundaries (default 0.0)
        - 1D array of length ny_max: BC varying along y-axis
    verbose : bool, optional
        Print informational messages (default False)
    x0, y0 : float, optional
        Physical coordinates of domain origin (default 0.0, 0.0)
    cfl_advection : float, optional
        CFL number for advection substeps (default 0.9)
    advection_method : str, optional
        Advection scheme to use. Options:
        - 'semilag': Conservative semi-Lagrangian (default, no CFL limit)
        - 'upwind': First-order upwind (CFL-limited, for comparison)
    y_edges : ndarray, optional
        Y-coordinates of cell edges for non-uniform vertical grid.
        If provided, should have shape (ny_active+1,) and Ly will be ignored.
        If not provided, uniform spacing dy=Ly/ny is used.
    """
    
    def __init__(self, nx, ny, nx_max=None, ny_max=None,
                 Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1,
                 u_face=None, v_face=None, bc_value=0.0, verbose=False,
                 x0=0.0, y0=0.0, cfl_advection=0.9, advection_method='semilag',
                 y_edges=None):
        
        # Grid parameters
        self.nx_active = nx
        self.ny_active = ny
        self.nx_max = nx_max if nx_max else nx
        self.ny_max = ny_max if ny_max else ny
        self.verbose = verbose
        
        if self.nx_active > self.nx_max or self.ny_active > self.ny_max:
            raise ValueError("Active grid cannot exceed maximum grid")
        
        self.Lx = Lx
        self.Dx = Dx
        self.Dy = Dy
        self.cfl_advection = cfl_advection
        
        # Advection method selection
        if advection_method not in ('semilag', 'upwind'):
            raise ValueError(f"advection_method must be 'semilag' or 'upwind', got '{advection_method}'")
        self.advection_method = advection_method
        
        # Handle non-uniform vertical grid
        if y_edges is not None:
            y_edges = np.asarray(y_edges, dtype=float)
            if y_edges.shape != (self.ny_active + 1,):
                raise ValueError(f"y_edges must have shape ({self.ny_active + 1},), got {y_edges.shape}")
            self.y_edge_positions = y_edges.copy()
            self.Ly = y_edges[-1] - y_edges[0]
        else:
            # Uniform grid
            self.Ly = Ly
            self.y_edge_positions = None  # Will be computed in _update_grid_spacing
        
        # Performance timing
        self.time_advection = 0.0
        self.time_diffusion = 0.0
        self.time_total = 0.0
        self.n_solve_calls = 0
        
        # Boundary condition (1D array varying in y)
        if np.isscalar(bc_value):
            self.bc_value = np.full(self.ny_max, bc_value, dtype=float)
        else:
            bc_value = np.asarray(bc_value, dtype=float)
            if bc_value.shape != (self.ny_max,):
                raise ValueError(f"bc_value must be scalar or 1D array of length ny_max={self.ny_max}")
            self.bc_value = bc_value.copy()
        
        # Domain extent tracking (physical coordinates)
        self.x0 = x0
        self.y0 = y0
        self.x1 = x0 + Lx
        self.y1 = y0 + Ly
        
        # Grid offset
        # x-direction: centered (motion is typically horizontal)
        self.i_offset = (self.nx_max - self.nx_active) // 2
        # y-direction: positioned high to allow for downward motion
        # Lower buffer is 10x larger than upper buffer (10:1 ratio)
        # j_offset = lower_buffer = (ny_max - ny_active) * 10/11
        self.j_offset = (self.ny_max - self.ny_active) * 10 // 11
        
        # Grid spacing
        self._update_grid_spacing()
        
        # Active cell mask
        self.active_mask = np.zeros((self.nx_max, self.ny_max), dtype=bool)
        self.active_mask[self.i_offset:self.i_offset+self.nx_active, 
                        self.j_offset:self.j_offset+self.ny_active] = True
        
        # Velocity fields (allocated at max size)
        if u_face is None:
            self.u_face = np.zeros((self.nx_max+1, self.ny_max))
        else:
            assert u_face.shape == (self.nx_max+1, self.ny_max)
            self.u_face = u_face.copy()
            
        if v_face is None:
            self.v_face = np.zeros((self.nx_max, self.ny_max+1))
        else:
            assert v_face.shape == (self.nx_max, self.ny_max+1)
            self.v_face = v_face.copy()
        
        # PETSc structures (for diffusion solver only)
        self._setup_petsc()
        
        # Track whether initial condition has been set
        self._initial_condition_set = False
        
        # Track boundary fluxes for mass conservation
        self.last_boundary_flux = 0.0
        
    def _update_grid_spacing(self):
        """Update dx, dy, dy_vec based on active region."""
        self.dx = self.Lx / self.nx_active
        
        if self.y_edge_positions is not None:
            # Non-uniform grid: compute dy_vec from edges
            self.dy_vec = np.diff(self.y_edge_positions)
            self.dy = self.dy_vec[0]  # For backward compatibility
        else:
            # Uniform grid: create uniform y_edge_positions and dy_vec
            self.dy = self.Ly / self.ny_active
            self.dy_vec = np.full(self.ny_active, self.dy)
            self.y_edge_positions = self.y0 + np.arange(self.ny_active + 1) * self.dy
        
    def _setup_petsc(self):
        """Initialize PETSc structures for implicit diffusion solver."""
        # Create DMDA
        self.da = PETSc.DMDA().create(
            dim=2,
            sizes=[self.nx_max, self.ny_max],
            stencil_width=1,
            stencil_type='star',
            boundary_type=('ghosted', 'ghosted'),
            comm=PETSc.COMM_WORLD
        )
        
        # Vectors for diffusion
        self.u_diff = self.da.createGlobalVec()
        self.u_diff_local = self.da.createLocalVec()
        
        # Time-stepper for diffusion (implicit Backward Euler)
        self.ts_diff = PETSc.TS().create(comm=PETSc.COMM_WORLD)
        self.ts_diff.setProblemType(PETSc.TS.ProblemType.LINEAR)
        self.ts_diff.setDM(self.da)
        self.ts_diff.setType(PETSc.TS.Type.BEULER)  # Backward Euler for diffusion
        self.ts_diff.setIFunction(self.diffusion_ifunction)
        self.ts_diff.setIJacobian(self.diffusion_ijacobian)
        
        # Tight tolerances for diffusion (cheap since implicit)
        self.ts_diff.setTolerances(rtol=1e-6, atol=1e-8)
        self.ts_diff.setMaxSteps(1)  # Single step per call
        self.ts_diff.setFromOptions()
        
    def _cleanup_petsc(self):
        """Destroy PETSc objects."""
        self.u_diff.destroy()
        self.u_diff_local.destroy()
        self.ts_diff.destroy()
        self.da.destroy()
    
    def reinitialize_with_larger_domain(self, nx_max_new, ny_max_new):
        """
        Reinitialize solver with larger maximum domain, preserving current state.
        
        This completely rebuilds the PETSc structures with new maximum sizes,
        copying the current solution to the new arrays. The active domain size
        (nx_active, ny_active) remains unchanged and is recentered within the
        new larger allocated array.
        
        Parameters
        ----------
        nx_max_new : int
            New maximum grid size in x-direction
        ny_max_new : int
            New maximum grid size in y-direction
            
        Returns
        -------
        bool
            True if successful
            
        Notes
        -----
        The active region is positioned to allow for typical downward motion:
        - x-direction: centered, i_offset = (nx_max_new - nx_active) // 2
        - y-direction: positioned high with 10:1 lower-to-upper buffer ratio
          j_offset = (ny_max_new - ny_active) * 10 // 11
        This provides more room for downward extension than upward.
        """
        if nx_max_new <= self.nx_max and ny_max_new <= self.ny_max:
            # No need to reinitialize
            return True
        
        if self.verbose:
            print(f"Reinitializing solver: ({self.nx_max}, {self.ny_max}) → ({nx_max_new}, {ny_max_new})")
            print(f"  Current active domain: ({self.nx_active}, {self.ny_active})")
            print(f"  Current offsets: ({self.i_offset}, {self.j_offset})")
        
        # Save current state
        u_arr_old = self.da.getVecArray(self.u_diff)
        u_old = u_arr_old[:, :].copy()
        old_nx_max = self.nx_max
        old_ny_max = self.ny_max
        old_i_offset = self.i_offset
        old_j_offset = self.j_offset
        old_active_mask = self.active_mask.copy()
        old_u_face = self.u_face.copy()
        old_v_face = self.v_face.copy()
        old_bc_value = self.bc_value.copy()
        
        # Destroy old PETSc structures
        self._cleanup_petsc()
        
        # Update maximum sizes
        self.nx_max = nx_max_new
        self.ny_max = ny_max_new
        
        # Calculate new offsets to position the active domain in the new array
        # x-direction: centered (motion is typically horizontal)
        # y-direction: positioned high to allow for downward motion (10:1 lower to upper buffer)
        self.i_offset = (nx_max_new - self.nx_active) // 2
        self.j_offset = (ny_max_new - self.ny_active) * 10 // 11
        
        if self.verbose:
            print(f"  New offsets: ({self.i_offset}, {self.j_offset})")
        
        # Expand BC array, extracting values corresponding to the active region
        # The BC array is indexed by j (ny direction)
        bc_value_new = np.zeros(ny_max_new)
        # Copy BC values from the old active region
        j_start_old = old_j_offset
        j_end_old = old_j_offset + self.ny_active
        j_start_new = self.j_offset
        j_end_new = self.j_offset + self.ny_active
        bc_value_new[j_start_new:j_end_new] = old_bc_value[j_start_old:j_end_old]
        # Fill cells below and above active region
        bc_value_new[:j_start_new] = old_bc_value[j_start_old]  # Extend with first value
        bc_value_new[j_end_new:] = old_bc_value[j_end_old - 1]  # Extend with last value
        self.bc_value = bc_value_new
        
        # Expand velocity arrays, placing old data at new offset positions
        i_start_old = old_i_offset
        i_end_old = old_i_offset + self.nx_active
        i_start_new = self.i_offset
        i_end_new = self.i_offset + self.nx_active
        
        u_face_new = np.zeros((nx_max_new + 1, ny_max_new))
        # Note: u_face has nx_max+1 entries in x-direction (face-centered)
        u_face_new[i_start_new:i_end_new+1, j_start_new:j_end_new] = \
            old_u_face[i_start_old:i_end_old+1, j_start_old:j_end_old]
        self.u_face = u_face_new
        
        v_face_new = np.zeros((nx_max_new, ny_max_new + 1))
        # Note: v_face has ny_max+1 entries in y-direction (face-centered)
        v_face_new[i_start_new:i_end_new, j_start_new:j_end_new+1] = \
            old_v_face[i_start_old:i_end_old, j_start_old:j_end_old+1]
        self.v_face = v_face_new
        
        # Expand active mask, placing old mask at new offset position
        active_mask_new = np.zeros((nx_max_new, ny_max_new), dtype=bool)
        active_mask_new[i_start_new:i_end_new, j_start_new:j_end_new] = \
            old_active_mask[i_start_old:i_end_old, j_start_old:j_end_old]
        self.active_mask = active_mask_new
        
        # Reinitialize PETSc structures
        self._setup_petsc()
        
        # Copy old solution to new array at new offset position
        u_arr_new = self.da.getVecArray(self.u_diff)
        u_arr_new[:, :] = self.bc_value[None, :]  # Initialize all cells with BC
        u_arr_new[i_start_new:i_end_new, j_start_new:j_end_new] = \
            u_old[i_start_old:i_end_old, j_start_old:j_end_old]
        self.u_diff.assemble()
        
        # Reset initialization flag since we've reinitialized the grid
        self._initial_condition_set = False
        
        if self.verbose:
            print(f"  Solver reinitialized successfully")
        
        return True
    
    # =========================================================================
    # Grid coordinate properties
    # =========================================================================
    
    @property
    def x_centers(self):
        """X-coordinates of cell centers in active domain."""
        return self.x0 + (np.arange(self.nx_active) + 0.5) * self.dx
    
    @property
    def y_centers(self):
        """Y-coordinates of cell centers in active domain."""
        return self.y0 + (np.arange(self.ny_active) + 0.5) * self.dy
    
    @property
    def x_edges(self):
        """X-coordinates of cell edges in active domain."""
        return self.x0 + np.arange(self.nx_active + 1) * self.dx
    
    @property
    def y_edges(self):
        """Y-coordinates of cell edges in active domain."""
        return self.y0 + np.arange(self.ny_active + 1) * self.dy
    
    @property
    def x_centers_full(self):
        """X-coordinates of ALL cell centers (including inactive)."""
        return self.x0 + (np.arange(self.nx_max) - self.i_offset + 0.5) * self.dx
    
    @property
    def y_centers_full(self):
        """Y-coordinates of ALL cell centers (including inactive)."""
        # For full domain, we need to extrapolate beyond active region using uniform spacing
        y_full = np.zeros(self.ny_max)
        j_start = self.j_offset
        j_end = self.j_offset + self.ny_active
        
        # Active region: use actual centers
        y_full[j_start:j_end] = self.y_centers
        
        # Below active region: extrapolate down with uniform spacing = dy_vec[0]
        if j_start > 0:
            dy_bottom = self.dy_vec[0]
            y_bottom_edge = self.y_edge_positions[0]
            for j in range(j_start - 1, -1, -1):
                y_full[j] = y_bottom_edge - (j_start - j - 0.5) * dy_bottom
        
        # Above active region: extrapolate up with uniform spacing = dy_vec[-1]
        if j_end < self.ny_max:
            dy_top = self.dy_vec[-1]
            y_top_edge = self.y_edge_positions[-1]
            for j in range(j_end, self.ny_max):
                y_full[j] = y_top_edge + (j - j_end + 0.5) * dy_top
        
        return y_full
    
    # =========================================================================
    # Solution management
    # =========================================================================
    
    def set_initial_condition(self, u0):
        """
        Set initial condition.
        
        Parameters
        ----------
        u0 : ndarray
            Initial field, shape (nx_active, ny_active)
        """
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (self.nx_active, self.ny_active):
            raise ValueError(f"u0 shape {u0.shape} doesn't match active grid ({self.nx_active}, {self.ny_active})")
        
        # Store in PETSc vector (full grid with BCs)
        u_arr = self.da.getVecArray(self.u_diff)
        
        # On first call, initialize ALL cells to bc_value
        # On subsequent calls, only update the active region to preserve mass
        if not self._initial_condition_set:
            u_arr[:, :] = self.bc_value[None, :]
            self._initial_condition_set = True
        
        # Set active region to new values
        i_start = self.i_offset
        j_start = self.j_offset
        u_arr[i_start:i_start+self.nx_active, j_start:j_start+self.ny_active] = u0
        
        self.u_diff.assemble()
        
    def update_active_region(self, u0):
        """
        Update values in active region only, preserving data outside it.
        This should be used when other processes modify the field between solver calls.
        
        Parameters
        ----------
        u0 : ndarray
            Updated field values, shape (nx_active, ny_active)
        """
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (self.nx_active, self.ny_active):
            raise ValueError(f"u0 shape {u0.shape} doesn't match active grid ({self.nx_active}, {self.ny_active})")
        
        # Get array access
        u_arr = self.da.getVecArray(self.u_diff)
        i_start = self.i_offset
        j_start = self.j_offset
        
        # Enforce boundary conditions on inactive cells to prevent artifacts from grid movement
        # Only update cells that are not in the active region
        for i in range(self.nx_max):
            for j in range(self.ny_max):
                # Check if this cell is outside the active region
                if i < i_start or i >= i_start + self.nx_active or j < j_start or j >= j_start + self.ny_active:
                    # Set to boundary value if not in active region
                    u_arr[i, j] = self.bc_value[j]
        
        # Update the active region with new values
        u_arr[i_start:i_start+self.nx_active, j_start:j_start+self.ny_active] = u0
        self.u_diff.assemble()
    
    def get_solution(self):
        """
        Get current solution from active region.
        
        Returns
        -------
        u : ndarray
            Solution field, shape (nx_active, ny_active)
        """
        u_arr = self.da.getVecArray(self.u_diff)
        i_start = self.i_offset
        j_start = self.j_offset
        return u_arr[i_start:i_start+self.nx_active, j_start:j_start+self.ny_active].copy()
    
    def update_velocity(self, u_face=None, v_face=None):
        """Update velocity fields."""
        if u_face is not None:
            self.u_face[:] = u_face
        if v_face is not None:
            self.v_face[:] = v_face
            
    def update_boundary_condition(self, bc_value):
        """Update boundary condition values."""
        if np.isscalar(bc_value):
            self.bc_value[:] = bc_value
        else:
            bc_value = np.asarray(bc_value, dtype=float)
            if bc_value.shape != (self.ny_max,):
                raise ValueError(f"bc_value must be scalar or 1D array of length ny_max={self.ny_max}")
            self.bc_value[:] = bc_value
    
    # =========================================================================
    # Advection operator (conservative semi-Lagrangian)
    # =========================================================================
    
    def advect_conservative_semilag(self, u_in, dt):
        """
        Conservative semi-Lagrangian advection using area-weighted remapping.
        Numba-accelerated version. Guarantees exact mass conservation.
        
        Parameters
        ----------
        u_in : ndarray
            Input field on full grid (nx_max, ny_max)
        dt : float
            Timestep
            
        Returns
        -------
        u_out : ndarray
            Advected field (mass-conservative)
        """
        u_out = u_in.copy()
        
        i_start = self.i_offset
        j_start = self.j_offset
        i_end = i_start + self.nx_active
        j_end = j_start + self.ny_active
        
        # Call numba-compiled kernel
        _advect_semilag_kernel(
            u_in, u_out, 
            self.u_face, self.v_face, 
            self.active_mask,
            i_start, i_end, j_start, j_end,
            self.nx_max, self.ny_max,
            self.dx, self.dy, dt
        )
        
        return u_out
    
    def solve_advection(self, dt):
        """
        Solve advection for full timestep using selected method.
        
        Parameters
        ----------
        dt : float
            Total advection timestep
            
        Returns
        -------
        n_substeps : int
            Number of substeps used (1 for semi-Lagrangian, >1 for upwind)
        """
        if self.advection_method == 'semilag':
            # Conservative semi-Lagrangian: no CFL restriction
            u_arr = self.da.getVecArray(self.u_diff)
            u_full = u_arr[:, :].copy()
            u_full = self.advect_conservative_semilag(u_full, dt)
            u_arr[:, :] = u_full
            self.u_diff.assemble()
            return 1  # Always single step
        elif self.advection_method == 'upwind':
            # Upwind with CFL substepping
            return self._solve_advection_upwind_substep(dt)
        else:
            raise ValueError(f"Unknown advection_method: {self.advection_method}")
    
    def advect_upwind(self, u_in, dt):
        """
        Explicit upwind advection for one timestep (old method for comparison).
        
        Parameters
        ----------
        u_in : ndarray
            Input field on full grid (nx_max, ny_max)
        dt : float
            Timestep
            
        Returns
        -------
        u_out : ndarray
            Advected field
        """
        u_out = u_in.copy()
        
        dx_inv = 1.0 / self.dx
        dy_inv = 1.0 / self.dy
        
        i_start = self.i_offset
        j_start = self.j_offset
        i_end = i_start + self.nx_active
        j_end = j_start + self.ny_active
        
        # Loop over active interior cells
        for i in range(i_start, i_end):
            for j in range(j_start, j_end):
                # Skip boundary cells
                if i == 0 or i == self.nx_max-1 or j == 0 or j == self.ny_max-1:
                    continue
                if not self.active_mask[i, j]:
                    continue
                
                # Velocity at cell center
                u_avg = 0.5 * (self.u_face[i, j] + self.u_face[i+1, j])
                v_avg = 0.5 * (self.v_face[i, j] + self.v_face[i, j+1])
                
                # Upwind advection
                if u_avg > 0:
                    du_dx = (u_in[i, j] - u_in[i-1, j]) * dx_inv
                else:
                    du_dx = (u_in[i+1, j] - u_in[i, j]) * dx_inv
                    
                if v_avg > 0:
                    du_dy = (u_in[i, j] - u_in[i, j-1]) * dy_inv
                else:
                    du_dy = (u_in[i, j+1] - u_in[i, j]) * dy_inv
                
                # Update: u_new = u_old - dt * (u * du/dx + v * du/dy)
                u_out[i, j] = u_in[i, j] - dt * (u_avg * du_dx + v_avg * du_dy)
        
        return u_out
    
    def _solve_advection_upwind_substep(self, dt):
        """
        Solve advection for full timestep with CFL substepping (upwind method).
        Private method called by solve_advection when advection_method='upwind'.
        
        Parameters
        ----------
        dt : float
            Total advection timestep
            
        Returns
        -------
        n_substeps : int
            Number of substeps used
        """
        # Compute maximum velocity for CFL
        u_max = np.max(np.abs(self.u_face))
        v_max = np.max(np.abs(self.v_face))
        
        # CFL-limited timestep
        if u_max > 0 or v_max > 0:
            dt_cfl = self.cfl_advection * min(self.dx / max(u_max, 1e-10),
                                              self.dy / max(v_max, 1e-10))
            n_substeps = max(1, int(np.ceil(dt / dt_cfl)))
            dt_sub = dt / n_substeps
        else:
            n_substeps = 1
            dt_sub = dt
        
        # Get current solution
        u_arr = self.da.getVecArray(self.u_diff)
        u_full = u_arr[:, :].copy()
        
        # Substep advection
        for _ in range(n_substeps):
            u_full = self.advect_upwind(u_full, dt_sub)
        
        # Write back
        u_arr[:, :] = u_full
        self.u_diff.assemble()
        
        return n_substeps
    
    # =========================================================================
    # Diffusion operator (implicit)
    # =========================================================================
    
    def diffusion_ifunction(self, ts, t, u, udot, f):
        """Implicit function for diffusion: F = udot - D*u with no-flux BCs."""
        self.da.globalToLocal(u, self.u_diff_local)
        
        u_arr = self.da.getVecArray(self.u_diff_local)
        f_arr = self.da.getVecArray(f)
        udot_arr = self.da.getVecArray(udot)
        
        dx2_inv = 1.0 / (self.dx * self.dx)
        
        i_start = self.i_offset
        j_start = self.j_offset
        i_end = i_start + self.nx_active
        j_end = j_start + self.ny_active
        
        for i in range(self.nx_max):
            for j in range(self.ny_max):
                # Inactive cells: no evolution
                if not self.active_mask[i, j]:
                    f_arr[i, j] = udot_arr[i, j]
                    continue
                
                # Boundaries: no-flux condition (zero gradient)
                # Use one-sided differences to ensure no flux through boundary
                if i == i_start or i == i_end-1 or j == j_start or j == j_end-1:
                    # No flux means du/dn = 0, so just time evolution without diffusion
                    f_arr[i, j] = udot_arr[i, j]
                    continue
                
                # Interior: F = udot - Dx*d²u/dx² - Dy*d²u/dy²
                diff_x = self.Dx * (u_arr[i+1, j] - 2*u_arr[i, j] + u_arr[i-1, j]) * dx2_inv
                
                # For non-uniform grid, use local dy values
                j_local = j - self.j_offset  # Index into dy_vec
                if 0 <= j_local < self.ny_active:
                    dy_j = self.dy_vec[j_local]
                    dy_jm1 = self.dy_vec[max(0, j_local - 1)] if j_local > 0 else dy_j
                    dy_jp1 = self.dy_vec[min(self.ny_active - 1, j_local + 1)] if j_local < self.ny_active - 1 else dy_j
                    
                    # Centered difference with non-uniform spacing
                    dy_avg = 0.5 * (dy_jm1 + dy_jp1)
                    diff_y = self.Dy * (u_arr[i, j+1] - 2*u_arr[i, j] + u_arr[i, j-1]) / (dy_avg * dy_avg)
                else:
                    # Outside active region - use uniform spacing
                    dy2_inv = 1.0 / (self.dy * self.dy)
                    diff_y = self.Dy * (u_arr[i, j+1] - 2*u_arr[i, j] + u_arr[i, j-1]) * dy2_inv
                
                f_arr[i, j] = udot_arr[i, j] - diff_x - diff_y
        
        f.assemble()
    
    def diffusion_ijacobian(self, ts, t, u, udot, shift, J, P):
        """Jacobian for diffusion with no-flux BCs."""
        dx2_inv = 1.0 / (self.dx * self.dx)
        
        row = PETSc.Mat.Stencil()
        col = PETSc.Mat.Stencil()
        
        i_start = self.i_offset
        j_start = self.j_offset
        i_end = i_start + self.nx_active
        j_end = j_start + self.ny_active
        
        for i in range(self.nx_max):
            for j in range(self.ny_max):
                row.i = i
                row.j = j
                
                # Inactive cells or boundaries: identity (no diffusion)
                if (not self.active_mask[i, j] or
                    i == i_start or i == i_end-1 or j == j_start or j == j_end-1):
                    col.i, col.j = i, j
                    P.setValueStencil(row, col, shift)
                    continue
                
                # Interior: shift - Dx*d²/dx² - Dy*d²/dy²
                # Get local dy for non-uniform grid
                j_local = j - self.j_offset
                if 0 <= j_local < self.ny_active:
                    dy_j = self.dy_vec[j_local]
                    dy_jm1 = self.dy_vec[max(0, j_local - 1)] if j_local > 0 else dy_j
                    dy_jp1 = self.dy_vec[min(self.ny_active - 1, j_local + 1)] if j_local < self.ny_active - 1 else dy_j
                    dy_avg = 0.5 * (dy_jm1 + dy_jp1)
                    dy2_inv = 1.0 / (dy_avg * dy_avg)
                else:
                    dy2_inv = 1.0 / (self.dy * self.dy)
                
                diag = shift + 2*self.Dx*dx2_inv + 2*self.Dy*dy2_inv
                
                col.i, col.j = i, j
                P.setValueStencil(row, col, diag)
                
                col.i, col.j = i-1, j
                P.setValueStencil(row, col, -self.Dx*dx2_inv)
                
                col.i, col.j = i+1, j
                P.setValueStencil(row, col, -self.Dx*dx2_inv)
                
                col.i, col.j = i, j-1
                P.setValueStencil(row, col, -self.Dy*dy2_inv)
                
                col.i, col.j = i, j+1
                P.setValueStencil(row, col, -self.Dy*dy2_inv)
        
        P.assemble()
        if J != P:
            J.assemble()
    
    def solve_diffusion(self, dt):
        """
        Solve diffusion implicitly for one timestep.
        
        Parameters
        ----------
        dt : float
            Diffusion timestep
        """
        self.ts_diff.setTime(0.0)
        self.ts_diff.setTimeStep(dt)
        self.ts_diff.setMaxTime(dt)
        self.ts_diff.solve(self.u_diff)
    
    # =========================================================================
    # Main solve routine with Strang splitting
    # =========================================================================
    
    def solve(self, t0=0.0, tf=1.0, dt=0.1, **kwargs):
        """
        Solve advection-diffusion using Strang splitting.
        
        Uses second-order Strang splitting:
        u^{n+1} = D(dt/2) * A(dt) * D(dt/2) * u^n
        
        Parameters
        ----------
        t0 : float
            Initial time
        tf : float
            Final time
        dt : float
            Timestep (used as initial guess, actual timestep is tf-t0)
        **kwargs : dict
            Additional arguments (ignored, for compatibility with PETSc solver)
            
        Returns
        -------
        t_final : float
            Final time reached
        u_final : ndarray
            Final solution
        """
        # Use the full time interval (tf - t0) as the timestep
        dt_actual = tf - t0
        
        t_start = time.perf_counter()
        
        # Track mass conservation within the solver's full domain
        u_arr_initial = self.da.getVecArray(self.u_diff)
        mass_initial = np.sum(u_arr_initial[:, :])
        
        # Strang splitting: D(dt/2) -> A(dt) -> D(dt/2)
        
        # Half-step diffusion
        t_diff_start = time.perf_counter()
        if self.Dx > 0 or self.Dy > 0:
            self.solve_diffusion(dt_actual / 2)
        t_diff_1 = time.perf_counter() - t_diff_start
        
        # Full-step advection (with CFL substepping)
        t_adv_start = time.perf_counter()
        n_substeps = self.solve_advection(dt_actual)
        t_adv = time.perf_counter() - t_adv_start
        
        # Half-step diffusion
        t_diff_start = time.perf_counter()
        if self.Dx > 0 or self.Dy > 0:
            self.solve_diffusion(dt_actual / 2)
        t_diff_2 = time.perf_counter() - t_diff_start
        
        t_end = time.perf_counter()
        
        # Check mass conservation within solver domain
        u_arr_final = self.da.getVecArray(self.u_diff)
        mass_final = np.sum(u_arr_final[:, :])
        boundary_flux = mass_final - mass_initial  # Net mass change due to boundary fluxes
        
        # Accumulate timing
        self.time_advection += t_adv
        self.time_diffusion += (t_diff_1 + t_diff_2)
        self.time_total += (t_end - t_start)
        self.n_solve_calls += 1
        
        if self.verbose:
            print(f"Split solver: dt={dt_actual:.2f}s, advection used {n_substeps} substeps")
            print(f"  Timing: advection={t_adv*1000:.2f}ms, diffusion={((t_diff_1+t_diff_2)*1000):.2f}ms, total={((t_end-t_start)*1000):.2f}ms")
            if abs(boundary_flux / mass_initial) > 1e-6:
                print(f"  Boundary flux: {boundary_flux:.3e} ({100*boundary_flux/mass_initial:.4f}%)")
        
        # Store boundary flux for mass conservation accounting
        self.last_boundary_flux = boundary_flux
        
        return tf, self.get_solution()
    
    def print_timing_summary(self):
        """Print summary of time spent in different solver components."""
        if self.n_solve_calls == 0:
            print("No solve() calls made yet")
            return
        
        print("\n" + "="*60)
        print("Split Solver Performance Summary")
        print("="*60)
        print(f"Total solve() calls: {self.n_solve_calls}")
        print(f"Total wall time: {self.time_total:.3f} s")
        print(f"\nBreakdown:")
        print(f"  Advection:  {self.time_advection:.3f} s ({100*self.time_advection/self.time_total:.1f}%)")
        print(f"  Diffusion:  {self.time_diffusion:.3f} s ({100*self.time_diffusion/self.time_total:.1f}%)")
        print(f"  Other:      {self.time_total - self.time_advection - self.time_diffusion:.3f} s ({100*(self.time_total - self.time_advection - self.time_diffusion)/self.time_total:.1f}%)")
        print(f"\nAverage per solve() call:")
        print(f"  Advection:  {1000*self.time_advection/self.n_solve_calls:.2f} ms")
        print(f"  Diffusion:  {1000*self.time_diffusion/self.n_solve_calls:.2f} ms")
        print(f"  Total:      {1000*self.time_total/self.n_solve_calls:.2f} ms")
        print("="*60 + "\n")
    
    # =========================================================================
    # Grid adaptation
    # =========================================================================
    
    def degrade_x_resolution(self, factor=2, u_coarse=None):
        """
        Degrade (coarsen) x-resolution by specified factor.
        Requires reinitialization as dx changes.
        
        Parameters
        ----------
        factor : int, optional
            Coarsening factor (must be power of 2: 2, 4, 8, etc.). Default is 2.
        u_coarse : ndarray, optional
            Pre-coarsened solution field. If provided, uses this instead of computing.
            Shape should be (nx_new, ny_active) where nx_new = ceil(nx_active / factor).
        
        Returns
        -------
        u_coarse : ndarray
            Coarsened solution field
        """
        # Validate factor is a power of 2
        if factor < 1 or (factor & (factor - 1)) != 0:
            raise ValueError(f"factor must be a power of 2 (2, 4, 8, ...), got {factor}")
        
        # If pre-coarsened solution provided, use its dimensions
        if u_coarse is not None:
            u_coarse = np.asarray(u_coarse, dtype=float)
            if u_coarse.shape[1] != self.ny_active:
                raise ValueError(f"u_coarse has wrong ny: {u_coarse.shape[1]} vs {self.ny_active}")
            nx_new = u_coarse.shape[0]
        else:
            # Extract current solution and coarsen it
            u_current = self.get_solution()
            
            # Calculate new size using ceiling division (same as CLAMP does)
            nx_new = int(np.ceil(self.nx_active / factor))
            
            # Coarsen by averaging groups of cells, handling the last group specially
            u_coarse = np.zeros((nx_new, self.ny_active))
            for i in range(nx_new):
                i_start = factor * i
                i_end = min(factor * (i + 1), self.nx_active)
                u_coarse[i, :] = np.mean(u_current[i_start:i_end, :], axis=0)
        
        # Coarsen velocity field (use ceiling/max so odd nx_max does not fall below nx_new)
        nx_max_new = max(int(np.ceil(self.nx_max / factor)), nx_new)
        
        u_face_coarse = np.zeros((nx_max_new+1, self.ny_max))
        for i in range(min(nx_max_new+1, nx_new+1)):
            if factor*i < self.u_face.shape[0]:
                u_face_coarse[i, :] = self.u_face[factor*i, :]
        
        v_face_coarse = np.zeros((nx_max_new, self.ny_max+1))
        for i in range(min(nx_max_new, nx_new)):
            if factor*(i+1) <= self.v_face.shape[0]:
                v_face_coarse[i, :] = np.mean(self.v_face[factor*i:factor*(i+1), :], axis=0)
        
        # Reinitialize with new resolution
        if self.verbose:
            print(f"Degrading x-resolution: nx={self.nx_active} → {nx_new} (factor={factor}, reinitializing)")
        params = {
            'nx': nx_new,
            'ny': self.ny_active,
            'nx_max': nx_max_new,
            'ny_max': self.ny_max,
            'Lx': self.Lx,
            'Ly': self.Ly,
            'Dx': self.Dx,
            'Dy': self.Dy,
            'bc_value': self.bc_value,
            'x0': self.x0,
            'y0': self.y0
        }
        
        # Cleanup and reinitialize
        self._cleanup_petsc()
        self.__init__(u_face=u_face_coarse[:nx_max_new+1, :],
                      v_face=v_face_coarse[:nx_max_new, :],
                      **params)
        
        # Set the coarsened solution as initial condition
        self.set_initial_condition(u_coarse)
        
        return u_coarse
    
    def extend_to_domain(self, x_range, y_range, nx_target=None, ny_target=None, 
                        x_edges=None, y_edges=None):
        """
        Extend or reduce grid to cover specified sl domain.
        Keeps existing grid cells at their physical locations, adds/removes cells at boundaries.
        
        Parameters
        ----------
        x_range : tuple (x0, x1) or list [x0, x1]
            New domain extent in x-direction
        y_range : tuple (y0, y1) or list [y0, y1]
            New domain extent in y-direction
        nx_target : int, optional
            Exact number of cells desired in x-direction. If not provided,
            will be calculated from x_range and dx. Use this to ensure exact
            match with external grid.
        ny_target : int, optional
            Exact number of cells desired in y-direction. If not provided,
            will be calculated from y_range and dy. Use this to ensure exact
            match with external grid.
        x_edges : ndarray, optional
            Edge positions for x-direction (length nx_target+1). If provided,
            enables non-uniform x-spacing. Must be consistent with x_range.
        y_edges : ndarray, optional
            Edge positions for y-direction (length ny_target+1). If provided,
            enables non-uniform y-spacing. Must be consistent with y_range.
            
        Returns
        -------
        bool : True if successful (no reinit), False if requires reinit
        
        Notes
        -----
        - For uniform grids: Grid spacing (dx, dy) remains constant
        - For non-uniform grids: Spacing defined by x_edges/y_edges arrays
        - Existing cells keep their exact values (no interpolation)
        - New cells at boundaries filled with bc_value
        - Cells are added/removed from domain edges
        - If nx_target/ny_target provided, consistency with physical extent is checked
        """
        x0_new, x1_new = x_range
        y0_new, y1_new = y_range
        
        if x1_new <= x0_new or y1_new <= y0_new:
            raise ValueError("Invalid domain extent: must have x1 > x0 and y1 > y0")
        
        # Validate and process edge arrays if provided
        if y_edges is not None:
            y_edges = np.asarray(y_edges, dtype=float)
            if len(y_edges) < 2:
                raise ValueError("y_edges must have at least 2 elements")
            if ny_target is None:
                ny_target = len(y_edges) - 1
            elif len(y_edges) != ny_target + 1:
                raise ValueError(f"y_edges length {len(y_edges)} inconsistent with ny_target={ny_target}")
            # Validate consistency with y_range
            if not np.isclose(y_edges[0], y0_new, rtol=1e-6):
                raise ValueError(f"y_edges[0]={y_edges[0]} doesn't match y0_new={y0_new}")
            if not np.isclose(y_edges[-1], y1_new, rtol=1e-6):
                raise ValueError(f"y_edges[-1]={y_edges[-1]} doesn't match y1_new={y1_new}")
        
        if x_edges is not None:
            x_edges = np.asarray(x_edges, dtype=float)
            if len(x_edges) < 2:
                raise ValueError("x_edges must have at least 2 elements")
            if nx_target is None:
                nx_target = len(x_edges) - 1
            elif len(x_edges) != nx_target + 1:
                raise ValueError(f"x_edges length {len(x_edges)} inconsistent with nx_target={nx_target}")
            # Validate consistency with x_range
            if not np.isclose(x_edges[0], x0_new, rtol=1e-6):
                raise ValueError(f"x_edges[0]={x_edges[0]} doesn't match x0_new={x0_new}")
            if not np.isclose(x_edges[-1], x1_new, rtol=1e-6):
                raise ValueError(f"x_edges[-1]={x_edges[-1]} doesn't match x1_new={x1_new}")
        
        # Calculate required number of cells (preserve dx, dy)
        if nx_target is None:
            nx_new = int(np.ceil((x1_new - x0_new) / self.dx))
        else:
            nx_new = nx_target
            # Consistency check: verify target is compatible with physical extent
            # Skip if x_edges provided (non-uniform case)
            if x_edges is None:
                nx_from_extent = int(np.ceil((x1_new - x0_new) / self.dx))
                if abs(nx_new - nx_from_extent) > 1:
                    raise ValueError(
                        f"nx_target={nx_new} inconsistent with physical extent: "
                        f"x_range={x_range} with dx={self.dx:.3f} requires {nx_from_extent} cells "
                        f"(difference > 1 cell tolerance)"
                    )
        
        if ny_target is None:
            ny_new = int(np.ceil((y1_new - y0_new) / self.dy))
        else:
            ny_new = ny_target
            # Consistency check: verify target is compatible with physical extent
            # Skip this check if we have non-uniform grid (y_edges provided or y_edge_positions stored)
            # because dy is not meaningful in that case
            if y_edges is None and self.y_edge_positions is None:
                ny_from_extent = int(np.ceil((y1_new - y0_new) / self.dy))
                if abs(ny_new - ny_from_extent) > 1:
                    raise ValueError(
                        f"ny_target={ny_new} inconsistent with physical extent: "
                        f"y_range={y_range} with dy={self.dy:.3f} requires {ny_from_extent} cells "
                        f"(difference > 1 cell tolerance)"
                    )
        
        # Calculate new offsets to align grids
        # Old grid: x_old[i] = x0_old + (i - i_offset_old) * dx
        # New grid: x_new[i] = x0_new + (i - i_offset_new) * dx
        # We want to keep cells at same physical locations where domains overlap
        
        # The first active cell in the old domain is at physical location x0_old
        # and array index i_offset_old
        # We want this same physical location to be at array index:
        # i_offset_new + (x0_old - x0_new)/dx
        # So: i_offset_new = i_offset_old - (x0_old - x0_new)/dx
        i_offset_new = self.i_offset - int(np.round((self.x0 - x0_new) / self.dx))
        j_offset_new = self.j_offset - int(np.round((self.y0 - y0_new) / self.dy))
        
        # Save old values before updating
        old_nx, old_ny = self.nx_active, self.ny_active
        old_i_offset, old_j_offset = self.i_offset, self.j_offset
        old_x0, old_x1 = self.x0, self.x1
        old_y0, old_y1 = self.y0, self.y1
        
        # Check if new grid fits in allocated space
        i_start = i_offset_new
        i_end = i_offset_new + nx_new
        j_start = j_offset_new
        j_end = j_offset_new + ny_new
        
        # Track the OLD data location (after any shift)
        old_i_start_shifted = old_i_offset
        old_i_end_shifted = old_i_offset + old_nx
        old_j_start_shifted = old_j_offset
        old_j_end_shifted = old_j_offset + old_ny
        
        # If domain is too large, reinitialize with larger arrays
        if nx_new > self.nx_max or ny_new > self.ny_max:
            if self.verbose:
                print(f"  Domain size ({nx_new}, {ny_new}) exceeds allocated space ({self.nx_max}, {self.ny_max})")
                print(f"  Reinitializing with larger domain...")
            
            # Calculate new max sizes with growth factor
            growth_factor = 1.5
            nx_max_new = max(self.nx_max, int(nx_new * growth_factor))
            ny_max_new = max(self.ny_max, int(ny_new * growth_factor))
            
            # Reinitialize (this will recalculate offsets and recenter the active domain)
            success = self.reinitialize_with_larger_domain(nx_max_new, ny_max_new)
            if not success:
                return False
            
            # After reinitializing, recalculate offsets based on the NEW state
            # The active domain size didn't change, so we just need to position it correctly
            i_offset_new = self.i_offset - int(np.round((self.x0 - x0_new) / self.dx))
            j_offset_new = self.j_offset - int(np.round((self.y0 - y0_new) / self.dy))
            
            # Update to reflect the positions after reinitialization
            i_start = i_offset_new
            i_end = i_offset_new + nx_new
            j_start = j_offset_new
            j_end = j_offset_new + ny_new
            
            # Update tracking of old data location (it's at the NEW offsets from reinit)
            old_i_start_shifted = self.i_offset
            old_i_end_shifted = self.i_offset + old_nx
            old_j_start_shifted = self.j_offset
            old_j_end_shifted = self.j_offset + old_ny
        
        # If out of bounds (but fits), shift data to recenter in allocated array
        if i_start < 0 or i_end > self.nx_max or j_start < 0 or j_end > self.ny_max:
            
            # Shift data to recenter
            if self.verbose:
                print(f"  Shifting data: array indices [{i_start}:{i_end}, {j_start}:{j_end}] "
                      f"→ centered in [0:{self.nx_max}, 0:{self.ny_max}]")
            
            # Calculate shift to center the new domain
            i_shift = -i_start + (self.nx_max - nx_new) // 2
            j_shift = -j_start + (self.ny_max - ny_new) // 2
            
            # Copy old data to new position
            u_arr = self.da.getVecArray(self.u_diff)
            u_copy = u_arr[:, :].copy()
            
            # Clear array with BC values
            u_arr[:, :] = self.bc_value[None, :]
            
            # Write back shifted data (only from old active region)
            old_i_start = old_i_offset
            old_i_end = old_i_offset + old_nx
            old_j_start = old_j_offset
            old_j_end = old_j_offset + old_ny
            
            for i in range(old_i_start, old_i_end):
                for j in range(old_j_start, old_j_end):
                    i_new = i + i_shift
                    j_new = j + j_shift
                    if 0 <= i_new < self.nx_max and 0 <= j_new < self.ny_max:
                        u_arr[i_new, j_new] = u_copy[i, j]
            
            self.u_diff.assemble()
            
            # Update tracking of old data location after shift
            old_i_start_shifted = old_i_start + i_shift
            old_i_end_shifted = old_i_end + i_shift
            old_j_start_shifted = old_j_start + j_shift
            old_j_end_shifted = old_j_end + j_shift
            
            # Update offsets after shift
            i_offset_new += i_shift
            j_offset_new += j_shift
            i_start = i_offset_new
            i_end = i_offset_new + nx_new
            j_start = j_offset_new
            j_end = j_offset_new + ny_new
        
        # Update domain info
        self.nx_active = nx_new
        self.ny_active = ny_new
        self.i_offset = i_offset_new
        self.j_offset = j_offset_new
        self.x0, self.x1 = x0_new, x1_new
        self.y0, self.y1 = y0_new, y1_new
        self.Lx = x1_new - x0_new
        self.Ly = y1_new - y0_new
        
        # Update edge positions if provided (for non-uniform grids)
        if y_edges is not None:
            self.y_edge_positions = y_edges.copy()
        if x_edges is not None:
            self.x_edge_positions = x_edges.copy()
        
        # Update grid spacing (should be unchanged, but recalculate for safety)
        self._update_grid_spacing()
        
        # Update active mask
        self.active_mask[:, :] = False
        self.active_mask[i_offset_new:i_offset_new+nx_new, 
                        j_offset_new:j_offset_new+ny_new] = True
        
        # Initialize new cells (cells in new domain but not in old domain)
        # Only fill cells that are outside the old active region in array indices
        u_arr = self.da.getVecArray(self.u_diff)
        
        # DEBUG: Check current data range (only if old domain is non-empty)
        # Ensure the slice bounds are valid (non-negative and within array bounds)
        if (old_i_end_shifted > old_i_start_shifted and old_j_end_shifted > old_j_start_shifted and
            old_i_start_shifted >= 0 and old_j_start_shifted >= 0 and
            old_i_end_shifted <= u_arr.shape[0] and old_j_end_shifted <= u_arr.shape[1]):
            old_data_slice = u_arr[old_i_start_shifted:old_i_end_shifted, 
                                   old_j_start_shifted:old_j_end_shifted]
            if old_data_slice.size > 0:  # Extra safety check
                old_data_min = np.min(old_data_slice)
                old_data_max = np.max(old_data_slice)
                if self.verbose:
                    print(f"  Old data range before filling new cells: [{old_data_min:.6f}, {old_data_max:.6f}]")
                    print(f"  Old data location: [{old_i_start_shifted}:{old_i_end_shifted}, {old_j_start_shifted}:{old_j_end_shifted}]")
                    print(f"  New active region: [{i_offset_new}:{i_offset_new+nx_new}, {j_offset_new}:{j_offset_new+ny_new}]")
        elif self.verbose:
            print(f"  No old data to preserve (empty or out-of-bounds old domain)")
            print(f"  Old bounds: [{old_i_start_shifted}:{old_i_end_shifted}, {old_j_start_shifted}:{old_j_end_shifted}]")
            print(f"  Array shape: {u_arr.shape}")
            print(f"  New active region: [{i_offset_new}:{i_offset_new+nx_new}, {j_offset_new}:{j_offset_new+ny_new}]")
        
        # Set all inactive cells to bc_value (but don't touch old data region)
        for i in range(self.nx_max):
            for j in range(self.ny_max):
                if not self.active_mask[i, j]:
                    # Only set to bc_value if this is NOT part of the old data
                    if not (old_i_start_shifted <= i < old_i_end_shifted and 
                            old_j_start_shifted <= j < old_j_end_shifted):
                        u_arr[i, j] = self.bc_value[j]
        
        # Then, for cells in the new active region, only initialize those that were
        # NOT in the old active region (by array index after any shifting)
        n_new_cells = 0
        for i in range(i_offset_new, i_offset_new + nx_new):
            for j in range(j_offset_new, j_offset_new + ny_new):
                # Check if this array index was NOT in the old active region
                # (using the shifted positions if data was moved)
                if not (old_i_start_shifted <= i < old_i_end_shifted and 
                        old_j_start_shifted <= j < old_j_end_shifted):
                    # New cell: initialize to bc_value
                    u_arr[i, j] = self.bc_value[j]
                    n_new_cells += 1
        
        if self.verbose:
            print(f"  Initialized {n_new_cells} new cells with bc_value")
        
        self.u_diff.assemble()
        
        # DEBUG: Check final data range
        new_data_min = np.min(u_arr[i_offset_new:i_offset_new+nx_new, 
                                     j_offset_new:j_offset_new+ny_new])
        new_data_max = np.max(u_arr[i_offset_new:i_offset_new+nx_new, 
                                     j_offset_new:j_offset_new+ny_new])
        if self.verbose:
            print(f"  Final data range: [{new_data_min:.6f}, {new_data_max:.6f}]")
        
        if self.verbose:
            print(f"Domain updated: [{self.x0:.2f}, {self.x1:.2f}] × [{self.y0:.2f}, {self.y1:.2f}]")
            print(f"  Grid: ({old_nx}, {old_ny}) → ({nx_new}, {ny_new})")
            print(f"  Array indices: [{i_offset_new}:{i_offset_new+nx_new}, {j_offset_new}:{j_offset_new+ny_new}]")
        
        return True
    
    def get_domain_extent(self):
        """
        Get current domain extents.
        
        Returns
        -------
        x_extent, y_extent : tuple
            Domain bounds as ([x0, x1], [y0, y1])
        """
        return (self.x0, self.x1), (self.y0, self.y1)
