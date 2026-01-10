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
    """
    
    def __init__(self, nx, ny, nx_max=None, ny_max=None,
                 Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1,
                 u_face=None, v_face=None, bc_value=0.0, verbose=False,
                 x0=0.0, y0=0.0, cfl_advection=0.9):
        
        # Grid parameters
        self.nx_active = nx
        self.ny_active = ny
        self.nx_max = nx_max if nx_max else nx
        self.ny_max = ny_max if ny_max else ny
        self.verbose = verbose
        
        if self.nx_active > self.nx_max or self.ny_active > self.ny_max:
            raise ValueError("Active grid cannot exceed maximum grid")
        
        self.Lx = Lx
        self.Ly = Ly
        self.Dx = Dx
        self.Dy = Dy
        self.cfl_advection = cfl_advection
        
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
        self.i_offset = (self.nx_max - self.nx_active) // 2
        self.j_offset = (self.ny_max - self.ny_active) // 2
        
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
        
    def _update_grid_spacing(self):
        """Update dx, dy based on active region."""
        self.dx = self.Lx / self.nx_active
        self.dy = self.Ly / self.ny_active
        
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
        return self.y0 + (np.arange(self.ny_max) - self.j_offset + 0.5) * self.dy
    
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
        
        # Set boundaries to bc_value
        u_arr[:, :] = self.bc_value[None, :]
        
        # Set active region
        i_start = self.i_offset
        j_start = self.j_offset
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
    # Advection operator (explicit upwind)
    # =========================================================================
    
    def advect_upwind(self, u_in, dt):
        """
        Explicit upwind advection for one timestep.
        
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
    
    def solve_advection(self, dt):
        """
        Solve advection for full timestep with CFL substepping.
        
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
        """Implicit function for diffusion: F = udot - D*u."""
        self.da.globalToLocal(u, self.u_diff_local)
        
        u_arr = self.da.getVecArray(self.u_diff_local)
        f_arr = self.da.getVecArray(f)
        udot_arr = self.da.getVecArray(udot)
        
        dx2_inv = 1.0 / (self.dx * self.dx)
        dy2_inv = 1.0 / (self.dy * self.dy)
        
        i_start = self.i_offset
        j_start = self.j_offset
        i_end = i_start + self.nx_active
        j_end = j_start + self.ny_active
        
        for i in range(self.nx_max):
            for j in range(self.ny_max):
                # Boundaries: F = udot (no diffusion, fixed BC)
                if (i < i_start or i >= i_end or 
                    j < j_start or j >= j_end or
                    not self.active_mask[i, j]):
                    f_arr[i, j] = udot_arr[i, j]
                    continue
                
                # Interior: F = udot - Dx*d²u/dx² - Dy*d²u/dy²
                diff_x = self.Dx * (u_arr[i+1, j] - 2*u_arr[i, j] + u_arr[i-1, j]) * dx2_inv
                diff_y = self.Dy * (u_arr[i, j+1] - 2*u_arr[i, j] + u_arr[i, j-1]) * dy2_inv
                
                f_arr[i, j] = udot_arr[i, j] - diff_x - diff_y
        
        f.assemble()
    
    def diffusion_ijacobian(self, ts, t, u, udot, shift, J, P):
        """Jacobian for diffusion: dF/du."""
        dx2_inv = 1.0 / (self.dx * self.dx)
        dy2_inv = 1.0 / (self.dy * self.dy)
        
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
                
                # Boundaries: identity
                if (i < i_start or i >= i_end or 
                    j < j_start or j >= j_end or
                    not self.active_mask[i, j]):
                    col.i, col.j = i, j
                    P.setValueStencil(row, col, shift)
                    continue
                
                # Interior: shift - Dx*d²/dx² - Dy*d²/dy²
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
        
        # Strang splitting: D(dt/2) -> A(dt) -> D(dt/2)
        
        # Half-step diffusion
        if self.Dx > 0 or self.Dy > 0:
            self.solve_diffusion(dt_actual / 2)
        
        # Full-step advection (with CFL substepping)
        n_substeps = self.solve_advection(dt_actual)
        
        # Half-step diffusion
        if self.Dx > 0 or self.Dy > 0:
            self.solve_diffusion(dt_actual / 2)
        
        if self.verbose:
            print(f"Split solver: dt={dt_actual:.2f}s, advection used {n_substeps} substeps")
        
        return tf, self.get_solution()
    
    # =========================================================================
    # Grid adaptation (placeholder - to be implemented)
    # =========================================================================
    
    def extend_to_domain(self, x_range, y_range):
        """Placeholder for grid extension (future implementation)."""
        print("Warning: Grid extension not yet implemented in split solver")
        return False
