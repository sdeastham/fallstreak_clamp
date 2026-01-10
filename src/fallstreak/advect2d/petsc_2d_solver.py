#!/usr/bin/env python3
"""
Production 2D Advection-Diffusion Solver with Adaptive Grid
============================================================

Solves: du/dt = -u*du/dx - v*du/dy + Dx*d²u/dx² + Dy*d²u/dy²

Features:
- Fixed boundary conditions (Dirichlet)
- Dynamic grid extension/reduction via masking
- Grid degradation (coarsening) with automatic reinitialization
- Face-centered non-uniform velocities
- Anisotropic diffusion
- Production-optimized (minimal overhead)
"""

import numpy as np
from petsc4py import PETSc
import sys


class AdaptiveAdvectionDiffusion2D:
    """
    Production 2D advection-diffusion solver with adaptive grid capabilities.
    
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
    """
    
    def __init__(self, nx, ny, nx_max=None, ny_max=None,
                 Lx=10.0, Ly=10.0, Dx=0.1, Dy=0.1,
                 u_face=None, v_face=None, bc_value=0.0, verbose=False,
                 x0=0.0, y0=0.0):
        
        # Grid parameters
        self.nx_active = nx
        self.ny_active = ny
        self.nx_max = nx_max if nx_max else nx
        self.ny_max = ny_max if ny_max else ny
        self.verbose = verbose
        self.verbose = verbose
        
        if self.nx_active > self.nx_max or self.ny_active > self.ny_max:
            raise ValueError("Active grid cannot exceed maximum grid")
        
        self.Lx = Lx
        self.Ly = Ly
        self.Dx = Dx
        self.Dy = Dy
        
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
        
        # Grid offset - maps array index to physical coordinate
        # x_physical = x0 + (i - i_offset) * dx
        # Center initial grid in allocated array
        self.i_offset = (self.nx_max - self.nx_active) // 2
        self.j_offset = (self.ny_max - self.ny_active) // 2
        
        # Grid spacing (based on active region)
        self._update_grid_spacing()
        
        # Active cell mask (True = active, False = inactive)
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
        
        # PETSc structures
        self._setup_petsc()
        
    def _update_grid_spacing(self):
        """Update dx, dy based on active region."""
        self.dx = self.Lx / self.nx_active
        self.dy = self.Ly / self.ny_active
        
    def _setup_petsc(self):
        """Initialize PETSc data structures."""
        # Create DMDA with fixed (ghosted) boundaries
        self.da = PETSc.DMDA().create(
            dim=2,
            sizes=[self.nx_max, self.ny_max],
            stencil_width=1,
            stencil_type='star',
            boundary_type=('ghosted', 'ghosted'),
            comm=PETSc.COMM_WORLD
        )
        
        # Vectors
        self.u = self.da.createGlobalVec()
        self.u_local = self.da.createLocalVec()
        
        # Time-stepper
        self.ts = PETSc.TS().create(comm=PETSc.COMM_WORLD)
        self.ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)
        self.ts.setDM(self.da)
        
        # Setup functions based on method type
        opts = PETSc.Options()
        ts_type = opts.getString('ts_type', 'beuler')
        
        # Setup functions based on method type
        opts = PETSc.Options()
        ts_type = opts.getString('ts_type', 'beuler')
        
        explicit_methods = ['euler', 'rk']
        imex_methods = ['arkimex']
        
        if ts_type.lower() in explicit_methods:
            # Purely explicit: only RHS needed
            self.ts.setRHSFunction(self.rhs_function)
        elif ts_type.lower() in imex_methods:
            # IMEX: need both RHS (explicit) and IFunction/IJacobian (implicit)
            self.ts.setRHSFunction(self.rhs_function)
            self.ts.setIFunction(self.ifunction)
            self.ts.setIJacobian(self.ijacobian)
        else:
            # Fully implicit: only IFunction/IJacobian needed
            self.ts.setIFunction(self.ifunction)
            self.ts.setIJacobian(self.ijacobian)
        
        self.ts.setFromOptions()
        
    def _cleanup_petsc(self):
        """Destroy PETSc objects for reinitialization."""
        self.u.destroy()
        self.u_local.destroy()
        self.ts.destroy()
        self.da.destroy()
    
    # =========================================================================
    # Grid coordinate properties
    # =========================================================================
    
    @property
    def x_centers(self):
        """
        X-coordinates of cell centers in active domain.
        
        Returns
        -------
        ndarray
            1D array of length nx_active
        """
        return self.x0 + (np.arange(self.nx_active) + 0.5) * self.dx
    
    @property
    def y_centers(self):
        """
        Y-coordinates of cell centers in active domain.
        
        Returns
        -------
        ndarray
            1D array of length ny_active
        """
        return self.y0 + (np.arange(self.ny_active) + 0.5) * self.dy
    
    @property
    def x_edges(self):
        """
        X-coordinates of cell edges in active domain.
        
        Returns
        -------
        ndarray
            1D array of length nx_active+1 (includes both boundaries)
        """
        return self.x0 + np.arange(self.nx_active + 1) * self.dx
    
    @property
    def y_edges(self):
        """
        Y-coordinates of cell edges in active domain.
        
        Returns
        -------
        ndarray
            1D array of length ny_active+1 (includes both boundaries)
        """
        return self.y0 + np.arange(self.ny_active + 1) * self.dy
    
    @property
    def x_centers_full(self):
        """
        X-coordinates of cell centers for full pre-allocated domain.
        
        Returns physical coordinates that each array index would have
        if the domain were extended to fill the entire nx_max allocation,
        based on current offset and spacing.
        
        Returns
        -------
        ndarray
            1D array of length nx_max
        """
        # Physical coordinate of array index i:
        # x_phys = x0 + (i - i_offset) * dx
        return self.x0 + (np.arange(self.nx_max) - self.i_offset + 0.5) * self.dx
    
    @property
    def y_centers_full(self):
        """
        Y-coordinates of cell centers for full pre-allocated domain.
        
        Returns physical coordinates that each array index would have
        if the domain were extended to fill the entire ny_max allocation,
        based on current offset and spacing.
        
        Useful for indexing BC array: bc_value[j] applies at y_centers_full[j].
        
        Returns
        -------
        ndarray
            1D array of length ny_max
        """
        # Physical coordinate of array index j:
        # y_phys = y0 + (j - j_offset) * dy
        return self.y0 + (np.arange(self.ny_max) - self.j_offset + 0.5) * self.dy
    
    @property
    def x_edges_full(self):
        """
        X-coordinates of cell edges for full pre-allocated domain.
        
        Returns
        -------
        ndarray
            1D array of length nx_max+1
        """
        return self.x0 + (np.arange(self.nx_max + 1) - self.i_offset) * self.dx
    
    @property
    def y_edges_full(self):
        """
        Y-coordinates of cell edges for full pre-allocated domain.
        
        Returns
        -------
        ndarray
            1D array of length ny_max+1
        """
        return self.y0 + (np.arange(self.ny_max + 1) - self.j_offset) * self.dy
        
    # =========================================================================
    # Initial conditions and solution access
    # =========================================================================
        
    def set_initial_condition(self, u0):
        """
        Set initial condition on active cells.
        
        Parameters
        ----------
        u0 : ndarray or callable
            Initial field. If callable, should take (x, y) meshgrids.
        """
        if callable(u0):
            # Generate grid coordinates for active domain
            x = self.x0 + (np.arange(self.nx_active) + 0.5) * self.dx
            y = self.y0 + (np.arange(self.ny_active) + 0.5) * self.dy
            X, Y = np.meshgrid(x, y, indexing='ij')
            u0_array = u0(X, Y)
        else:
            u0_array = u0
            
        if u0_array.shape != (self.nx_active, self.ny_active):
            raise ValueError(f"Initial condition shape {u0_array.shape} does not match "
                           f"active grid ({self.nx_active}, {self.ny_active})")
            
        # Set values in active region
        (xs, xe), (ys, ye) = self.da.getRanges()
        
        i_start = self.i_offset
        i_end = self.i_offset + self.nx_active
        j_start = self.j_offset
        j_end = self.j_offset + self.ny_active
        
        with self.da.getVecArray(self.u) as u_array:
            for i in range(max(xs, i_start), min(xe, i_end)):
                for j in range(max(ys, j_start), min(ye, j_end)):
                    u_array[i, j] = u0_array[i - i_start, j - j_start]
            
            # Set boundary values in inactive region
            for i in range(xs, xe):
                for j in range(ys, ye):
                    if not self.active_mask[i, j]:
                        u_array[i, j] = self.bc_value[j]
                        
    def update_boundary_condition(self, bc_value):
        """
        Update the boundary condition values.
        
        Parameters
        ----------
        bc_value : float or ndarray
            New boundary condition. Can be:
            - scalar: same BC for all boundaries
            - 1D array of length ny_max: BC varying along y-axis
        """
        if np.isscalar(bc_value):
            self.bc_value[:] = bc_value
        else:
            bc_value = np.asarray(bc_value, dtype=float)
            if bc_value.shape != (self.ny_max,):
                raise ValueError(f"bc_value must be scalar or 1D array of length ny_max={self.ny_max}")
            self.bc_value[:] = bc_value
        
        # Update inactive cells with new BC
        (xs, xe), (ys, ye) = self.da.getRanges()
        with self.da.getVecArray(self.u) as u_array:
            for i in range(xs, xe):
                for j in range(ys, ye):
                    if not self.active_mask[i, j]:
                        u_array[i, j] = self.bc_value[j]
    
    def update_y_spacing(self, dy_new=None, Ly_new=None):
        """
        Update vertical grid spacing without reinitialization.
        
        Use this when the domain moves vertically and spacing changes
        (e.g., due to pressure changes in atmospheric model).
        Solution values should be updated externally (e.g., via ideal gas law).
        
        Parameters
        ----------
        dy_new : float, optional
            New grid spacing in y-direction
        Ly_new : float, optional
            New physical domain height
            
        Note
        ----
        Provide either dy_new or Ly_new, not both.
        Does NOT interpolate solution - you must update values externally.
        """
        if dy_new is not None and Ly_new is not None:
            raise ValueError("Provide either dy_new or Ly_new, not both")
        
        if dy_new is not None:
            self.dy = dy_new
            self.Ly = self.dy * self.ny_active
            self.y1 = self.y0 + self.Ly
        elif Ly_new is not None:
            self.Ly = Ly_new
            self.dy = self.Ly / self.ny_active
            self.y1 = self.y0 + self.Ly
        else:
            raise ValueError("Must provide either dy_new or Ly_new")
        
        if self.verbose:
            print(f"Y-spacing updated: dy = {self.dy:.6f}, Ly = {self.Ly:.6f}")
                        
    def update_velocity(self, u_face=None, v_face=None):
        """
        Update velocity fields without reinitializing solver.
        
        Parameters
        ----------
        u_face, v_face : ndarray, optional
            New velocity fields at maximum grid size
        """
        if u_face is not None:
            assert u_face.shape == (self.nx_max+1, self.ny_max)
            self.u_face = u_face.copy()
        if v_face is not None:
            assert v_face.shape == (self.nx_max, self.ny_max+1)
            self.v_face = v_face.copy()
            
    def extend_grid(self, nx_new, ny_new):
        """
        Extend active grid region (uses masking, no reinitialization).
        
        Parameters
        ----------
        nx_new, ny_new : int
            New active grid size
            
        Returns
        -------
        bool : True if successful (no reinit needed), False if max exceeded
        """
        if nx_new > self.nx_max or ny_new > self.ny_max:
            print(f"Warning: Requested extension ({nx_new}, {ny_new}) exceeds "
                  f"pre-allocated size ({self.nx_max}, {self.ny_max})")
            return False
        
        # Update active region
        old_nx, old_ny = self.nx_active, self.ny_active
        self.nx_active = nx_new
        self.ny_active = ny_new
        
        # Update mask
        self.active_mask[:nx_new, :ny_new] = True
        
        # Update grid spacing
        self._update_grid_spacing()
        
        # Initialize new cells to boundary value
        (xs, xe), (ys, ye) = self.da.getRanges()
        with self.da.getVecArray(self.u) as u_array:
            for i in range(xs, xe):
                for j in range(ys, ye):
                    if i >= old_nx or j >= old_ny:
                        if i < nx_new and j < ny_new:
                            u_array[i, j] = self.bc_value[j]
        
        if self.verbose:
            print(f"Grid extended: ({old_nx}, {old_ny}) → ({nx_new}, {ny_new})")
        return True
        
    def reduce_grid(self, nx_new, ny_new):
        """
        Reduce active grid region (uses masking, no reinitialization).
        
        Parameters
        ----------
        nx_new, ny_new : int
            New active grid size (must be ≤ current)
        """
        if nx_new > self.nx_active or ny_new > self.ny_active:
            raise ValueError("Cannot reduce to larger size")
        
        old_nx, old_ny = self.nx_active, self.ny_active
        self.nx_active = nx_new
        self.ny_active = ny_new
        
        # Update mask
        self.active_mask[nx_new:, :] = False
        self.active_mask[:, ny_new:] = False
        
        # Update grid spacing
        self._update_grid_spacing()
        
        if self.verbose:
            print(f"Grid reduced: ({old_nx}, {old_ny}) → ({nx_new}, {ny_new})")
        
    def extend_to_domain(self, x_extent, y_extent):
        """
        Extend or reduce grid to cover specified physical domain.
        Keeps existing grid cells at their physical locations, adds/removes cells at boundaries.
        
        Parameters
        ----------
        x_extent : tuple (x0, x1)
            New domain extent in x-direction
        y_extent : tuple (y0, y1)
            New domain extent in y-direction
            
        Returns
        -------
        bool : True if successful (no reinit), False if requires reinit
        
        Notes
        -----
        - Grid spacing (dx, dy) remains constant
        - Existing cells keep their exact values (no interpolation)
        - New cells at boundaries filled with bc_value
        - Cells are added/removed from domain edges
        """
        x0_new, x1_new = x_extent
        y0_new, y1_new = y_extent
        
        if x1_new <= x0_new or y1_new <= y0_new:
            raise ValueError("Invalid domain extent: must have x1 > x0 and y1 > y0")
        
        # Calculate required number of cells (preserve dx, dy)
        nx_new = int(np.ceil((x1_new - x0_new) / self.dx))
        ny_new = int(np.ceil((y1_new - y0_new) / self.dy))
        
        # Calculate new offsets to align grids
        # Old grid: x_old[i] = x0_old + (i - i_offset_old) * dx
        # New grid: x_new[i] = x0_new + (i - i_offset_new) * dx
        # We want to keep cells at same physical locations where domains overlap
        
        # Find the offset that aligns the grids
        # The first cell in the old domain was at x0 + (0 - i_offset) * dx = x0 - i_offset * dx
        # We want this to align with the new grid
        i_offset_new = int(np.round((self.x0 - x0_new) / self.dx)) + self.i_offset
        j_offset_new = int(np.round((self.y0 - y0_new) / self.dy)) + self.j_offset
        
        # Save old values before updating
        old_nx, old_ny = self.nx_active, self.ny_active
        old_i_offset, old_j_offset = self.i_offset, self.j_offset
        
        # Check if new grid fits in allocated space
        # We need indices from i_offset_new to i_offset_new + nx_new
        i_start = i_offset_new
        i_end = i_offset_new + nx_new
        j_start = j_offset_new
        j_end = j_offset_new + ny_new
        
        # If out of bounds, shift data to recenter in allocated array
        if i_start < 0 or i_end > self.nx_max or j_start < 0 or j_end > self.ny_max:
            # Check if it fits at all
            if nx_new > self.nx_max or ny_new > self.ny_max:
                print(f"Warning: New domain size ({nx_new}, {ny_new}) exceeds "
                      f"allocated space ({self.nx_max}, {self.ny_max})")
                return False
            
            # Shift data to recenter
            if self.verbose:
                print(f"  Shifting data: array indices [{i_start}:{i_end}, {j_start}:{j_end}] "
                      f"→ centered in [0:{self.nx_max}, 0:{self.ny_max}]")
            
            # Calculate shift to center the new domain
            i_shift = -i_start + (self.nx_max - nx_new) // 2
            j_shift = -j_start + (self.ny_max - ny_new) // 2
            
            # Copy old data to new position
            (xs, xe), (ys, ye) = self.da.getRanges()
            u_copy = np.zeros((self.nx_max, self.ny_max))
            
            with self.da.getVecArray(self.u) as u_array:
                # Read current data
                for i in range(xs, xe):
                    for j in range(ys, ye):
                        u_copy[i, j] = u_array[i, j]
                
                # Clear array with BC values
                for i in range(xs, xe):
                    for j in range(ys, ye):
                        u_array[i, j] = self.bc_value[j]
                
                # Write back shifted data (only from old active region)
                old_i_start = old_i_offset
                old_i_end = old_i_offset + old_nx
                old_j_start = old_j_offset
                old_j_end = old_j_offset + old_ny
                
                for i in range(max(xs, old_i_start), min(xe, old_i_end)):
                    for j in range(max(ys, old_j_start), min(ye, old_j_end)):
                        i_new = i + i_shift
                        j_new = j + j_shift
                        if 0 <= i_new < self.nx_max and 0 <= j_new < self.ny_max:
                            if xs <= i_new < xe and ys <= j_new < ye:
                                u_array[i_new, j_new] = u_copy[i, j]
            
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
        
        # Update active mask
        self.active_mask[:, :] = False
        self.active_mask[i_offset_new:i_offset_new+nx_new, 
                        j_offset_new:j_offset_new+ny_new] = True
        
        # Initialize new cells (cells in new domain but not in old domain)
        # Note: if we shifted data above, old_i_offset and old_j_offset are still the PRE-shift values
        # We need to account for the shift when checking overlap
        (xs, xe), (ys, ye) = self.da.getRanges()
        with self.da.getVecArray(self.u) as u_array:
            for i in range(max(xs, i_offset_new), min(xe, i_offset_new + nx_new)):
                for j in range(max(ys, j_offset_new), min(ye, j_offset_new + ny_new)):
                    # Physical coordinates of this cell
                    x_phys = x0_new + (i - i_offset_new + 0.5) * self.dx
                    y_phys = y0_new + (j - j_offset_new + 0.5) * self.dy
                    
                    # Check if this physical location was in the old domain
                    if not (self.x0 <= x_phys < self.x1 and self.y0 <= y_phys < self.y1):
                        # New cell: initialize to bc_value (if not already set by shift)
                        # Note: shifted cells already have their data, so check if cell was inactive
                        i_old_logical = int(np.round((x_phys - self.x0) / self.dx))
                        j_old_logical = int(np.round((y_phys - self.y0) / self.dy))
                        
                        if not (0 <= i_old_logical < old_nx and 0 <= j_old_logical < old_ny):
                            u_array[i, j] = self.bc_value[j]
            
            # Set all inactive cells to bc_value
            for i in range(xs, xe):
                for j in range(ys, ye):
                    if not self.active_mask[i, j]:
                        u_array[i, j] = self.bc_value[j]
        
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
        
    def degrade_x_resolution(self, factor=2):
        """
        Degrade (coarsen) x-resolution by specified factor.
        Requires reinitialization as dx changes.
        
        Parameters
        ----------
        factor : int, optional
            Coarsening factor (must be power of 2: 2, 4, 8, etc.). Default is 2.
        
        Returns
        -------
        u_coarse : ndarray
            Coarsened solution field
        """
        # Validate factor is a power of 2
        if factor < 1 or (factor & (factor - 1)) != 0:
            raise ValueError(f"factor must be a power of 2 (2, 4, 8, ...), got {factor}")
        
        if self.nx_active % factor != 0:
            raise ValueError(f"nx_active must be divisible by {factor} for degradation")
        
        # Extract current solution
        u_current = self.get_solution()
        
        # Coarsen by averaging groups of cells
        nx_new = self.nx_active // factor
        u_coarse = np.zeros((nx_new, self.ny_active))
        for i in range(nx_new):
            u_coarse[i, :] = np.mean(u_current[factor*i:factor*(i+1), :], axis=0)
        
        # Coarsen velocity field
        nx_max_new = self.nx_max // factor
        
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
        
        return u_coarse
        
    def rhs_function(self, ts, t, u, f):
        """RHS function with fixed boundary conditions."""
        self.da.globalToLocal(u, self.u_local)
        
        u_arr = self.da.getVecArray(self.u_local)
        f_arr = self.da.getVecArray(f)
        
        (xs, xe), (ys, ye) = self.da.getRanges()
        
        dx2_inv = 1.0 / (self.dx * self.dx)
        dy2_inv = 1.0 / (self.dy * self.dy)
        dx_inv = 1.0 / self.dx
        dy_inv = 1.0 / self.dy
        
        for i in range(xs, xe):
            for j in range(ys, ye):
                # Enforce BC at boundaries and inactive cells
                if (i == 0 or i == self.nx_max-1 or 
                    j == 0 or j == self.ny_max-1 or
                    not self.active_mask[i, j]):
                    f_arr[i, j] = 0.0
                    continue
                
                # Interior: compute advection-diffusion
                u_left = self.u_face[i, j]
                u_right = self.u_face[i+1, j]
                v_bottom = self.v_face[i, j]
                v_top = self.v_face[i, j+1]
                
                # First-order upwind advection (monotonicity-preserving)
                # Use velocity at cell center (average of faces)
                u_avg = 0.5 * (u_left + u_right)
                v_avg = 0.5 * (v_bottom + v_top)
                
                if u_avg > 0:
                    du_dx = (u_arr[i, j] - u_arr[i-1, j]) * dx_inv
                else:
                    du_dx = (u_arr[i+1, j] - u_arr[i, j]) * dx_inv
                    
                if v_avg > 0:
                    du_dy = (u_arr[i, j] - u_arr[i, j-1]) * dy_inv
                else:
                    du_dy = (u_arr[i, j+1] - u_arr[i, j]) * dy_inv
                
                advection_x = -u_avg * du_dx
                advection_y = -v_avg * du_dy
                
                diffusion_x = self.Dx * (u_arr[i+1, j] - 2*u_arr[i, j] + u_arr[i-1, j]) * dx2_inv
                diffusion_y = self.Dy * (u_arr[i, j+1] - 2*u_arr[i, j] + u_arr[i, j-1]) * dy2_inv
                
                f_arr[i, j] = advection_x + advection_y + diffusion_x + diffusion_y
                
        f.assemble()
        
    def ifunction(self, ts, t, u, udot, f):
        """Implicit function: F = udot - RHS."""
        rhs = self.da.createGlobalVec()
        self.rhs_function(ts, t, u, rhs)
        f.waxpy(-1.0, rhs, udot)
        rhs.destroy()
        
    def ijacobian(self, ts, t, u, udot, shift, J, P):
        """
        Jacobian with fixed boundaries.
        Uses centered differences for smoother Newton convergence,
        even though RHS uses upwind. This is a common linearization approach.
        """
        (xs, xe), (ys, ye) = self.da.getRanges()
        
        dx2_inv = 1.0 / (self.dx * self.dx)
        dy2_inv = 1.0 / (self.dy * self.dy)
        dx_inv = 1.0 / (2.0 * self.dx)
        dy_inv = 1.0 / (2.0 * self.dy)
        
        row = PETSc.Mat.Stencil()
        col = PETSc.Mat.Stencil()
        
        for i in range(xs, xe):
            for j in range(ys, ye):
                row.i = i
                row.j = j
                
                # Boundaries and inactive cells: identity
                if (i == 0 or i == self.nx_max-1 or 
                    j == 0 or j == self.ny_max-1 or
                    not self.active_mask[i, j]):
                    col.i = i
                    col.j = j
                    P.setValueStencil(row, col, shift)
                    continue
                
                # Interior cells - centered difference Jacobian (smoother for Newton)
                u_left = self.u_face[i, j]
                u_right = self.u_face[i+1, j]
                v_bottom = self.v_face[i, j]
                v_top = self.v_face[i, j+1]
                
                u_avg = 0.5 * (u_left + u_right)
                v_avg = 0.5 * (v_bottom + v_top)
                
                # Diagonal: shift + diffusion
                diag = shift + 2*self.Dx*dx2_inv + 2*self.Dy*dy2_inv
                
                # Off-diagonal: advection (centered) + diffusion
                val_left = -u_avg * dx_inv - self.Dx*dx2_inv
                val_right = u_avg * dx_inv - self.Dx*dx2_inv
                val_bottom = -v_avg * dy_inv - self.Dy*dy2_inv
                val_top = v_avg * dy_inv - self.Dy*dy2_inv
                
                # Set stencil
                col.i, col.j = i, j
                P.setValueStencil(row, col, diag)
                
                col.i, col.j = i-1, j
                P.setValueStencil(row, col, val_left)
                
                col.i, col.j = i+1, j
                P.setValueStencil(row, col, val_right)
                
                col.i, col.j = i, j-1
                P.setValueStencil(row, col, val_bottom)
                
                col.i, col.j = i, j+1
                P.setValueStencil(row, col, val_top)
                
        P.assemble()
        if J != P:
            J.assemble()
        return True
        
    def get_solution(self):
        """Extract current solution from active region."""
        u_out = np.zeros((self.nx_active, self.ny_active))
        (xs, xe), (ys, ye) = self.da.getRanges()
        
        with self.da.getVecArray(self.u) as u_arr:
            i_start = self.i_offset
            i_end = self.i_offset + self.nx_active
            j_start = self.j_offset
            j_end = self.j_offset + self.ny_active
            
            for i in range(max(xs, i_start), min(xe, i_end)):
                for j in range(max(ys, j_start), min(ye, j_end)):
                    u_out[i - i_start, j - j_start] = u_arr[i, j]
        
        return u_out
        
    def solve(self, t0, tf, dt, adaptive=False, rtol=1e-3, atol=1e-6, dt_min=None, dt_max=None):
        """
        Solve advection-diffusion equation.
        
        Parameters
        ----------
        t0, tf : float
            Initial and final time
        dt : float
            Initial/fixed time step
        adaptive : bool, optional
            Use adaptive time-stepping (default False)
        rtol : float, optional
            Relative tolerance for adaptive stepping (default 1e-3)
        atol : float, optional
            Absolute tolerance for adaptive stepping (default 1e-6)
        dt_min : float, optional
            Minimum time step for adaptive stepping
        dt_max : float, optional
            Maximum time step for adaptive stepping
            
        Returns
        -------
        t_final : float
            Final time reached
        u_final : ndarray
            Solution on active grid
        """
        self.ts.setTime(t0)
        self.ts.setTimeStep(dt)
        self.ts.setMaxTime(tf)
        
        if adaptive:
            # Use interpolation to hit exact final time with adaptive stepping
            self.ts.setExactFinalTime(PETSc.TS.ExactFinalTime.INTERPOLATE)
            # Set tolerances for error control
            self.ts.setTolerances(rtol=rtol, atol=atol)
            # Optionally set time step bounds
            if dt_min is not None or dt_max is not None:
                hmin = dt_min if dt_min is not None else dt * 1e-6
                hmax = dt_max if dt_max is not None else dt * 1e3
                self.ts.setStepLimits(hmin=hmin, hmax=hmax)
        else:
            self.ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)
        
        self.ts.solve(self.u)
        
        t_final = self.ts.getTime()
        u_final = self.get_solution()
        
        return t_final, u_final
        
    def cleanup(self):
        """Destroy PETSc objects."""
        self._cleanup_petsc()


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    PETSc.Sys.popErrorHandler()
    
    print("=" * 70)
    print("Adaptive Grid 2D Advection-Diffusion Demo")
    print("=" * 70)
    
    # Initial grid
    nx, ny = 32, 32
    nx_max, ny_max = 128, 128  # Pre-allocate for future extension
    Lx, Ly = 10.0, 10.0
    
    # Create uniform flow
    u_face = np.ones((nx_max+1, ny_max)) * 1.0
    v_face = np.zeros((nx_max, ny_max+1))
    
    solver = AdaptiveAdvectionDiffusion2D(
        nx=nx, ny=ny, nx_max=nx_max, ny_max=ny_max,
        Lx=Lx, Ly=Ly, Dx=0.05, Dy=0.05,
        u_face=u_face, v_face=v_face,
        bc_value=0.0
    )
    
    # Gaussian IC
    def gaussian_ic(X, Y):
        return np.exp(-((X - 2.0)**2 + (Y - 5.0)**2) / 0.5)
    
    solver.set_initial_condition(gaussian_ic)
    
    # Solve initial period
    print("\n1. Initial solve on 32×32 grid...")
    print(f"   Domain: [{solver.x0:.1f}, {solver.x1:.1f}] × [{solver.y0:.1f}, {solver.y1:.1f}]")
    t1, u1 = solver.solve(t0=0.0, tf=1.0, dt=0.05)
    print(f"   t={t1:.2f}, solution range: [{u1.min():.3e}, {u1.max():.3e}]")
    
    # Extend domain to the right
    print("\n2. Extending domain to the right...")
    solver.extend_to_domain(x_extent=(0.0, 15.0), y_extent=(0.0, 10.0))
    t2, u2 = solver.solve(t0=t1, tf=2.0, dt=0.05)
    print(f"   t={t2:.2f}, solution range: [{u2.min():.3e}, {u2.max():.3e}]")
    
    # Shift domain left (shrink from right, extend to left)
    print("\n3. Shifting domain to the left...")
    solver.extend_to_domain(x_extent=(-2.0, 13.0), y_extent=(0.0, 10.0))
    t3, u3 = solver.solve(t0=t2, tf=3.0, dt=0.05)
    print(f"   t={t3:.2f}, solution range: [{u3.min():.3e}, {u3.max():.3e}]")
    
    # Shrink domain
    print("\n4. Shrinking domain...")
    solver.extend_to_domain(x_extent=(1.0, 9.0), y_extent=(2.0, 8.0))
    t4, u4 = solver.solve(t0=t3, tf=4.0, dt=0.05)
    print(f"   t={t4:.2f}, solution range: [{u4.min():.3e}, {u4.max():.3e}]")
    
    print("\n" + "=" * 70)
    print("✓ All adaptive grid operations completed successfully!")
    print("=" * 70)
    
    solver.cleanup()
