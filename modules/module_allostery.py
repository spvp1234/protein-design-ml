import mdtraj as md
import numpy as np
import os

def compute_dccm(pdb_path: str, dcd_path: str, breakpoint_index: int = None):
    """
    Computes the Dynamical Cross-Correlation Matrix (DCCM) for C-alpha atoms.
    Returns the coupling score between domains and the full matrix.
    """
    print(f"Computing Allosteric Rewiring (DCCM) analysis...")
    traj = md.load(dcd_path, top=pdb_path)
    traj.superpose(traj, 0)
    
    # Select C-alpha atoms
    ca_indices = traj.top.select('name CA')
    if len(ca_indices) == 0:
        print("No C-alpha atoms found. Skipping DCCM.")
        return None, None

    # Coordinates of C-alpha atoms: shape (n_frames, n_residues, 3)
    coords = traj.xyz[:, ca_indices, :]
    
    # 1. Calculate the mean position for each atom across the trajectory
    mean_coords = np.mean(coords, axis=0) # shape (n_residues, 3)
    
    # 2. Calculate displacements from the mean: Delta r = r(t) - <r>
    # Broadcast mean_coords to match coords shape
    displacements = coords - mean_coords[np.newaxis, :, :] # shape (n_frames, n_residues, 3)
    
    # 3. Compute the Correlation Matrix C_ij
    # Dot product of displacements for all pairs i, j across all frames
    # we can use matrix multiplication for efficiency
    # displacements is (F, N, 3). We want dot(disp_i, disp_j) summed over F.
    # Reshape to (F*N, 3) then multiply by its transpose? No, that's not right.
    
    # Correct approach: 
    # For each atom i, calculate the vector of its displacements across frames: (F, 3)
    # We want the dot product of these vectors for all pairs i, j.
    
    # flattened displacements: (n_residues, n_frames * 3)
    flat_disp = displacements.transpose(1, 0, 2).reshape(len(ca_indices), -1)
    
    # Normalize the vectors (Divide by sqrt of variance)
    # variance per atom = sum(dist^2)
    norms = np.sqrt(np.sum(flat_disp**2, axis=1))
    
    # Avoid division by zero
    norms[norms == 0] = 1.0
    
    # Normalized displacements
    norm_disp = flat_disp / norms[:, np.newaxis]
    
    # Correlation Matrix: C = norm_disp @ norm_disp.T
    correlation_matrix = np.dot(norm_disp, norm_disp.T)
    
    # 4. Calculate Inter-Domain Coupling Score
    coupling_score = 0.0
    if breakpoint_index is not None:
        # Partner A: residues before breakpoint, Partner B: after
        # ca_indices maps to residue indices
        # Find the index in the ca_indices array that corresponds to the breakpoint
        # Simplified: split the correlation matrix into quadrants
        mid = breakpoint_index if (0 < breakpoint_index < len(ca_indices)) else len(ca_indices) // 2
        
        # Extract the quadrant representing Partner A vs Partner B
        # Rows: Partner A, Cols: Partner B
        coupling_block = correlation_matrix[:mid, mid:]
        
        if coupling_block.size > 0:
            # We take the average absolute correlation to measure total coupling strength
            coupling_score = np.mean(np.abs(coupling_block))
    else:
        # For controls, we can't calculate inter-domain coupling
        coupling_score = 0.0

    return float(coupling_score), correlation_matrix
