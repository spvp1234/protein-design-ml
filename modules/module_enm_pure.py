import numpy as np
import mdtraj as md
import os

def compute_gnm_instability(pdb_path: str):
    """
    Implements a Pure-Python Gaussian Network Model (GNM) to estimate protein instability.
    This replaces the need for ProDy by using linear algebra via NumPy.
    """
    print(f"Running Fast-Path ENM Screen...")
    try:
        traj = md.load(pdb_path)
        # Select C-alpha atoms
        ca_indices = traj.top.select('name CA')
        if len(ca_indices) == 0:
            return 0.0
        
        coords = traj.xyz[0, ca_indices, :]
        n_residues = len(ca_indices)
        
        # 1. Compute Distance Matrix
        # dist[i,j] is the distance between C-alpha i and j
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=-1))
        
        # 2. Build the Kirchhoff Matrix (Hessian)
        # Gamma_ij = -1 if dist < 10A, 0 otherwise
        # Gamma_ii = sum of all other Gamma_ij in that row
        cutoff = 10.0
        adj = (dist < cutoff).astype(float)
        np.fill_diagonal(adj, 0) # No self-loops
        
        gamma = -adj
        # Diagonal elements are the sum of connections
        np.fill_diagonal(gamma, np.sum(adj, axis=1))
        
        # 3. Solve for Fluctuations
        # The fluctuations are proportional to the pseudo-inverse of the Kirchhoff matrix
        # We use the Moore-Penrose pseudo-inverse (pinv) to handle the zero eigenvalue
        try:
            # For efficiency, we use the pseudo-inverse
            inv_gamma = np.linalg.pinv(gamma)
            # B-factors/Fluctuations are the diagonal of the inverse
            fluctuations = np.diag(inv_gamma)
            
            # The Instability Index is the variance of the predicted fluctuations
            # Higher variance usually indicates a more "unstable" or "dynamic" protein
            instability_score = np.std(fluctuations)
            return float(instability_score)
        except np.linalg.LinAlgError:
            return 0.0
            
    except Exception as e:
        print(f"ENM Error: {e}")
        return 0.0
