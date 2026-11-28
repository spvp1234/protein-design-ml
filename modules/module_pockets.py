import mdtraj as md
import numpy as np
import os

def analyze_cryptic_pockets(pdb_path: str, dcd_path: str, breakpoint_index: int = None):
    """
    Identifies cryptic pockets by analyzing void volumes near the fusion junction.
    Returns the maximum pocket volume found and the percentage of frames where it's open.
    """
    print(f"Mining for cryptic pockets near the junction...")
    traj = md.load(dcd_path, top=pdb_path)
    
    if breakpoint_index is None:
        return 0.0, 0.0

    # 1. Define the Search Zone (15A sphere around the breakpoint)
    # Get the C-alpha of the breakpoint residue
    try:
        ca_indices = traj.top.select('name CA')
        if len(ca_indices) == 0:
            return 0.0, 0.0
        if breakpoint_index >= len(ca_indices):
            breakpoint_index = len(ca_indices) // 2
        
        target_ca_idx = ca_indices[breakpoint_index]
    except Exception as e:
        print(f"Error defining pocket search zone: {e}")
        return 0.0, 0.0

    # 2. Distance-Based Void Analysis across sampled frames
    volumes = []
    frame_indices = np.linspace(0, len(traj) - 1, min(50, len(traj)), dtype=int)
    
    sphere_radius = 15.0  # Angstroms
    sphere_vol = (4/3) * np.pi * (sphere_radius**3)
    mean_vdw_radius = 1.7  # Angstroms
    single_atom_vol = (4/3) * np.pi * (mean_vdw_radius**3)
    
    for frame in frame_indices:
        # Convert MDTraj coordinates from nanometers to Angstroms
        frame_coords_angstrom = traj.xyz[frame] * 10.0
        bp_coord = frame_coords_angstrom[target_ca_idx]
        
        # Euclidean distances of all atoms from breakpoint C-alpha
        dists = np.linalg.norm(frame_coords_angstrom - bp_coord, axis=1)
        atoms_in_sphere = np.sum(dists <= sphere_radius)
        
        if atoms_in_sphere == 0:
            volumes.append(0.0)
            continue
            
        atom_vol = atoms_in_sphere * single_atom_vol
        void_vol = max(0.0, sphere_vol - atom_vol)
        volumes.append(void_vol)

    # 3. Metrics
    # max_pocket_vol: The largest void found
    max_vol = np.max(volumes) if volumes else 0.0
    
    # pocket_persistence: % of frames where the void is significantly larger than average
    avg_vol = np.mean(volumes) if volumes else 0.0
    persistence = np.mean([1 if v > avg_vol * 1.2 else 0 for v in volumes]) if volumes and avg_vol > 0 else 0.0

    return float(max_vol), float(persistence)
