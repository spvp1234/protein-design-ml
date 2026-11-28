import mdtraj as md
import numpy as np

def extract_trajectory_features(pdb_path: str, dcd_path: str, breakpoint_index: int = None) -> dict:
    print(f"Extracting machine learning features from trajectory...")
    traj = md.load(dcd_path, top=pdb_path)

    # Align trajectory to the first frame to remove overall rotation/translation
    traj.superpose(traj, 0)

    # 1. Global structural drift (Mean and Max RMSD)
    backbone_idx = traj.top.select('backbone').astype(int)
    rmsd = md.rmsd(traj, traj, 0, atom_indices=backbone_idx)
    mean_rmsd = np.mean(rmsd)
    max_rmsd = np.max(rmsd)

    # 2. Per-residue flexibility (RMSF)
    rmsf = md.rmsf(traj, traj, 0, atom_indices=backbone_idx)
    mean_rmsf = np.mean(rmsf)
    max_rmsf = np.max(rmsf)

    # 3. Compactness (Radius of Gyration)
    rg = md.compute_rg(traj)
    mean_rg = np.mean(rg)
    std_rg = np.std(rg)

    # 4. Solvent Accessible Surface Area (SASA)
    sasa = md.shrake_rupley(traj)  # Shape: (n_frames, n_atoms)
    sasa_total_per_frame = sasa.sum(axis=1)
    mean_sasa = np.mean(sasa_total_per_frame)
    std_sasa = np.std(sasa_total_per_frame)

    # 5. Hydrogen Bond Count
    hbonds = md.baker_hubbard(traj, periodic=False)

    features = {
        "mean_rmsd": float(mean_rmsd),
        "max_rmsd": float(max_rmsd),
        "mean_rmsf": float(mean_rmsf),
        "max_rmsf": float(max_rmsf),
        "mean_rg": float(mean_rg),
        "std_rg": float(std_rg),
        "mean_sasa": float(mean_sasa),
        "std_sasa": float(std_sasa),
        "hbond_count": int(len(hbonds))
    }

    # --- TIER 1: JUNCTION-CENTRIC FEATURES ---
    if breakpoint_index is not None:
        try:
            if breakpoint_index >= traj.n_residues or breakpoint_index <= 0:
                breakpoint_index = traj.n_residues // 2

            # Define window: 10 residues before and after the breakpoint
            window_start = max(0, breakpoint_index - 10)
            window_end = min(traj.n_residues - 1, breakpoint_index + 10)

            # Local RMSF (flexibility at the junction)
            junction_backbone_indices = traj.top.select(f"backbone and resid {window_start} to {window_end}").astype(int)
            if len(junction_backbone_indices) > 0:
                local_rmsf = md.rmsf(traj, traj, 0, atom_indices=junction_backbone_indices)
                mean_local_rmsf = np.mean(local_rmsf)
            else:
                mean_local_rmsf = mean_rmsf

            # Local SASA (exposure at the junction)
            junction_atoms = traj.top.select(f"resid {window_start} to {window_end}").astype(int)
            if len(junction_atoms) > 0:
                local_sasa_vals = sasa[:, junction_atoms]
                mean_local_sasa = np.mean(local_sasa_vals)

                # Local Rg (compactness of the junction)
                junction_coords = traj.xyz[:, junction_atoms, :]
                junction_centers = np.mean(junction_coords, axis=1)[:, np.newaxis, :]
                dist_sq = np.sum((junction_coords - junction_centers)**2, axis=2)
                local_rg = np.sqrt(np.mean(dist_sq, axis=1))
                mean_local_rg = np.mean(local_rg)
            else:
                mean_local_sasa = 0.0
                mean_local_rg = 0.0

            # Ratios (The "Signal")
            features["junction_mean_rmsf"] = float(mean_local_rmsf)
            features["rmsf_ratio"] = float(mean_local_rmsf / mean_rmsf) if mean_rmsf != 0 else 0.0
            features["junction_mean_sasa"] = float(mean_local_sasa)
            features["sasa_ratio"] = float(mean_local_sasa / (mean_sasa / traj.n_atoms)) if mean_sasa != 0 else 0.0
            features["junction_mean_rg"] = float(mean_local_rg)

        except Exception as e:
            print(f"Warning: Could not calculate junction features: {e}")

    return features
