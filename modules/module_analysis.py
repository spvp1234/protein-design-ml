import os
import mdtraj as md
import matplotlib.pyplot as plt

def compute_and_plot_rmsd(variant_id: str, pdb_path: str, dcd_path: str, output_dir: str):
    print(f"Computing quantitative RMSD trajectory analysis for {variant_id}...")
    
    # Load trajectory and topology using MDTraj
    traj = md.load(dcd_path, top=pdb_path)
    traj.image_molecules(inplace=True)
    # Align trajectory to the first frame to remove overall rotation/translation
    traj.superpose(traj, 0)
    
    # Calculate RMSD for backbone atoms over time
    rmsd = md.rmsd(traj, traj, 0, atom_indices=traj.top.select('backbone'))
    time_ns = traj.time / 1000.0  # Convert picoseconds to nanoseconds
    
    # Generate publication-style plot
    plt.figure(figsize=(8, 4), dpi=300)
    plt.plot(time_ns, rmsd * 10, color='#1f77b4', lw=1.5, label='Backbone RMSD')
    plt.title(f'Structural Stability Analysis: {variant_id}', fontsize=12, fontweight='bold')
    plt.xlabel('Simulation Time (ns)', fontsize=10)
    plt.ylabel(r'RMSD ($\AA$)', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"{variant_id}_rmsd_plot.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"RMSD analysis complete. Plot saved to {plot_path}")