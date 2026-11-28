import os
import sys
from pdbfixer import PDBFixer
import openmm
import openmm.app
from openmm.app import PDBFile, ForceField, Modeller, Simulation, DCDReporter, StateDataReporter, NoCutoff, HBonds
from openmm import LangevinMiddleIntegrator
from openmm.unit import picosecond, kelvin, nanometer, femtoseconds

def run_md_simulation(variant_id: str, pdb_path: str, output_dir: str, config: dict):
    print(f"\n[{variant_id}] Setting up Implicit Solvent OpenMM Simulation...")
    
    steps = config.get("simulation_steps", 50000)
    temp_k = config.get("temperature_kelvin", 310)
    report_interval = config.get("report_interval", 1000) # Report live every 1000 steps
    
    # 1. Topology Preparation
    fixer = PDBFixer(filename=pdb_path)
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    
    # 2. Force Field Assignment
    forcefield = ForceField('amber14-all.xml', 'implicit/gbn2.xml')
    modeller = Modeller(fixer.topology, fixer.positions)
    
    fixed_pdb_path = os.path.join(output_dir, f"{variant_id}_fixed.pdb")
    with open(fixed_pdb_path, 'w') as f:
        PDBFile.writeFile(modeller.topology, modeller.positions, f)
    
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=HBonds)
    integrator = LangevinMiddleIntegrator(temp_k * kelvin, 1 / picosecond, 2.0 * femtoseconds)
    
    # 3. Platform Detection
    platform = None
    platform_name = config.get("openmm_platform", "AUTO").upper()
    
    if platform_name != "AUTO":
        try:
            platform = openmm.Platform.getPlatformByName(platform_name)
        except Exception:
            pass

    if platform is None:
        for p_name in ['CUDA', 'OpenCL', 'CPU']:
            try:
                platform = openmm.Platform.getPlatformByName(p_name)
                print(f"[{variant_id}] Active Accelerator: {p_name}")
                break
            except Exception:
                continue

    if platform and platform.getName() in ['CUDA', 'OpenCL']:
        simulation = Simulation(modeller.topology, system, integrator, platform, {'Precision': 'mixed'})
    elif platform:
        simulation = Simulation(modeller.topology, system, integrator, platform)
    else:
        simulation = Simulation(modeller.topology, system, integrator)
        
    simulation.context.setPositions(modeller.positions)
    
    # 4. Energy Minimization
    print(f"[{variant_id}] Minimizing energy...")
    simulation.minimizeEnergy()
    
    # 5. Live Simulation Reporters
    dcd_path = os.path.join(output_dir, f"{variant_id}_trajectory.dcd")
    simulation.reporters.append(DCDReporter(dcd_path, report_interval))
    
    # Live stdout reporter (prints % complete, speed, and time remaining)
    simulation.reporters.append(StateDataReporter(
        sys.stdout, 
        report_interval, 
        step=True, 
        progress=True, 
        remainingTime=True, 
        speed=True, 
        totalSteps=steps,
        separator=' | '
    ))
    
    print(f"[{variant_id}] Running {steps} MD steps...")
    simulation.step(steps)
    sys.stdout.flush()
    print(f"\n[{variant_id}] MD Trajectory Complete -> {dcd_path}")
    
    return fixed_pdb_path, dcd_path