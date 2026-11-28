import os
import pandas as pd
import numpy as np
from modules.module_protein_names import resolve_protein_name
from modules.module_train_model import train_classifier

MASTER_CSV_PATH = "outputs/master_dataset.csv"
OUTPUT_BASE_DIR = "outputs"

def extract_plddt_from_pdb(pdb_path: str, breakpoint_index: int = None):
    """Extracts mean pLDDT and junction pLDDT drop from an ESMFold / PDB file."""
    if not os.path.exists(pdb_path):
        return 0.70, 0.70, 0.0

    ca_plddts = []
    try:
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    try:
                        bfactor = float(line[60:66].strip())
                        # If scaled 0-100, normalize to 0-1
                        if bfactor > 1.0:
                            bfactor = bfactor / 100.0
                        ca_plddts.append(bfactor)
                    except ValueError:
                        continue
    except Exception:
        return 0.70, 0.70, 0.0

    if not ca_plddts:
        return 0.70, 0.70, 0.0

    mean_plddt = float(np.mean(ca_plddts))

    if breakpoint_index is not None and 0 < breakpoint_index < len(ca_plddts):
        start = max(0, breakpoint_index - 10)
        end = min(len(ca_plddts), breakpoint_index + 10)
        junction_plddt = float(np.mean(ca_plddts[start:end]))
        plddt_drop = float(max(0.0, mean_plddt - junction_plddt))
    else:
        junction_plddt = mean_plddt
        plddt_drop = 0.0

    return mean_plddt, junction_plddt, plddt_drop

def main():
    print("[*] Enriching master_dataset.csv with protein names and pLDDT features...")
    if not os.path.exists(MASTER_CSV_PATH):
        print(f"[!] {MASTER_CSV_PATH} not found.")
        return

    df = pd.read_csv(MASTER_CSV_PATH)
    print(f"[+] Loaded {len(df)} entries from master dataset.")

    # 1. Resolve human-readable protein names
    protein_names = []
    mean_plddts = []
    junction_plddts = []
    plddt_drops = []

    for _, row in df.iterrows():
        cid = str(row["variant_id"]).strip()
        name = resolve_protein_name(cid)
        protein_names.append(name)

        # Locate PDB file
        protein_dir = os.path.join(OUTPUT_BASE_DIR, cid)
        pdb_path = None
        if os.path.exists(protein_dir):
            files = os.listdir(protein_dir)
            esm_f = next((f for f in files if f.endswith("_esmfold.pdb")), None)
            fixed_f = next((f for f in files if f.endswith("_fixed.pdb") or f == "fixed_structure.pdb"), None)
            any_pdb = next((f for f in files if f.endswith(".pdb")), None)
            chosen = esm_f or fixed_f or any_pdb
            if chosen:
                pdb_path = os.path.join(protein_dir, chosen)

        bp_idx = 200 if ("-" in cid and int(row.get("label", 0)) == 1) else None
        m_plddt, j_plddt, drop = extract_plddt_from_pdb(pdb_path, bp_idx)
        mean_plddts.append(m_plddt)
        junction_plddts.append(j_plddt)
        plddt_drops.append(drop)

    # Insert columns
    df["protein_name"] = protein_names
    df["mean_plddt"] = mean_plddts
    df["junction_mean_plddt"] = junction_plddts
    df["plddt_drop"] = plddt_drops

    # Reorder columns so variant_id, protein_name, label are at the front
    cols = ["variant_id", "protein_name", "label"] + [c for c in df.columns if c not in ["variant_id", "protein_name", "label"]]
    df = df[cols]

    df.to_csv(MASTER_CSV_PATH, index=False)
    print(f"[+] Successfully saved enriched dataset to {MASTER_CSV_PATH} with {len(df.columns)} columns.")

    # 2. Re-train models and generate all statistical plots
    print("\n[*] Retraining models and generating statistical graphs...")
    train_classifier()

if __name__ == "__main__":
    main()
