"""
predict.py — OncoFusion AI Inference Script
===========================================
Usage:
    python predict.py --gene_a ACTN4 --gene_b ACTN1 --sequence MAQIYNFNY...
    python predict.py --csv_file path/to/variants.csv

Output (JSON on stdout):
    Single mode:
        {
            "variant_id": "ACTN4-ACTN1",
            "prediction": "ONCOGENIC_DRIVER",
            "oncogenic_probability": 0.97,
            "benign_probability": 0.03,
            "features": { ... }
        }

    Batch mode:
        [
            {
                "variant_id": "ACTN4-ACTN1",
                "prediction": "ONCOGENIC_DRIVER",
                "oncogenic_probability": 0.97,
                "benign_probability": 0.03,
                "features": { ... }
            },
            ...
        ]

Training vs Inference:
    - Training mode  : python main.py  (runs MD simulation → feature extraction → model fit)
    - Enrich+Retrain : python enrich_and_train.py  (add pLDDT/names → retrain ensemble)
    - Inference mode : python predict.py  (ESMFold only → lightweight feature estimate → classify)

    Inference does NOT run full MD. It uses ESMFold structure + GNM to estimate biophysical
    features, then passes them through the saved ensemble. Results are approximate — full MD
    will always be more accurate for borderline cases.
"""

import os
import sys
import json
import argparse
import tempfile
import warnings
import traceback
import pandas as pd

import numpy as np
import joblib

warnings.filterwarnings("ignore")

ENSEMBLE_MODEL_PATH = os.path.join("outputs", "ensemble_model.pkl")
METRICS_JSON_PATH   = os.path.join("outputs", "model_metrics.json")
OUTPUT_BASE_DIR     = "outputs"

# Feature column order must match training
FEATURE_COLUMNS = [
    "mean_rmsd", "max_rmsd", "mean_rmsf", "max_rmsf",
    "mean_rg", "std_rg", "mean_sasa", "std_sasa",
    "hbond_count", "junction_mean_rmsf", "rmsf_ratio",
    "junction_mean_sasa", "sasa_ratio", "junction_mean_rg",
    "inter_domain_coupling", "max_pocket_vol", "pocket_persistence",
    "enm_instability",
    # pLDDT columns (if model was trained with them)
    "mean_plddt", "junction_mean_plddt", "plddt_drop",
]


# ============================================================
# STEP 1: ESMFold structure prediction
# ============================================================
def fold_sequence(variant_id: str, sequence: str) -> str:
    """Folds the sequence via ESMFold API. Returns path to saved PDB file."""
    import requests

    out_dir = os.path.join(OUTPUT_BASE_DIR, variant_id)
    os.makedirs(out_dir, exist_ok=True)
    pdb_path = os.path.join(out_dir, f"{variant_id}_esmfold.pdb")

    if os.path.exists(pdb_path):
        print(f"[+] Using cached ESMFold structure: {pdb_path}", file=sys.stderr)
        return pdb_path

    print(f"[*] Folding sequence via ESMFold API ({len(sequence)} aa)...", file=sys.stderr)
    # ESMFold trims to 400 aa for very long sequences
    seq_to_fold = sequence[:400] if len(sequence) > 400 else sequence

    try:
        resp = requests.post(
            "https://api.esmatlas.com/foldSequence/v1/pdb/",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data=seq_to_fold,
            timeout=120
        )
        resp.raise_for_status()
        with open(pdb_path, 'w') as f:
            f.write(resp.text)
        print(f"[+] ESMFold structure saved to {pdb_path}", file=sys.stderr)
        return pdb_path
    except Exception as e:
        print(f"[!] ESMFold API failed: {e}", file=sys.stderr)
        return None


# ============================================================
# STEP 2: Extract pLDDT from ESMFold B-factors
# ============================================================
def extract_plddt(pdb_path: str, breakpoint_index: int):
    """Reads CA B-factors (pLDDT) from PDB."""
    ca_plddts = []
    try:
        with open(pdb_path) as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    try:
                        b = float(line[60:66].strip())
                        if b > 1.0:
                            b /= 100.0
                        ca_plddts.append(b)
                    except ValueError:
                        continue
    except Exception:
        return 0.70, 0.70, 0.0

    if not ca_plddts:
        return 0.70, 0.70, 0.0

    mean_plddt = float(np.mean(ca_plddts))
    bp = min(breakpoint_index, len(ca_plddts) - 1)
    start = max(0, bp - 10)
    end   = min(len(ca_plddts), bp + 10)
    j_plddt = float(np.mean(ca_plddts[start:end]))
    drop = float(max(0.0, mean_plddt - j_plddt))
    return mean_plddt, j_plddt, drop


# ============================================================
# STEP 3: GNM instability estimate (no MD needed)
# ============================================================
def gnm_instability_from_pdb(pdb_path: str) -> float:
    """Lightweight GNM instability estimate using ProDy or MDTraj CA positions."""
    try:
        import mdtraj as md
        traj = md.load(pdb_path)
        ca_idx = traj.top.select("name CA").astype(int)
        if len(ca_idx) < 4:
            return 0.0
        coords = traj.xyz[0, ca_idx, :] * 10.0  # nm -> Angstrom

        # Build contact matrix (Kirchhoff) within 7.3 A cutoff
        n = len(coords)
        diffs = coords[:, None, :] - coords[None, :, :]
        dists = np.sqrt((diffs**2).sum(axis=-1))
        kirchhoff = np.zeros((n, n))
        cutoff = 7.3
        for i in range(n):
            for j in range(i+1, n):
                if dists[i, j] < cutoff:
                    kirchhoff[i, j] -= 1
                    kirchhoff[j, i] -= 1
                    kirchhoff[i, i] += 1
                    kirchhoff[j, j] += 1

        eigvals = np.linalg.eigvalsh(kirchhoff)
        nonzero = eigvals[eigvals > 1e-6]
        if len(nonzero) == 0:
            return 0.0
        # Instability ~ variance of slowest modes (inverse of lowest non-zero eigenvalue)
        instability = float(1.0 / nonzero[0])
        return min(instability, 50.0)  # cap at 50 for normalisation
    except Exception as e:
        print(f"[!] GNM failed: {e}", file=sys.stderr)
        return 0.0


# ============================================================
# STEP 4: Estimate structural features from ESMFold PDB
# ============================================================
def estimate_features_from_pdb(pdb_path: str, breakpoint_index: int) -> dict:
    """
    Estimate biophysical features from an ESMFold PDB without running MD.
    Values are approximations based on static structure.
    Junction features are estimated from the local region around the breakpoint.
    """
    features = {col: 0.0 for col in FEATURE_COLUMNS}

    try:
        import mdtraj as md

        traj = md.load(pdb_path)
        n_res = traj.n_residues
        bp = min(max(1, breakpoint_index), n_res - 1)

        ca_idx = traj.top.select("name CA").astype(int)

        # --- RMSF proxy: B-factor from PDB (if ESMFold, it's pLDDT → proxy for local flexibility)
        # High pLDDT = rigid, low = flexible. Flexibility ~ 1 - pLDDT
        b_factors = []
        with open(pdb_path) as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    try:
                        b = float(line[60:66].strip())
                        if b > 1.0:
                            b /= 100.0
                        b_factors.append(b)
                    except ValueError:
                        continue
        if b_factors:
            flex = [1.0 - b for b in b_factors]  # flexibility proxy
            features["mean_rmsf"] = float(np.mean(flex))
            features["max_rmsf"] = float(np.max(flex))

            # Junction flexibility
            start = max(0, bp - 10)
            end   = min(len(flex), bp + 10)
            j_flex = flex[start:end]
            if j_flex:
                features["junction_mean_rmsf"] = float(np.mean(j_flex))
                features["rmsf_ratio"] = (features["junction_mean_rmsf"] / max(features["mean_rmsf"], 1e-6))

        # --- Radius of gyration
        rg_val = md.compute_rg(traj)
        features["mean_rg"] = float(np.mean(rg_val)) * 10.0  # nm -> Angstrom
        features["std_rg"]  = 0.0  # static structure

        # --- SASA
        sasa = md.shrake_rupley(traj, mode='residue')
        features["mean_sasa"] = float(np.mean(sasa))
        features["std_sasa"]  = float(np.std(sasa))
        j_sasa = sasa[0, max(0, bp-10):min(n_res, bp+10)]
        if len(j_sasa) > 0:
            features["junction_mean_sasa"] = float(np.mean(j_sasa))
            features["sasa_ratio"] = (features["junction_mean_sasa"] / max(features["mean_sasa"], 1e-6))

        # --- Junction Rg
        if len(ca_idx) > 0:
            bp_ca = min(bp, len(ca_idx) - 1)
            start_ca = max(0, bp_ca - 10)
            end_ca   = min(len(ca_idx), bp_ca + 10)
            j_ca = ca_idx[start_ca:end_ca]
            if len(j_ca) >= 2:
                j_traj = traj.atom_slice(j_ca)
                j_rg = md.compute_rg(j_traj)
                features["junction_mean_rg"] = float(np.mean(j_rg)) * 10.0

        # --- Hydrogen bonds (estimated)
        try:
            hbonds = md.baker_hubbard(traj, exclude_water=True)
            features["hbond_count"] = float(len(hbonds))
        except Exception:
            features["hbond_count"] = 0.0

        # --- RMSD (static = 0; set small baseline)
        features["mean_rmsd"] = 0.01
        features["max_rmsd"]  = 0.02

        # --- Allosteric coupling (DCCM cross-correlation)
        # Estimate from positional covariance of domain A vs B in static structure
        # For static structure this is 0 (no dynamics) — set to a small proximity-based proxy
        if len(ca_idx) >= 2 and 0 < bp < len(ca_idx):
            domain_a = traj.xyz[0, ca_idx[:bp], :]
            domain_b = traj.xyz[0, ca_idx[bp:], :]
            # Mean distance between domain A center and domain B center
            center_a = domain_a.mean(axis=0)
            center_b = domain_b.mean(axis=0)
            inter_dist = np.linalg.norm(center_a - center_b) * 10.0  # Angstrom
            # Coupling proxy: inverse of inter-domain distance (normalised)
            features["inter_domain_coupling"] = float(np.clip(5.0 / max(inter_dist, 1.0), 0, 1))
        else:
            features["inter_domain_coupling"] = 0.0

        # --- Pocket volume (estimated as max SASA residue neighbourhood)
        if len(sasa[0]) > 0:
            features["max_pocket_vol"] = float(np.max(sasa[0]) * 50.0)  # rough proxy in Å³
            features["pocket_persistence"] = 0.5  # unknown from static

        # --- GNM instability
        features["enm_instability"] = gnm_instability_from_pdb(pdb_path)

        # --- pLDDT
        m_p, j_p, drop = extract_plddt(pdb_path, bp)
        features["mean_plddt"]         = m_p
        features["junction_mean_plddt"] = j_p
        features["plddt_drop"]          = drop

    except Exception as e:
        print(f"[!] Feature extraction error: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

    return features


# ============================================================
# STEP 5: Load model and predict
# ============================================================
def classify(features: dict) -> dict:
    """Run the saved ensemble model on extracted features."""
    if not os.path.exists(ENSEMBLE_MODEL_PATH):
        raise FileNotFoundError(f"Ensemble model not found at {ENSEMBLE_MODEL_PATH}. "
                                f"Run `python enrich_and_train.py` first.")

    model = joblib.load(ENSEMBLE_MODEL_PATH)

    # Check which feature columns the model was trained on
    if hasattr(model, "estimators_"):
        # VotingClassifier — get feature names from first estimator
        sub_model = model.estimators_[0]
    else:
        sub_model = model

    try:
        trained_features = list(sub_model.feature_names_in_)
    except AttributeError:
        # Fallback: use all known features
        trained_features = FEATURE_COLUMNS

    # Build feature vector aligned to training columns
    feat_vec = np.array([[features.get(col, 0.0) for col in trained_features]], dtype=np.float32)

    proba = model.predict_proba(feat_vec)[0]
    pred  = model.predict(feat_vec)[0]

    # proba[1] = oncogenic probability
    oncogenic_prob = float(proba[1])
    label = "ONCOGENIC_DRIVER" if pred == 1 else "BENIGN_CONTROL"

    return {
        "prediction": label,
        "oncogenic_probability": round(oncogenic_prob, 4),
        "benign_probability": round(float(proba[0]), 4),
        "features_used": trained_features,
        "features": {col: round(float(features.get(col, 0.0)), 6) for col in trained_features}
    }


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="OncoFusion AI — Inference Mode")
    parser.add_argument("--gene_a",   help="Gene A symbol (N-terminus)")
    parser.add_argument("--gene_b",   help="Gene B symbol (C-terminus)")
    parser.add_argument("--sequence", help="Full amino acid sequence (single-letter)")
    parser.add_argument("--csv_file", help="Path to CSV file with variants for batch prediction (requires variant_id and fusion_sequence columns)")
    args = parser.parse_args()

    # Determine mode: single prediction or batch prediction
    if args.csv_file:
        # Batch prediction mode
        if not os.path.exists(args.csv_file):
            print(f"[!] CSV file not found: {args.csv_file}", file=sys.stderr)
            sys.exit(1)

        print(f"\n{'='*60}", file=sys.stderr)
        print(f" ONCOFUSION AI — BATCH INFERENCE MODE", file=sys.stderr)
        print(f"{'='*60}\n", file=sys.stderr)

        # Read the CSV file
        try:
            df = pd.read_csv(args.csv_file)
        except Exception as e:
            print(f"[!] Error reading CSV file: {e}", file=sys.stderr)
            sys.exit(1)

        # Validate required columns
        required_columns = ['variant_id', 'fusion_sequence']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"[!] CSV file missing required columns: {missing_columns}", file=sys.stderr)
            print(f"[!] Required columns: {required_columns}", file=sys.stderr)
            sys.exit(1)

        # Process each variant
        results = []
        total_variants = len(df)

        print(f"[*] Processing {total_variants} variants from {args.csv_file}...", file=sys.stderr)

        for idx, row in df.iterrows():
            variant_id = str(row['variant_id']).strip()
            sequence   = str(row['fusion_sequence']).strip().upper()

            if not variant_id or not sequence:
                print(f"[!] Skipping row {idx+1}: missing variant_id or fusion_sequence", file=sys.stderr)
                continue

            print(f"[*] Processing {variant_id} ({idx+1}/{total_variants})", file=sys.stderr)

            # 1. Fold
            pdb_path = fold_sequence(variant_id, sequence)
            if pdb_path is None:
                error_result = {
                    "variant_id": variant_id,
                    "prediction": "ERROR",
                    "oncogenic_probability": None,
                    "benign_probability": None,
                    "error": "ESMFold API failed. Check your internet connection or sequence validity."
                }
                results.append(error_result)
                continue

            # 2. Extract features
            breakpoint = len(sequence) // 2  # estimate: midpoint of sequence
            features = estimate_features_from_pdb(pdb_path, breakpoint)

            # 3. Classify
            try:
                result = classify(features)
                result["variant_id"] = variant_id
                result["sequence_length"] = len(sequence)
                result["note"] = (
                    "Inference uses ESMFold static structure only (no MD). "
                    "Run python main.py for full MD-based feature extraction."
                )
                results.append(result)
            except Exception as e:
                error_result = {
                    "variant_id": variant_id,
                    "prediction": "ERROR",
                    "oncogenic_probability": None,
                    "benign_probability": None,
                    "error": f"Classification failed: {str(e)}"
                }
                results.append(error_result)

        # Output results as JSON array
        print(json.dumps(results))

        print(f"\n[+] Batch prediction complete: {len(results)} variants processed", file=sys.stderr)

    elif args.gene_a and args.gene_b and args.sequence:
        # Single prediction mode (original behavior)
        variant_id = f"{args.gene_a.upper()}-{args.gene_b.upper()}"
        sequence   = args.sequence.strip().upper()
        breakpoint = len(sequence) // 2  # estimate: midpoint of sequence

        print(f"\n{'='*55}", file=sys.stderr)
        print(f" ONCOFUSION AI — INFERENCE MODE", file=sys.stderr)
        print(f" Target: {variant_id}  |  Sequence length: {len(sequence)} aa", file=sys.stderr)
        print(f"{'='*55}\n", file=sys.stderr)

        # 1. Fold
        pdb_path = fold_sequence(variant_id, sequence)
        if pdb_path is None:
            error_result = {
                "variant_id": variant_id,
                "prediction": "ERROR",
                "oncogenic_probability": None,
                "benign_probability": None,
                "error": "ESMFold API failed. Check your internet connection or sequence validity."
            }
            print(json.dumps(error_result))
            sys.exit(1)

        # 2. Extract features
        print(f"[*] Extracting biophysical features from static ESMFold structure...", file=sys.stderr)
        features = estimate_features_from_pdb(pdb_path, breakpoint)
        print(f"[+] Feature extraction complete.", file=sys.stderr)

        # 3. Classify
        print(f"[*] Running ensemble model prediction...", file=sys.stderr)
        result = classify(features)
        result["variant_id"] = variant_id
        result["sequence_length"] = len(sequence)
        result["note"] = (
            "Inference uses ESMFold static structure only (no MD). "
            "Run python main.py for full MD-based feature extraction."
        )

        # Output JSON (parseable by app.py subprocess call)
        print(f"\n[+] Prediction complete: {result['prediction']} "
              f"(oncogenic prob = {result['oncogenic_probability']:.4f})", file=sys.stderr)

        print(json.dumps(result))

    else:
        # Invalid arguments
        print("[!] Error: Either provide --csv_file for batch prediction OR --gene_a, --gene_b, and --sequence for single prediction.", file=sys.stderr)
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()