import os
import time
import yaml
import pandas as pd
import numpy as np
import random
import requests
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from tqdm import tqdm

from modules.module_esm_af3 import process_structures
from modules.module_md import run_md_simulation
from modules.module_features import extract_trajectory_features
from modules.module_ml import log_features_to_dataset
from modules.module_train_model import train_classifier
from modules.module_data_utils import get_variant_data
from modules.module_external_fetch import fetch_sequence_from_uniprot
from modules.module_allostery import compute_dccm
from modules.module_pockets import analyze_cryptic_pockets
from modules.module_enm_pure import compute_gnm_instability

CANDIDATE_PATH = r"inputs/candidate_variants.csv"
CONFIG_PATH = "config.yaml"
OUTPUT_BASE_DIR = r"outputs"
MASTER_CSV_PATH = os.path.join(OUTPUT_BASE_DIR, "master_dataset.csv")
TRIAGE_AUDIT_CSV = os.path.join(OUTPUT_BASE_DIR, "triage_audit.csv")

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    return {}

def fetch_pdb_controls(config):
    """Fetches healthy control proteins from RCSB PDB API."""
    aug_config = config.get("pdb_augmentation", {})
    if not aug_config.get("pull_controls_from_pdb", False):
        return []

    print("\n[*] Augmenting dataset with healthy proteins from RCSB PDB...")
    target_count = aug_config.get("min_controls_needed", 200)
    max_search = aug_config.get("max_pdb_search", 1000)

    pdb_url = "https://search.rcsb.org/rcsbsearch/v2/query"
    payload = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                "operator": "exact_match",
                "value": "Protein (only)"
            }
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {
                "start": 0,
                "rows": max_search
            }
        }
    }

    try:
        response = requests.post(pdb_url, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        entries = data.get("result_set", [])

        if not entries:
            print(f"[!] PDB Search returned no results. Response: {data}")
            return []

        controls = []
        for entry in entries:
            pdb_id = entry.get("identifier")
            if not pdb_id:
                continue

            seq_url = f"https://www.rcsb.org/fasta/entry/{pdb_id}"
            try:
                seq_res = requests.get(seq_url, timeout=10)
                if seq_res.status_code == 200:
                    lines = seq_res.text.splitlines()
                    seq_lines = []
                    for line in lines:
                        if line.startswith(">"):
                            if seq_lines:
                                break
                            continue
                        seq_lines.append(line.strip())
                    sequence = "".join(seq_lines)

                    if 50 <= len(sequence) <= 400:
                        controls.append({
                            "variant_id": f"PDB_{pdb_id}",
                            "fusion_sequence": sequence,
                            "label": 0
                        })
            except Exception:
                pass

            if len(controls) >= target_count:
                break

        print(f"[+] Pulled {len(controls)} healthy controls from RCSB PDB.")
        return controls
    except Exception as e:
        print(f"[!] PDB Pull Critical Error: {e}")
        return []

def fetch_and_screen_worker(row_data: dict, config: dict):
    """Worker that fetches structure and computes ENM instability."""
    variant_id = str(row_data["variant_id"]).strip()
    protein_dir = os.path.join(OUTPUT_BASE_DIR, variant_id)
    threshold = config.get("ml_balancing", {}).get("enm_threshold", 0.01)

    if os.path.exists(protein_dir):
        files = os.listdir(protein_dir)
        has_pdb = any(f.endswith(".pdb") for f in files)
        has_dcd = any(f.endswith(".dcd") for f in files)
        has_fixed = "fixed_structure.pdb" in files

        if has_dcd or has_fixed:
            return {
                "variant_id": variant_id,
                "pdb_path": os.path.join(protein_dir, "fixed_structure.pdb") if has_fixed else (os.path.join(protein_dir, next(f for f in files if f.endswith(".pdb"))) if has_pdb else None),
                "label": int(row_data.get("label", 0)),
                "breakpoint_index": len(str(row_data.get("fusion_sequence", ""))) // 2 if "-" in variant_id else None,
                "enm_score": 1.0,
                "status": "CACHED_PASS"
            }
        elif has_pdb:
            pdb_file = next(f for f in files if f.endswith(".pdb"))
            pdb_path = os.path.join(protein_dir, pdb_file)
            instability = compute_gnm_instability(pdb_path)

            is_control = (int(row_data.get("label", 0)) == 0) or ("-" not in variant_id)
            status = "PASS" if (instability > threshold or is_control) else "FAIL"
            print(f" [Recycled-ESM] {variant_id}: Using existing PDB -> Score: {instability:.5f} -> {status}")

            if instability > threshold or is_control:
                breakpoint_idx = None
                if "-" in variant_id:
                    breakpoint_idx = len(str(row_data.get("fusion_sequence", ""))) // 2
                return {
                    "variant_id": variant_id,
                    "pdb_path": pdb_path,
                    "label": int(row_data.get("label", 0)),
                    "breakpoint_index": breakpoint_idx,
                    "enm_score": instability,
                    "status": "PASS"
                }
            return {"variant_id": variant_id, "enm_score": instability, "status": "FAIL"}

    os.makedirs(protein_dir, exist_ok=True)

    variant_info = get_variant_data(variant_id)
    if not variant_info:
        if "fusion_sequence" in row_data:
            variant_info = row_data
        else:
            external_seq = fetch_sequence_from_uniprot(variant_id)
            if external_seq:
                variant_info = {"fusion_sequence": external_seq, "label": 0}
            else:
                return None

    raw_sequence = str(variant_info["fusion_sequence"]).strip()
    if len(raw_sequence) > 400:
        midpoint = len(raw_sequence) // 2
        start_idx = max(0, midpoint - 200)
        end_idx = min(len(raw_sequence), start_idx + 400)
        windowed_sequence = raw_sequence[start_idx:end_idx]
    else:
        windowed_sequence = raw_sequence

    worker_row = pd.DataFrame([{"variant_id": variant_id, "fusion_sequence": windowed_sequence}])
    esm_endpoint = config.get("api", {}).get("esmatlas_endpoint", "https://api.esmatlas.com/foldSequence/v1/pdb/")
    generated = process_structures(worker_row, protein_dir, esm_endpoint)

    if not generated:
        return None

    pdb_path = generated[0][1]
    instability = compute_gnm_instability(pdb_path)

    is_control = (int(variant_info.get("label", 0)) == 0) or ("-" not in variant_id)
    status = "PASS" if (instability > threshold or is_control) else "FAIL"
    print(f" [Fresh-API] {variant_id}: New ESM PDB -> Score: {instability:.5f} -> {status}")

    if instability > threshold or is_control:
        breakpoint_idx = None
        if "-" in variant_id:
            breakpoint_idx = len(raw_sequence) // 2

        return {
            "variant_id": variant_id,
            "pdb_path": pdb_path,
            "label": int(variant_info["label"]),
            "breakpoint_index": breakpoint_idx,
            "enm_score": instability,
            "status": "PASS"
        }
    return {"variant_id": variant_id, "enm_score": instability, "status": "FAIL"}

def print_triage_report(scores, results, threshold, chunk_id):
    if not scores:
        return
    avg_score = np.mean(scores)
    max_score = np.max(scores)
    min_score = np.min(scores)
    pass_rate = (len(results) / len(scores)) * 100
    print(f"\n--- Chunk {chunk_id} Triage Report ---")
    print(f"Scanned: {len(scores)} | Passed: {len(results)} | Pass Rate: {pass_rate:.2f}%")
    print(f"Score Range: [{min_score:.5f} - {max_score:.5f}] | Avg: {avg_score:.5f}")
    print(f"Threshold: {threshold}")
    print("-" * 35)

def run_md_worker(payload: dict):
    """GPU worker for production MD simulations."""
    variant_id = payload["variant_id"]
    pdb_path = payload["pdb_path"]
    label = payload["label"]
    config = payload["config"]
    breakpoint_index = payload.get("breakpoint_index")

    protein_dir = os.path.join(OUTPUT_BASE_DIR, variant_id)
    try:
        fixed_pdb_path = None
        dcd_path = None
        if os.path.exists(protein_dir):
            files = os.listdir(protein_dir)
            dcd_f = next((f for f in files if f.endswith(".dcd")), None)
            fixed_f = next((f for f in files if f.endswith("_fixed.pdb") or f == "fixed_structure.pdb"), None)
            if dcd_f and fixed_f:
                fixed_pdb_path = os.path.join(protein_dir, fixed_f)
                dcd_path = os.path.join(protein_dir, dcd_f)

        if not fixed_pdb_path or not dcd_path:
            md_params = config.get("md_parameters", {})
            fixed_pdb_path, dcd_path = run_md_simulation(variant_id, pdb_path, protein_dir, md_params)

        features = extract_trajectory_features(fixed_pdb_path, dcd_path, breakpoint_index=breakpoint_index)

        coupling_score, corr_matrix = compute_dccm(fixed_pdb_path, dcd_path, breakpoint_index=breakpoint_index)
        if coupling_score is not None:
            features["inter_domain_coupling"] = coupling_score
            np.save(os.path.join(protein_dir, f"{variant_id}_dccm.npy"), corr_matrix)

        max_vol, persistence = analyze_cryptic_pockets(fixed_pdb_path, dcd_path, breakpoint_index=breakpoint_index)
        features["max_pocket_vol"] = max_vol
        features["pocket_persistence"] = persistence
        features["enm_instability"] = payload.get("enm_score", 0)

        return {"variant_id": variant_id, "features": features, "label": label}
    except Exception as e:
        print(f" [!] Error running MD / extracting features on {variant_id}: {e}")
        return None

def main():
    print("\n" + "="*60)
    print(" ONCOFUSION AI: FOLDER-BASED WARM-START PIPELINE")
    print("="*60)
    config = load_config()

    if not os.path.exists(CANDIDATE_PATH):
        print("[!] Missing candidate_variants.csv")
        return

    full_dataset = pd.read_csv(CANDIDATE_PATH)
    full_dataset['norm_id'] = full_dataset['variant_id'].astype(str).str.strip().str.upper()
    full_dataset = full_dataset.drop_duplicates(subset=['norm_id']).reset_index(drop=True)

    balancing = config.get("ml_balancing", {})
    early_exit_thresh = balancing.get("early_exit_threshold", 200)
    samples_per_class = balancing.get("samples_per_class", 60)
    enm_threshold = balancing.get("enm_threshold", 0.01)

    # --- LOAD PRE-EXISTING TRIAGE AUDIT SCORES IF AVAILABLE ---
    cached_audit_scores = {}
    if os.path.exists(TRIAGE_AUDIT_CSV):
        try:
            audit_df = pd.read_csv(TRIAGE_AUDIT_CSV)
            for _, r in audit_df.iterrows():
                try:
                    cid = str(r["variant_id"]).strip()
                    cached_audit_scores[cid] = float(r["enm_score"])
                except (ValueError, TypeError):
                    pass
            print(f"[+] Loaded {len(cached_audit_scores)} pre-computed triage scores from {TRIAGE_AUDIT_CSV}.")
        except Exception as e:
            print(f"[!] Could not read existing triage audit: {e}")

    # --- FOLDER-BASED WARM START & FEATURE BACKFILL ---
    completed_drivers = []
    completed_controls = []
    cached_triage_entries = []

    print("\n[*] Auditing output folders for completed simulations (DCD files)...")
    if os.path.exists(OUTPUT_BASE_DIR):
        already_logged = set()
        if os.path.exists(MASTER_CSV_PATH):
            try:
                m_df = pd.read_csv(MASTER_CSV_PATH)
                if 'variant_id' in m_df.columns:
                    already_logged = set(m_df['variant_id'].dropna().astype(str).tolist())
            except Exception:
                pass

        all_folders = os.listdir(OUTPUT_BASE_DIR)
        for folder in all_folders:
            folder_path = os.path.join(OUTPUT_BASE_DIR, folder)
            if os.path.isdir(folder_path):
                files = os.listdir(folder_path)
                dcd_f = next((f for f in files if f.endswith(".dcd")), None)
                fixed_f = next((f for f in files if f.endswith("_fixed.pdb") or f == "fixed_structure.pdb"), None)

                if dcd_f and fixed_f:
                    norm_folder = folder.strip().upper()
                    match = full_dataset[full_dataset['norm_id'] == norm_folder]
                    lbl = int(match.iloc[0]['label']) if not match.empty else (0 if '-' not in folder else 1)
                    original_id = match.iloc[0]['variant_id'] if not match.empty else folder

                    if lbl == 1:
                        completed_drivers.append(original_id)
                    else:
                        completed_controls.append(original_id)

                    fixed_pdb = os.path.join(folder_path, fixed_f)
                    dcd_path = os.path.join(folder_path, dcd_f)
                    seq_str = str(match.iloc[0]['fusion_sequence']) if not match.empty else ""
                    bp_idx = len(seq_str) // 2 if '-' in original_id and len(seq_str) > 0 else None

                    cached_triage_entries.append({
                        "variant_id": original_id,
                        "pdb_path": fixed_pdb,
                        "label": lbl,
                        "breakpoint_index": bp_idx,
                        "enm_score": 1.0,
                        "status": "CACHED_PASS"
                    })

                    # If this completed simulation is missing from master_dataset.csv, extract features and log now
                    if original_id not in already_logged:
                        print(f" [Backfill] Extracting features for completed run: {original_id}...")
                        try:
                            feats = extract_trajectory_features(fixed_pdb, dcd_path, breakpoint_index=bp_idx)
                            print(f"    -> Trajectory features extracted.")
                            c_score, corr_mat = compute_dccm(fixed_pdb, dcd_path, breakpoint_index=bp_idx)
                            if c_score is not None:
                                feats["inter_domain_coupling"] = c_score
                                np.save(os.path.join(folder_path, f"{original_id}_dccm.npy"), corr_mat)
                            print(f"    -> DCCM coupling: {c_score:.4f}" if c_score else "    -> DCCM: N/A")
                            max_vol, persist = analyze_cryptic_pockets(fixed_pdb, dcd_path, breakpoint_index=bp_idx)
                            feats["max_pocket_vol"] = max_vol
                            feats["pocket_persistence"] = persist
                            feats["enm_instability"] = 1.0
                            print(f"    -> Pocket max vol: {max_vol:.2f} Å³, persist: {persist:.2f}")
                            log_features_to_dataset(original_id, feats, lbl, MASTER_CSV_PATH)
                            already_logged.add(original_id)
                        except Exception as e:
                            print(f" [!] Feature backfill error on {original_id}: {e}")

        print(f"[+] Found {len(completed_drivers)} completed drivers and {len(completed_controls)} completed controls via folder audit.")
    else:
        print("[!] Output directory not found. Starting fresh.")

    if len(completed_drivers) >= samples_per_class and len(completed_controls) >= samples_per_class:
        print("\n[!] Sufficient completed data found in folders. Skipping Triage and MD phases directly to ML training.")
        md_payloads = []
        skip_md = True
    else:
        skip_md = False
        # 1. PRIORITY: Score ALL existing PDBs first
        all_triage_results = list(cached_triage_entries)
        all_audit_entries = []
        all_scores = [1.0] * len(cached_triage_entries)

        existing_pdb_variants = []
        if os.path.exists(OUTPUT_BASE_DIR):
            all_folders = os.listdir(OUTPUT_BASE_DIR)
            for folder in all_folders:
                folder_path = os.path.join(OUTPUT_BASE_DIR, folder)
                if os.path.isdir(folder_path):
                    # Any protein that has a PDB but no DCD
                    files = os.listdir(folder_path)
                    if any(f.endswith(".pdb") for f in files) and not any(f.endswith(".dcd") for f in files):
                        match = full_dataset[full_dataset['variant_id'].astype(str) == folder]
                        if not match.empty:
                            existing_pdb_variants.append(match.iloc[0].to_dict())

        if existing_pdb_variants:
            print(f"\n[*] Found {len(existing_pdb_variants)} proteins with existing PDBs. Evaluating them...")
            to_compute_existing = []
            chunk_scores = []
            chunk_passes = []

            for rec in existing_pdb_variants:
                cid = str(rec["variant_id"]).strip()
                if cid in cached_audit_scores:
                    score = cached_audit_scores[cid]
                    is_ctrl = (int(rec.get("label", 0)) == 0) or ("-" not in cid)
                    st = "PASS" if (score > enm_threshold or is_ctrl) else "FAIL"
                    protein_dir = os.path.join(OUTPUT_BASE_DIR, cid)
                    pdb_f = next((f for f in os.listdir(protein_dir) if f.endswith(".pdb")), None)
                    bp = len(str(rec.get("fusion_sequence", ""))) // 2 if "-" in cid else None
                    entry = {
                        "variant_id": cid,
                        "pdb_path": os.path.join(protein_dir, pdb_f) if pdb_f else None,
                        "label": int(rec.get("label", 0)),
                        "breakpoint_index": bp,
                        "enm_score": score,
                        "status": st
                    }
                    chunk_scores.append(score)
                    all_scores.append(score)
                    all_audit_entries.append({
                        "variant_id": cid,
                        "label": rec.get("label", "N/A"),
                        "enm_score": score,
                        "status": st
                    })
                    if st in ["PASS", "CACHED_PASS"]:
                        chunk_passes.append(entry)
                        all_triage_results.append(entry)
                else:
                    to_compute_existing.append(rec)

            if to_compute_existing:
                print(f"[*] Computing GNM for {len(to_compute_existing)} un-cached PDBs across CPU cores...")
                with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
                    futures = {executor.submit(fetch_and_screen_worker, rec, config): rec for rec in to_compute_existing}
                    with tqdm(total=len(to_compute_existing), desc="Scoring New PDBs", unit="prot") as pbar:
                        for future in as_completed(futures):
                            res = future.result()
                            if res:
                                chunk_scores.append(res["enm_score"])
                                all_scores.append(res["enm_score"])
                                all_audit_entries.append({
                                    "variant_id": res["variant_id"],
                                    "label": res.get("label", "N/A"),
                                    "enm_score": res["enm_score"],
                                    "status": res.get("status", "UNKNOWN")
                                })
                                if res.get("status") in ["PASS", "CACHED_PASS"]:
                                    chunk_passes.append(res)
                                    all_triage_results.append(res)
                            pbar.update(1)

            print_triage_report(chunk_scores, chunk_passes, enm_threshold, "Existing-PDBs")

        # 2. FILL remaining quota from CSV (Fresh scan)
        c1 = len([r for r in all_triage_results if r['label'] == 1])
        c0 = len([r for r in all_triage_results if r['label'] == 0])

        if c1 < early_exit_thresh or c0 < early_exit_thresh:
            triage_budget = balancing.get("triage_budget_per_class", 500)
            print(f"\n[*] Triage quota not met. Sampling from CSV to fill gaps...")

            class_1_all = full_dataset[full_dataset['label'] == 1].to_dict(orient="records")
            class_0_all = full_dataset[full_dataset['label'] == 0].to_dict(orient="records")

            # Filter out proteins we already scored in the Priority phase or already completed
            scored_ids = set(all_audit_entries[i]["variant_id"] for i in range(len(all_audit_entries))) | set(completed_drivers) | set(completed_controls) | set(cached_audit_scores.keys())
            class_1_to_scan = [r for r in class_1_all if str(r['variant_id']) not in scored_ids]
            class_0_to_scan = [r for r in class_0_all if str(r['variant_id']) not in scored_ids]

            # Only sample what is actually needed to hit the threshold, plus a small buffer
            needed_1 = max(0, early_exit_thresh - c1)
            needed_0 = max(0, early_exit_thresh - c0)

            sampled_1 = random.sample(class_1_to_scan, min(len(class_1_to_scan), needed_1 + (triage_budget if needed_1 > 0 else 0))) if needed_1 > 0 else []
            sampled_0 = random.sample(class_0_to_scan, min(len(class_0_to_scan), needed_0 + (triage_budget if needed_0 > 0 else 0))) if needed_0 > 0 else []

            records = sampled_1 + sampled_0
            if not records:
                print("[!] No additional candidates available to scan.")
            else:
                print(f"[*] Fresh Triage queue: {len(records)} proteins ({len(sampled_1)} drivers, {len(sampled_0)} controls).")

            print(f"\n[Phase 1] Fresh Triage Screening... (Threshold: {enm_threshold}, Target: {early_exit_thresh} per class)")
            max_scan = balancing.get("max_triage_scan", 5000)

            with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
                chunk_size = 100
                for i in range(0, len(records), chunk_size):
                    chunk = records[i : i + chunk_size]
                    futures = {executor.submit(fetch_and_screen_worker, rec, config): rec for rec in chunk}

                    chunk_scores = []
                    chunk_passes = []

                    with tqdm(total=chunk_size, desc=f"Scanning Chunk {i//chunk_size + 1}", unit="prot", leave=False) as pbar:
                        for future in as_completed(futures):
                            res = future.result()
                            if res:
                                chunk_scores.append(res["enm_score"])
                                all_scores.append(res["enm_score"])
                                all_audit_entries.append({
                                    "variant_id": res["variant_id"],
                                    "label": res.get("label", "N/A"),
                                    "enm_score": res["enm_score"],
                                    "status": res.get("status", "UNKNOWN")
                                })
                                if res.get("status") in ["PASS", "CACHED_PASS"]:
                                    chunk_passes.append(res)
                                    all_triage_results.append(res)
                        pbar.update(1)

                    print_triage_report(chunk_scores, chunk_passes, enm_threshold, i//chunk_size + 1)

                    c1 = len([r for r in all_triage_results if r['label'] == 1])
                    c0 = len([r for r in all_triage_results if r['label'] == 0])
                    if c1 >= early_exit_thresh and c0 >= early_exit_thresh:
                        print(f"\n[!] Early Exit Triggered: Found {c1} drivers and {c0} controls.")
                        break
                    if (i + chunk_size) >= max_scan:
                        print(f"\n[!] Hard Cap Reached: Scanned {i + chunk_size} proteins.")
                        break

        if all_audit_entries:
            print(f"\n[*] Saving triage audit results to {TRIAGE_AUDIT_CSV}...")
            audit_df = pd.DataFrame(all_audit_entries)
            audit_df.to_csv(TRIAGE_AUDIT_CSV, index=False)
            print(f"[+] Triage audit saved.")

        c0_count = len([r for r in all_triage_results if r['label'] == 0])
        if c0_count < early_exit_thresh:
            print(f"\n[*] Controls lacking ({c0_count}/{early_exit_thresh}). Triggering PDB Augmentation...")
            pdb_controls = fetch_pdb_controls(config)
            with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
                pdb_futures = {executor.submit(fetch_and_screen_worker, rec, config): rec for rec in pdb_controls}
                for future in as_completed(pdb_futures):
                    res = future.result()
                    if res and res.get("status") in ["PASS", "CACHED_PASS"]:
                        all_triage_results.append(res)

        print(f"\n[Triage Complete] Total unstable found: {len(all_triage_results)}")

        if balancing.get("use_balanced_sampling", False):
            print(f"\n[*] Implementing Balanced Stratified Sampling ({samples_per_class} per class)...")
            class_1 = [r for r in all_triage_results if r['label'] == 1]
            class_0 = [r for r in all_triage_results if r['label'] == 0]

            # Prioritize pre-existing valid ones
            completed_set = set(completed_drivers + completed_controls)
            final_1 = [r for r in class_1 if r['variant_id'] in completed_set]
            final_0 = [r for r in class_0 if r['variant_id'] in completed_set]

            final_1 = list({v['variant_id']: v for v in final_1}.values())
            final_0 = list({v['variant_id']: v for v in final_0}.values())

            remaining_1 = [r for r in class_1 if r['variant_id'] not in completed_set]
            remaining_0 = [r for r in class_0 if r['variant_id'] not in completed_set]

            s1 = final_1[:samples_per_class]
            if len(s1) < samples_per_class:
                needed = samples_per_class - len(s1)
                s1 += random.sample(remaining_1, min(len(remaining_1), needed))

            s0 = final_0[:samples_per_class]
            if len(s0) < samples_per_class:
                needed = samples_per_class - len(s0)
                s0 += random.sample(remaining_0, min(len(remaining_0), needed))

            md_payloads = s1 + s0
            random.shuffle(md_payloads)
        else:
            md_payloads = all_triage_results

        for p in md_payloads:
            p["config"] = config

    if not skip_md:
        if not md_payloads:
            print("\n[!] No proteins passed the triage. Pipeline stopping.")
            return
        else:
            actual_simulation_queue = []
            completed_set = set(completed_drivers + completed_controls)

            for p in md_payloads:
                if p["variant_id"] not in completed_set:
                    actual_simulation_queue.append(p)

            if not actual_simulation_queue:
                print("\n[+] All selected variants are already completed in output folders. Skipping GPU phase.")
            else:
                max_md_workers = config.get("max_parallel_workers", 2)
                print(f"\n[Phase 2] Deep-Dive Simulation ({len(actual_simulation_queue)} new targets, {max_md_workers} GPU workers)...")
                with ProcessPoolExecutor(max_workers=max_md_workers) as executor:
                    futures = [executor.submit(run_md_worker, payload) for payload in actual_simulation_queue]
                    with tqdm(total=len(actual_simulation_queue), desc="MD Progress", unit="prot") as pbar:
                        for future in as_completed(futures):
                            result = future.result()
                            if result:
                                log_features_to_dataset(
                                    variant_id=result["variant_id"],
                                    features=result["features"],
                                    label=result["label"],
                                    master_csv=MASTER_CSV_PATH
                                )
                            pbar.update(1)

    print("\n" + "="*60)
    print(" Training Machine Learning Classifier")
    print("="*60)
    train_classifier()

if __name__ == "__main__":
    main()
