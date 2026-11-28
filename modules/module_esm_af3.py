import os
import re
import time
import requests
import pandas as pd

def sanitize_sequence(seq: str) -> str:
    """Removes non-canonical amino acids, stop codons, and spaces."""
    if not isinstance(seq, str) or not seq.strip():
        return ""
    return re.sub(r'[^ACDEFGHIKLMNPQRSTVWY]', '', seq.upper().strip())

def process_structures(df: pd.DataFrame, output_dir: str, endpoint: str) -> list:
    """Fetches PDB structure from ESMFold API with sequence sanitization and retry backoff.
    Silent mode: No print statements to keep tqdm progress bars clean.
    """
    generated_pdbs = []

    for _, row in df.iterrows():
        variant_id = str(row["variant_id"]).strip()
        raw_sequence = str(row["fusion_sequence"])

        clean_seq = sanitize_sequence(raw_sequence)
        if not clean_seq:
            continue

        pdb_path = os.path.join(output_dir, f"{variant_id}_esmfold.pdb")

        if os.path.exists(pdb_path) and os.path.getsize(pdb_path) > 0:
            generated_pdbs.append((variant_id, pdb_path))
            continue

        max_retries = 4
        success = False

        for attempt in range(1, max_retries + 1):
            try:
                # Stagger requests to avoid server overload
                time.sleep(1.0 * attempt)

                response = requests.post(
                    endpoint,
                    data=clean_seq,
                    headers={"Content-Type": "text/plain"},
                    timeout=120
                )

                if response.status_code == 200:
                    with open(pdb_path, "w") as f:
                        f.write(response.text)
                    generated_pdbs.append((variant_id, pdb_path))
                    success = True
                    break

                elif response.status_code in [429, 500, 502, 503, 504]:
                    # Exponential backoff: 10s, 20s, 30s...
                    time.sleep(attempt * 10)

                elif response.status_code == 422:
                    # Unprocessable Entity - sequence is rejected, no point in retrying
                    break

                else:
                    break

            except requests.exceptions.RequestException:
                time.sleep(attempt * 10)

        if not success:
            pass

    return generated_pdbs
