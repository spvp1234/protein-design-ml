import pandas as pd
import os

def get_variant_data(variant_id: str, manifest_path: str = "inputs/candidate_variants.csv"):
    """
    Retrieves sequence and label for a given variant ID from the master manifest.
    Returns a dictionary with 'fusion_sequence' and 'label'.
    """
    if not os.path.exists(manifest_path):
        print(f"[!] Manifest not found at {manifest_path}")
        return None
    
    try:
        df = pd.read_csv(manifest_path)
        # Normalize IDs for robust matching
        df['norm_id'] = df['variant_id'].astype(str).str.strip().str.upper()
        target_id = str(variant_id).strip().upper()
        
        row = df[df['norm_id'] == target_id]
        if not row.empty:
            res = row.iloc[0].to_dict()
            # Ensure label is 0 for controls (no hyphen in id) and correct type
            label = int(res.get('label', 0))
            if '-' not in variant_id:
                label = 0
                
            return {
                "fusion_sequence": str(res.get("fusion_sequence", "")),
                "label": label
            }
    except Exception as e:
        print(f"[!] Error retrieving data for {variant_id}: {e}")
        
    return None
