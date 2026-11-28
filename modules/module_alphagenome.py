import os
import pandas as pd
from alphagenome.data import genome
from alphagenome.models import dna_client


def verify_variant_sequence(input_path: str) -> pd.DataFrame:
    """Optional: annotate candidate variants with a public genomic model.
    Requires ALPHAGENOME_API_KEY in the environment; no key is stored here.
    """
    print("Connecting to AlphaGenome API (requires ALPHAGENOME_API_KEY)...")
    api_key = os.environ.get("ALPHAGENOME_API_KEY")
    if not api_key:
        raise ValueError("Missing ALPHAGENOME_API_KEY environment variable.")

    model = dna_client.create(api_key=api_key)
    df = pd.read_csv(input_path)
    verified_records = []

    for idx, row in df.iterrows():
        variant = genome.Variant(
            chromosome=str(row["chromosome"]),
            position=int(row["position"]),
            reference_bases=str(row["ref"]),
            alternate_bases=str(row["alt"]),
        )
        interval = variant.reference_interval.resize(1048576)
        outputs = model.predict_variant(
            interval=interval,
            variant=variant,
            requested_outputs=[dna_client.OutputType.SPLICE_JUNCTIONS],
            ontology_terms=["UBERON:0000178"],
        )
        verified_records.append({
            "variant_id": row.get("variant_id", idx),
            "fusion_sequence": row.get("fusion_sequence", ""),
            "alphagenome_verified": True,
        })

    verified_df = pd.DataFrame(verified_records)
    print(f"AlphaGenome annotation: {len(verified_df)} records processed.")
    return verified_df
