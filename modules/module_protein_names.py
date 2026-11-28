import os
import json
import requests
import re

# Persistent local cache for protein names
CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "protein_name_cache.json")

# Pre-populated dictionary of common human genes and controls
KNOWN_GENES = {
    "ACTN4": "Alpha-actinin-4",
    "ACTN1": "Alpha-actinin-1",
    "AKAP8L": "A-kinase anchor protein 8-like",
    "NF2": "Merlin / Neurofibromin-2",
    "CACNA1D": "Voltage-dependent L-type calcium channel subunit alpha-1D",
    "DNAH1": "Dynein heavy chain 1, axonemal",
    "FLNB": "Filamin-B",
    "ULK3": "Serine/threonine-protein kinase ULK3",
    "HOOK3": "Hook homolog 3",
    "HGSNAT": "Heparan-alpha-glucosaminide N-acetyltransferase",
    "KDM5C": "Lysine-specific demethylase 5C",
    "KDM5D": "Lysine-specific demethylase 5D",
    "LTBP1": "Latent-transforming growth factor beta-binding protein 1",
    "SLC20A1": "Sodium-dependent phosphate transporter 1",
    "MAP2K5": "Dual specificity mitogen-activated protein kinase kinase 5",
    "ADAMTSL3": "ADAMTS-like protein 3",
    "MITF": "Microphthalmia-associated transcription factor",
    "CEP57": "Centrosomal protein of 57 kDa",
    "OBSCN": "Obscurin",
    "DISC1": "Disrupted in schizophrenia 1 protein",
    "OLFM2": "Noelin-2 / Olfactomedin-2",
    "CEP112": "Centrosomal protein of 112 kDa",
    "SGPL1": "Sphingosine-1-phosphate lyase 1",
    "COL13A1": "Collagen alpha-1(XIII) chain",
    "ST3GAL4": "CMP-N-acetylneuraminate-beta-galactosamide-alpha-2,3-sialyltransferase 4",
    "MYH11": "Myosin-11 / Smooth muscle myosin heavy chain",
    "TMEM165": "Transmembrane protein 165",
    "PDGFRA": "Platelet-derived growth factor receptor alpha",
    "TPM3": "Tropomyosin alpha-3 chain",
    "NTRK1": "High affinity nerve growth factor receptor (TRKA kinase)",
    "VRK2": "Serine/threonine-protein kinase VRK2",
    "JAG1": "Protein jagged-1",
    "GNPAT": "Dihydroxyacetonephosphate acyltransferase",
    "C1orf131": "Uncharacterized protein C1orf131",
    "TMEM91": "Transmembrane protein 91",
    "PHLDB1": "Pleckstrin homology-like domain family B member 1",
    "GRB7": "Growth factor receptor-bound protein 7",
    "KRT27": "Keratin, type I cytoskeletal 27",
    "GEMIN2": "Gem-associated protein 2",
    "CTAGE5": "cTAGE family member 5 (MIA2)",
    "PPFIBP1": "Liprin-beta-1",
    "VIM": "Vimentin",
    "ADCY9": "Adenylate cyclase type 9",
    "SRL": "Sarcalumenin",
    "TRIP11": "Thyroid receptor-interacting protein 11",
    "DNAJB6": "DnaJ homolog subfamily B member 6",
    "LRRFIP2": "Leucine-rich repeat flightless-interacting protein 2",
    "RAP1A": "Ras-related protein Rap-1A",
    "RNF214": "RING finger protein 214",
    "SIDT2": "SID1 transmembrane family member 2",
    "NAV2": "Neuron navigator 2",
    "CNTN5": "Contactin-5",
    "CBFB": "Core-binding factor subunit beta",
    "CLIP2": "CAP-Gly domain-containing linker protein 2",
    "NCF1": "Neutrophil cytosol factor 1",
    "POLR1C": "DNA-directed RNA polymerases I and III subunit RPAC1",
    "MDGA1": "MAM domain-containing glycosylphosphatidylinositol anchor protein 1",
    "MAP7D2": "MAP7 domain-containing protein 2",
    "GTF2I": "General transcription factor II-I",
    "ECHDC2": "Enoyl-CoA hydratase domain-containing protein 2",
    "ATG16L1": "Autophagy-related protein 16-1",
    "LCA5": "Lebercilin",
    "HMGN3": "High mobility group nucleosome-binding domain-containing protein 3",
    "HNRNPM": "Heterogeneous nuclear ribonucleoprotein M",
    "DMD": "Dystrophin",
    "TAX1BP1": "Tax1-binding protein 1",
    "BRAF": "Serine/threonine-protein kinase B-raf",
    "MIPOL1": "Mirror-image polydactyly gene 1 protein",
    "KIAA0391": "Mitochondrial ribonuclease P protein 3 (PRORP)",
    "PCDHGC3": "Protocadherin gamma-C3",
    "QKI": "Protein quaking",
    "BCR": "Breakpoint cluster region protein",
    "ABL1": "Tyrosine-protein kinase ABL1",
    "EML4": "Echinoderm microtubule-associated protein-like 4",
    "ALK": "Anaplastic lymphoma kinase",
    "TMPRSS2": "Transmembrane protease serine 2",
    "ERG": "Transcriptional regulator ERG",
    "EWSR1": "RNA-binding protein EWS",
    "FLI1": "Friend leukemia integration 1 transcription factor",
    # Healthy Single-Gene Housekeeping Controls
    "GAPDH": "Glyceraldehyde-3-phosphate dehydrogenase",
    "ACTB": "Actin, cytoplasmic 1 (Beta-actin)",
    "B2M": "Beta-2-microglobulin",
    "HMBS": "Hydroxymethylbilane synthase",
    "HPRT1": "Hypoxanthine-guanine phosphoribosyltransferase",
    "PPIA": "Peptidyl-prolyl cis-trans isomerase A (Cyclophilin A)",
    "RPL8": "60S ribosomal protein L8",
    "RPLP0": "60S acidic ribosomal protein P0",
    "RPS23": "40S ribosomal protein S23",
    "PKM": "Pyruvate kinase PKM",
    "UBC": "Polyubiquitin-C",
    "YWHAZ": "14-3-3 protein zeta/delta",
    "GUSB": "Beta-glucuronidase"
}

KNOWN_PDBS = {
    "105M": "Sperm Whale Myoglobin (Fe(II) Deoxy)",
    "106M": "Sperm Whale Myoglobin (Fe(III) Aquomet)",
    "107L": "Bacteriophage T4 Lysozyme (L99A Cavity Mutant)",
    "108L": "Bacteriophage T4 Lysozyme (L99A/M102A)",
    "109L": "Bacteriophage T4 Lysozyme (L99A/M102L)",
    "109M": "Sperm Whale Myoglobin (Fe(II) Carbonmonoxy)",
    "10AF": "Bacteriophage T4 Lysozyme (L99A + Benzene)",
    "10BM": "Sperm Whale Myoglobin (Zinc substituted)",
    "10CW": "Bacteriophage T4 Lysozyme (L99A + Indene)",
    "10CZ": "Bacteriophage T4 Lysozyme (L99A + Isobutylbenzene)",
    "10DA": "Bacteriophage T4 Lysozyme (L99A + o-Xylene)",
    "10DT": "Barnase Ribonuclease (Bacillus amyloliquefaciens)",
    "10EG": "Bacteriophage T4 Lysozyme (L99A + p-Xylene)",
    "10EV": "Bacteriophage T4 Lysozyme (L99A + n-Butylbenzene)",
    "10EY": "Bacteriophage T4 Lysozyme (L99A + Sec-Butylbenzene)",
    "10FJ": "Barnase (H102A mutant)",
    "10FL": "Bacteriophage T4 Lysozyme (L99A + n-Propylbenzene)",
    "10GA": "Bacteriophage T4 Lysozyme (L99A + m-Xylene)",
    "10HZ": "Hemoglobin Alpha-Beta Dimer (Homo sapiens)",
    "10IA": "Hemoglobin (Deoxy R2 State)",
    "10MR": "Human Myoglobin (Recombinant)",
    "10MS": "Human Myoglobin (S9W mutant)",
}

def load_cache():
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_cache(cache):
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, 'w') as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass

def fetch_gene_name_online(gene_symbol: str) -> str:
    """Queries MyGene.info API for a human gene symbol description."""
    try:
        url = f"https://mygene.info/v3/query?q=symbol:{gene_symbol}&species=human&fields=name"
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            hits = res.json().get("hits", [])
            if hits and "name" in hits[0]:
                return hits[0]["name"]
    except Exception:
        pass
    return gene_symbol

def fetch_pdb_title_online(pdb_id: str) -> str:
    """Queries RCSB Data API for structure title."""
    try:
        url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.lower()}"
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            title = data.get("struct", {}).get("title")
            if title:
                # Truncate overly long PDB experiment titles
                return title[:60] + "..." if len(title) > 60 else title
    except Exception:
        pass
    return f"Crystal Structure ({pdb_id})"

def resolve_protein_name(variant_id: str) -> str:
    """
    Returns a human-readable, biological name for any variant_id.
    Handles:
      1. Variants: GENEA-GENEB -> 'Gene A description / Gene B description Fusion'
      2. Single Genes: GAPDH -> 'Glyceraldehyde-3-phosphate dehydrogenase'
      3. PDB entries: PDB_105M -> 'Sperm Whale Myoglobin (PDB: 105M)'
    """
    cid = str(variant_id).strip()
    cache = load_cache()

    if cid in cache:
        return cache[cid]

    # Case 1: RCSB PDB Control (e.g. PDB_105M)
    if cid.upper().startswith("PDB_"):
        raw_pdb = cid.split("_", 1)[1].upper()
        if raw_pdb in KNOWN_PDBS:
            name = f"{KNOWN_PDBS[raw_pdb]} (PDB: {raw_pdb})"
        else:
            online_title = fetch_pdb_title_online(raw_pdb)
            name = f"{online_title} (PDB: {raw_pdb})"
        cache[cid] = name
        save_cache(cache)
        return name

    # Case 2: Fusion Variant (e.g. ACTN4-ACTN1)
    if "-" in cid:
        parts = cid.split("-", 1)
        gene_a, gene_b = parts[0].strip(), parts[1].strip()
        
        name_a = KNOWN_GENES.get(gene_a.upper())
        if not name_a:
            name_a = fetch_gene_name_online(gene_a)
            
        name_b = KNOWN_GENES.get(gene_b.upper())
        if not name_b:
            name_b = fetch_gene_name_online(gene_b)
            
        name = f"{name_a} / {name_b} Fusion"
        cache[cid] = name
        save_cache(cache)
        return name

    # Case 3: Single Gene Control (e.g. GAPDH, UBC)
    if cid.upper() in KNOWN_GENES:
        name = KNOWN_GENES[cid.upper()]
    else:
        name = fetch_gene_name_online(cid)

    cache[cid] = name
    save_cache(cache)
    return name
