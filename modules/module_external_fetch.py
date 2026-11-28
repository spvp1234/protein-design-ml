import requests
import time

def fetch_sequence_from_uniprot(protein_id: str) -> str:
    """
    Attempts to fetch the protein sequence from UniProt using the protein name/ID.
    Returns the amino acid sequence as a string, or None if not found.
    """
    print(f"Searching UniProt for sequence: {protein_id}...")
    
    # UniProt REST API endpoint for search
    # We search for the protein name and request the 'sequence' field in FASTA format
    search_url = f"https://rest.uniprot.org/uniprotkb/search?query={protein_id}+AND+reviewed:true&format=fasta"
    
    try:
        response = requests.get(search_url, timeout=30)
        if response.status_code == 200:
            fasta_data = response.text.strip()
            if not fasta_data:
                return None
            
            # FASTA format: first line is header (>...), subsequent lines are sequence
            lines = fasta_data.splitlines()
            sequence = "".join(lines[1:]) # Join all lines except the header
            
            print(f"Successfully fetched sequence for {protein_id} from UniProt.")
            return sequence
        else:
            print(f"UniProt API returned status {response.status_code} for {protein_id}.")
    except Exception as e:
        print(f"Error fetching from UniProt for {protein_id}: {e}")
        
    return None
