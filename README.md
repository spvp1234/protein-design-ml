# protein-design-ml

Python pipeline for computational protein-design workflows: structure prediction,
molecular-dynamics simulation, biophysical feature extraction, and classical ML
classification with cross-validation and held-out evaluation.

## What it does
1. Predicts structures for candidate protein sequences (ESMFold).
2. Runs short MD simulations and derives biophysical features (RMSF, SASA, Rg,
   residue coupling, cryptic-pocket metrics).
3. Triage stage uses fast elastic-network models before expensive simulation.
4. Trains a balanced Random Forest with grid search, stratified cross-validation,
   and a held-out test split.
5. Ships an interactive Streamlit dashboard with 3D structure visualization.

## Stack
Python, NumPy, Pandas, scikit-learn, Biopython, Streamlit, py3Dmol, OpenMM,
ESMFold, RCSB PDB / UniProt APIs, multithreading, CUDA where available.

## Layout
- `main.py` - end-to-end orchestration
- `predict.py` - batch inference on new sequences
- `app.py` - Streamlit dashboard
- `modules/` - feature extraction, MD, ML, data utilities
- `test_variants.csv` - small example input

## Run
```
pip install -r requirements.txt
python main.py            # full pipeline (requires local structure/MD tooling)
streamlit run app.py      # dashboard
```

Example data is intentionally minimal. Replace `inputs/` with your own sequences
and public reference structures from RCSB PDB/UniProt.

## Notes
Built as an independent learning project. No private datasets, patient data, or
unpublished results are included.
