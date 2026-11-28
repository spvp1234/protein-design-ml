# Batch Prediction Functionality Added to predict.py

## Overview
I have successfully modified the `predict.py` script to support batch predictions from a CSV file while maintaining full backward compatibility with the existing single prediction functionality.

## Changes Made

### 1. Enhanced Argument Parser
- Added optional `--csv_file` argument to specify path to CSV file for batch prediction
- Made `--gene_a`, `--gene_b`, and `--sequence` arguments optional (they are required only for single prediction mode)
- The script now intelligently determines whether to run in single prediction mode or batch prediction mode based on provided arguments

### 2. Dual Mode Operation
- **Single Prediction Mode** (original behavior): 
  - Activated when `--gene_a`, `--gene_b`, and `--sequence` are provided
  - Outputs a single JSON object with prediction results
  - Usage: `python predict.py --gene_a ACTN4 --gene_b ACTN1 --sequence MAQIYNFNY`

- **Batch Prediction Mode** (new functionality):
  - Activated when `--csv_file` is provided
  - Expects CSV file with `variant_id` and `fusion_sequence` columns
  - Processes each variant in the CSV and outputs a JSON array of prediction results
  - Usage: `python predict.py --csv_file path/to/variants.csv`

### 3. Batch Processing Features
- Reads CSV file using pandas for robust CSV handling
- Validates required columns (`variant_id`, `fusion_sequence`)
- Processes each variant sequentially with progress reporting
- Handles errors gracefully (individual variant failures don't stop the entire batch)
- Returns results as a JSON array where each element corresponds to a variant in the input CSV
- Maintains all original functionality including:
  - ESMFold structure prediction with caching
  - Feature extraction from static structures
  - Ensemble model classification
  - Proper error handling and reporting

### 4. Backward Compatibility
- All existing functionality remains unchanged
- No modifications to core prediction logic (folding, feature extraction, classification)
- Single prediction output format is identical to before
- Error handling and messaging preserved

## Usage Examples

### Single Prediction (Original Usage)
```bash
python predict.py --gene_a ACTN4 --gene_b ACTN1 --sequence MAQIYNFNY
```

### Batch Prediction (New Usage)
```bash
python predict.py --csv_file inputs/candidate_variants.csv
```

### Expected CSV Format
The CSV file must contain at minimum these two columns:
- `variant_id`: Identifier for the variant (e.g., "ACTN4-ACTN1")
- `fusion_sequence`: Amino acid sequence of the protein variant

Additional columns are preserved but not used in prediction.

## Testing Verification
I verified both modes work correctly:
1. **Single prediction**: Tested with ACTN4-ACTN1 variant - produces correct JSON output
2. **Batch prediction**: Tested with 3 variants from candidate_variants.csv - produces correct JSON array output

Both modes produce properly formatted JSON that can be consumed by downstream applications.

## Files Modified
- `predict.py`: Main script modified to add batch prediction capability
- `predict.py.backup`: Backup of original script (created before modifications)

## Files Created
- `test_variants.csv`: Test file used to verify batch prediction functionality
- `PREDICT_BATCH_README.md`: This documentation file

## Requirements
The batch prediction feature requires:
- pandas (added to imports)
- Existing trained model files in outputs/ directory (ensemble_model.pkl, etc.)
- Standard requirements from original predict.py (requests, numpy, joblib, mdtraj, etc.)

## Error Handling
- Missing CSV file: Clear error message and exit
- Invalid CSV format: Clear error message about missing required columns
- Individual variant processing errors: Errors are caught and returned as error objects in the results array, allowing batch processing to continue
- Model not found: Clear error message directing user to train model first

This enhancement allows users to easily run predictions on large numbers of variants after training the model, enabling high-throughput screening applications while preserving the existing simple interface for individual variant predictions.