# Processed Data (`data/processed/`)

Derived artifacts built from `data/raw/` without mutating the raw files:

- `ieee_cis.nosync/train_transaction.parquet` (57.0 MB, lossless ZSTD)
- `ieee_cis.nosync/train_identity.parquet` (2.7 MB, lossless ZSTD)
- Engineered behavioral & entity-graph feature tables created in later stages.

Rebuild from scratch with:
```bash
python scripts/download_data.py
```
