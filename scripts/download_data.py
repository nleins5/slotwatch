"""Download untouched IEEE-CIS CSVs to data/raw/ and convert Parquet to data/processed/."""

from __future__ import annotations

from pathlib import Path

import pyarrow.csv as pv
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def main() -> None:
    raw_dir = Path("data/raw/ieee_cis.nosync")
    proc_dir = Path("data/processed/ieee_cis.nosync")
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    for name in ("train_identity", "train_transaction"):
        csv_file = raw_dir / f"{name}.csv"
        if not csv_file.exists():
            hf_hub_download(
                repo_id="aliceczr/ieee-fraud-detection",
                filename=f"{name}.csv",
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
            print(f"Downloaded raw CSV: {csv_file} ({csv_file.stat().st_size / 1e6:.1f} MB)")

        pq_file = proc_dir / f"{name}.parquet"
        if not pq_file.exists():
            table = pv.read_csv(csv_file)
            pq.write_table(table, pq_file, compression="zstd")
            print(f"Built processed Parquet: {pq_file} ({pq_file.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
