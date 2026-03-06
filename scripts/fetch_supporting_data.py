from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import sys

import polars as pl
import nflreadpy as nfl
'''
FETCHES all player data from nflreadpy - except for play by plays
        - depth_charts
        - injuries
        - rosters_weekly
        - snap_counts

        and writes them into data/raw/<  >
        - depth_charts
        - injuries
        - rosters_weekly
        - snap_counts
'''
SEASONS = [2022, 2023, 2024, 2025]
DATA_ROOT = Path("data/raw")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def to_polars(obj) -> pl.DataFrame:
    if isinstance(obj, pl.DataFrame):
        return obj

    try:
        import pandas as pd  # type: ignore
        if isinstance(obj, pd.DataFrame):
            return pl.from_pandas(obj)
    except Exception:
        pass

    raise TypeError(f"Unsupported return type: {type(obj)}")


def save_dataset(df: pl.DataFrame, out_dir: Path, stem: str) -> None:
    ensure_dir(out_dir)
    parquet_path = out_dir / f"{stem}.parquet"
    csv_path = out_dir / f"{stem}.csv"
    schema_path = out_dir / f"{stem}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema_dict = {col: str(dtype) for col, dtype in df.schema.items()}
    write_json(schema_path, schema_dict)

    print(f"Saved {stem}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  parquet={parquet_path}")
    print(f"  csv={csv_path}")


def load_one_season(loader, season: int):
    try:
        return loader(seasons=[season])
    except TypeError:
        return loader([season])


def fetch_dataset_by_season(dataset_name: str, loader, out_dir: Path) -> None:
    ensure_dir(out_dir)

    successful_frames: list[pl.DataFrame] = []
    failures: dict[int, str] = {}

    for season in SEASONS:
        print(f"\n=== Fetching {dataset_name} for {season} ===")
        try:
            raw = load_one_season(loader, season)
            df = to_polars(raw).with_columns(
                pl.lit(dataset_name).alias("_dataset"),
                pl.lit(datetime.utcnow().isoformat()).alias("_fetched_at_utc"),
            )

            save_dataset(df, out_dir, f"{dataset_name}_{season}")
            successful_frames.append(df)

        except Exception as exc:
            failures[season] = str(exc)
            print(f"FAILED: {dataset_name} {season}")
            print(f"  {exc}", file=sys.stderr)

    if successful_frames:
        combined = pl.concat(successful_frames, how="diagonal_relaxed")
        save_dataset(combined, out_dir, f"{dataset_name}_{SEASONS[0]}_{SEASONS[-1]}")

    report = {
        "dataset": dataset_name,
        "seasons_requested": SEASONS,
        "seasons_succeeded": [s for s in SEASONS if s not in failures],
        "seasons_failed": failures,
        "generated_at_utc": datetime.utcnow().isoformat(),
    }
    write_json(out_dir / f"{dataset_name}_fetch_report.json", report)


def main() -> None:
    jobs = [
        ("depth_charts", nfl.load_depth_charts, DATA_ROOT / "depth_charts"),
        ("injuries", nfl.load_injuries, DATA_ROOT / "injuries"),
        ("rosters_weekly", nfl.load_rosters_weekly, DATA_ROOT / "rosters_weekly"),
        ("snap_counts", nfl.load_snap_counts, DATA_ROOT / "snap_counts"),
    ]

    for dataset_name, loader, out_dir in jobs:
        fetch_dataset_by_season(dataset_name, loader, out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()