from pathlib import Path
from datetime import datetime
import sys

import polars as pl
import nflreadpy as nfl


DATA_ROOT = Path("data/raw")
SEASONS = [2022, 2023, 2024, 2025]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_outputs(df: pl.DataFrame, out_dir: Path, stem: str) -> None:
    ensure_dir(out_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    parquet_path = out_dir / f"{stem}.parquet"
    csv_path = out_dir / f"{stem}.csv"
    schema_path = out_dir / f"{stem}_schema_{timestamp}.txt"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    with open(schema_path, "w", encoding="utf-8") as f:
        for name, dtype in df.schema.items():
            f.write(f"{name},{dtype}\n")

    print(f"Saved {stem}:")
    print(f"  rows={df.height:,} cols={df.width}")
    print(f"  parquet={parquet_path}")
    print(f"  csv={csv_path}")
    print(f"  schema={schema_path}")


def load_safe(name: str, loader, seasons):
    try:
        print(f"\n=== Loading {name} for seasons={seasons} ===")
        df = loader(seasons)
        print(f"{name}: rows={df.height:,}, cols={df.width}")
        print(f"Columns: {df.columns[:20]}{' ...' if len(df.columns) > 20 else ''}")
        return df
    except TypeError:
        # In case the python API signature differs slightly from the R docs
        print(f"{name}: retrying without positional seasons argument...")
        df = loader()
        print(f"{name}: rows={df.height:,}, cols={df.width}")
        print(f"Columns: {df.columns[:20]}{' ...' if len(df.columns) > 20 else ''}")
        return df
    except Exception as e:
        print(f"ERROR loading {name}: {e}", file=sys.stderr)
        raise


def main():
    ensure_dir(DATA_ROOT)

    depth = load_safe("depth_charts", nfl.load_depth_charts, SEASONS)
    save_outputs(depth, DATA_ROOT / "depth_charts", f"depth_charts_{SEASONS[0]}_{SEASONS[-1]}")

    injuries = load_safe("injuries", nfl.load_injuries, SEASONS)
    save_outputs(injuries, DATA_ROOT / "injuries", f"injuries_{SEASONS[0]}_{SEASONS[-1]}")

    rosters_weekly = load_safe("rosters_weekly", nfl.load_rosters_weekly, SEASONS)
    save_outputs(
        rosters_weekly,
        DATA_ROOT / "rosters_weekly",
        f"rosters_weekly_{SEASONS[0]}_{SEASONS[-1]}",
    )

    snap_counts = load_safe("snap_counts", nfl.load_snap_counts, SEASONS)
    save_outputs(
        snap_counts,
        DATA_ROOT / "snap_counts",
        f"snap_counts_{SEASONS[0]}_{SEASONS[-1]}",
    )


if __name__ == "__main__":
    main()