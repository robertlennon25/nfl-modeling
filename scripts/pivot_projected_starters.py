from __future__ import annotations

from pathlib import Path
import json

import polars as pl


STARTERS_ROOT = Path("data/processed/projected_starters")
OUT_ROOT = Path("data/processed/projected_starters_pivot")
SEASONS = [2022, 2023, 2024, 2025]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_if_exists(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_parquet(path)


def build_display_name_expr() -> pl.Expr:
    """
    Human-readable cell text for each starter slot.
    Keeps it simple but useful.
    """
    return (
        pl.when(pl.col("position").is_not_null() & (pl.col("position") != ""))
        .then(
            pl.concat_str([
                pl.col("player_name"),
                pl.lit(" ("),
                pl.col("position"),
                pl.lit(")"),
            ])
        )
        .otherwise(pl.col("player_name"))
        .alias("starter_display")
    )


def build_one_season(season: int) -> pl.DataFrame:
    path = STARTERS_ROOT / f"projected_starters_{season}.parquet"
    df = read_if_exists(path)
    if df is None:
        raise FileNotFoundError(f"Missing projected starters for season {season}")

    needed = [
        "season",
        "week",
        "team",
        "team_norm",
        "starter_slot",
        "player_name",
        "position",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {missing}")

    df = df.select(needed).with_columns(build_display_name_expr())

    # Keep one row per team-week-slot
    df = (
        df.sort(["season", "week", "team_norm", "starter_slot", "player_name"])
        .group_by(["season", "week", "team", "team_norm", "starter_slot"])
        .agg(pl.col("starter_display").first())
    )

    # Pivot starter slots into columns
    pivoted = df.pivot(
        values="starter_display",
        index=["season", "week", "team", "team_norm"],
        on="starter_slot",
        aggregate_function="first",
    )

    # Order columns nicely
    desired_slot_order = [
        "QB1",
        "RB1",
        "WR1", "WR2", "WR3",
        "TE1",
        "OL1", "OL2", "OL3", "OL4", "OL5",
        "DL1", "DL2", "DL3", "DL4",
        "LB1", "LB2", "LB3",
        "DB1", "DB2", "DB3", "DB4",
        "K1", "P1", "LS1",
    ]

    base_cols = ["season", "week", "team", "team_norm"]
    existing_slots = [c for c in desired_slot_order if c in pivoted.columns]
    other_cols = [c for c in pivoted.columns if c not in base_cols + existing_slots]

    pivoted = pivoted.select(base_cols + existing_slots + other_cols)
    pivoted = pivoted.sort(["season", "week", "team_norm"])

    return pivoted


def save_outputs(df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"projected_starters_pivot_{season}.parquet"
    csv_path = OUT_ROOT / f"projected_starters_pivot_{season}.csv"
    schema_path = OUT_ROOT / f"projected_starters_pivot_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema = {col: str(dtype) for col, dtype in df.schema.items()}
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"Saved projected_starters_pivot {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df, season)
        except FileNotFoundError:
            print(f"Skipping season {season}: missing projected starters")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()