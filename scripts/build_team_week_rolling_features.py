from __future__ import annotations

from pathlib import Path
import json

import polars as pl


INPUT_ROOT = Path("data/processed/team_week_pbp_features")
OUT_ROOT = Path("data/processed/team_week_rolling_features")

SEASONS = [2019,2020,2021,2022,2023,2024,2025]


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def read_if_exists(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_parquet(path)


def add_lagged_features(df: pl.DataFrame) -> pl.DataFrame:

    df = df.sort(["team","season","week"])

    # shift by 1 so current game isn't included
    df = df.with_columns([
        pl.col("off_epa_per_play").shift(1).over("team").alias("off_epa_lag1"),
        pl.col("def_epa_per_play_allowed").shift(1).over("team").alias("def_epa_lag1"),
        pl.col("points_for").shift(1).over("team").alias("points_for_lag1"),
        pl.col("points_against").shift(1).over("team").alias("points_against_lag1"),
    ])

    df = df.with_columns([

        # rolling windows
        pl.col("off_epa_lag1")
        .rolling_mean(window_size=3)
        .over("team")
        .alias("off_epa_last3"),

        pl.col("off_epa_lag1")
        .rolling_mean(window_size=5)
        .over("team")
        .alias("off_epa_last5"),

        pl.col("def_epa_lag1")
        .rolling_mean(window_size=3)
        .over("team")
        .alias("def_epa_last3"),

        pl.col("def_epa_lag1")
        .rolling_mean(window_size=5)
        .over("team")
        .alias("def_epa_last5"),

        pl.col("points_for_lag1")
        .rolling_mean(window_size=3)
        .over("team")
        .alias("points_for_last3"),

        pl.col("points_against_lag1")
        .rolling_mean(window_size=3)
        .over("team")
        .alias("points_against_last3"),

    ])

    return df


def build_one_season(season: int):

    path = INPUT_ROOT / f"team_week_pbp_features_{season}.parquet"
    df = read_if_exists(path)

    if df is None:
        raise FileNotFoundError(f"Missing PBP features for {season}")

    df = add_lagged_features(df)

    return df


def save_outputs(df: pl.DataFrame, season: int):

    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"team_week_rolling_features_{season}.parquet"
    csv_path = OUT_ROOT / f"team_week_rolling_features_{season}.csv"

    schema_path = OUT_ROOT / f"team_week_rolling_features_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema_path.write_text(
        json.dumps({c:str(t) for c,t in df.schema.items()},indent=2),
        encoding="utf-8"
    )

    print(f"Saved rolling features {season}")
    print(f"rows={df.height}")


def main():

    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df,season)
        except FileNotFoundError:
            print(f"Skipping {season}")
        except Exception as exc:
            print(f"FAILED {season}: {exc}")
            raise


if __name__ == "__main__":
    main()