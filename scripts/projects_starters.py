from __future__ import annotations

from pathlib import Path
import json

import polars as pl


STATUS_ROOT = Path("data/processed/player_week_status")
OUT_ROOT = Path("data/processed/projected_starters")
SEASONS = [2022, 2023, 2024, 2025]

STARTER_LIMITS = {
    "QB": 1,
    "RB": 1,
    "WR": 3,
    "TE": 1,
    "OL": 5,
    "DL": 4,
    "LB": 3,
    "DB": 4,
    "K": 1,
    "P": 1,
    "LS": 1,
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_if_exists(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_parquet(path)


def add_depth_sort_columns(df: pl.DataFrame) -> pl.DataFrame:
    if "depth_num" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("depth_num"))

    return df.with_columns([
        pl.col("depth_num").fill_null(999).alias("depth_sort"),
        pl.when(pl.col("eligible_to_start").fill_null(False)).then(0)
        .when(pl.col("likely_available").fill_null(False)).then(1)
        .otherwise(2)
        .alias("availability_sort"),
    ])


def filter_candidate_starters(df: pl.DataFrame) -> pl.DataFrame:
    needed = [
        "season", "week", "team", "team_norm",
        "position", "position_norm", "position_group",
        "player_name", "player_name_norm",
        "depth_rank", "depth_num",
        "on_roster", "likely_available", "eligible_to_start"
    ]
    existing = [c for c in needed if c in df.columns]
    df = df.select(existing)

    # Keep players that are on roster and at least plausibly available
    return df.filter(
        pl.col("on_roster").fill_null(False)
        & pl.col("position_group").is_not_null()
        & (pl.col("position_group") != "OTHER")
    )


def rank_within_groups(df: pl.DataFrame) -> pl.DataFrame:
    df = add_depth_sort_columns(df)

    df = df.sort(
        by=[
            "season",
            "week",
            "team_norm",
            "position_group",
            "availability_sort",
            "depth_sort",
            "player_name_norm",
        ]
    )

    return df.with_columns(
        pl.int_range(1, pl.len() + 1)
        .over(["season", "week", "team_norm", "position_group"])
        .alias("group_rank")
    )


def apply_starter_limits(df: pl.DataFrame) -> pl.DataFrame:
    limit_expr = (
        pl.when(pl.col("position_group") == "QB").then(pl.lit(STARTER_LIMITS["QB"]))
        .when(pl.col("position_group") == "RB").then(pl.lit(STARTER_LIMITS["RB"]))
        .when(pl.col("position_group") == "WR").then(pl.lit(STARTER_LIMITS["WR"]))
        .when(pl.col("position_group") == "TE").then(pl.lit(STARTER_LIMITS["TE"]))
        .when(pl.col("position_group") == "OL").then(pl.lit(STARTER_LIMITS["OL"]))
        .when(pl.col("position_group") == "DL").then(pl.lit(STARTER_LIMITS["DL"]))
        .when(pl.col("position_group") == "LB").then(pl.lit(STARTER_LIMITS["LB"]))
        .when(pl.col("position_group") == "DB").then(pl.lit(STARTER_LIMITS["DB"]))
        .when(pl.col("position_group") == "K").then(pl.lit(STARTER_LIMITS["K"]))
        .when(pl.col("position_group") == "P").then(pl.lit(STARTER_LIMITS["P"]))
        .when(pl.col("position_group") == "LS").then(pl.lit(STARTER_LIMITS["LS"]))
        .otherwise(pl.lit(0))
    ).alias("starter_limit")

    df = df.with_columns(limit_expr)

    return df.filter(pl.col("group_rank") <= pl.col("starter_limit"))


def add_starter_slot(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.concat_str(
            [
                pl.col("position_group"),
                pl.col("group_rank").cast(pl.Utf8),
            ]
        ).alias("starter_slot")
    )


def reorder_columns(df: pl.DataFrame) -> pl.DataFrame:
    preferred = [
        "season",
        "week",
        "team",
        "team_norm",
        "player_name",
        "player_name_norm",
        "position",
        "position_norm",
        "position_group",
        "starter_slot",
        "group_rank",
        "starter_limit",
        "depth_rank",
        "depth_num",
        "on_roster",
        "likely_available",
        "eligible_to_start",
    ]
    existing = [c for c in preferred if c in df.columns]
    rest = [c for c in df.columns if c not in existing]
    return df.select(existing + rest)


def save_outputs(df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"projected_starters_{season}.parquet"
    csv_path = OUT_ROOT / f"projected_starters_{season}.csv"
    schema_path = OUT_ROOT / f"projected_starters_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema = {col: str(dtype) for col, dtype in df.schema.items()}
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"Saved projected_starters {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def build_one_season(season: int) -> pl.DataFrame:
    path = STATUS_ROOT / f"player_week_status_{season}.parquet"
    df = read_if_exists(path)
    if df is None:
        raise FileNotFoundError(f"Missing player_week_status for season {season}")

    df = filter_candidate_starters(df)
    df = rank_within_groups(df)
    df = apply_starter_limits(df)
    df = add_starter_slot(df)
    df = reorder_columns(df)
    df = df.unique()

    return df


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df, season)
        except FileNotFoundError:
            print(f"Skipping season {season}: missing player_week_status")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()