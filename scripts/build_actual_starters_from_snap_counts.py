from __future__ import annotations

from pathlib import Path
import json

import polars as pl


SNAP_ROOT = Path("data/normalized/snap_counts")
OUT_ROOT = Path("data/processed/actual_starters_from_snaps")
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


def add_position_group(df: pl.DataFrame) -> pl.DataFrame:
    if "position_norm" not in df.columns:
        return df.with_columns(pl.lit("OTHER").alias("position_group"))

    return df.with_columns([
        pl.when(pl.col("position_norm").is_in(["QB"])).then(pl.lit("QB"))
        .when(pl.col("position_norm").is_in(["RB", "HB", "FB"])).then(pl.lit("RB"))
        .when(pl.col("position_norm").is_in(["WR"])).then(pl.lit("WR"))
        .when(pl.col("position_norm").is_in(["TE"])).then(pl.lit("TE"))
        .when(pl.col("position_norm").is_in(["LT", "LG", "C", "RG", "RT", "T", "G", "OL", "OT", "OG"])).then(pl.lit("OL"))
        .when(pl.col("position_norm").is_in(["DE", "DT", "NT", "DL", "EDGE"])).then(pl.lit("DL"))
        .when(pl.col("position_norm").is_in(["LB", "ILB", "OLB", "MLB"])).then(pl.lit("LB"))
        .when(pl.col("position_norm").is_in(["CB", "DB", "FS", "SS", "S"])).then(pl.lit("DB"))
        .when(pl.col("position_norm").is_in(["K", "PK"])).then(pl.lit("K"))
        .when(pl.col("position_norm").is_in(["P"])).then(pl.lit("P"))
        .when(pl.col("position_norm").is_in(["LS"])).then(pl.lit("LS"))
        .otherwise(pl.lit("OTHER"))
        .alias("position_group")
    ])


def prepare_snap_counts(df: pl.DataFrame) -> pl.DataFrame:
    needed_defaults = {
        "season": pl.Int64,
        "week": pl.Int64,
        "team": pl.Utf8,
        "team_norm": pl.Utf8,
        "player_name": pl.Utf8,
        "player_name_norm": pl.Utf8,
        "position": pl.Utf8,
        "position_norm": pl.Utf8,
        "offense_snaps": pl.Float64,
        "defense_snaps": pl.Float64,
        "special_teams_snaps": pl.Float64,
        "offense_snap_pct": pl.Float64,
        "defense_snap_pct": pl.Float64,
        "special_teams_snap_pct": pl.Float64,
    }

    for col, dtype in needed_defaults.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))

    df = add_position_group(df)

    # Make sure numeric snap fields are numeric
    df = df.with_columns([
        pl.col("offense_snaps").cast(pl.Float64, strict=False),
        pl.col("defense_snaps").cast(pl.Float64, strict=False),
        pl.col("special_teams_snaps").cast(pl.Float64, strict=False),
        pl.col("offense_snap_pct").cast(pl.Float64, strict=False),
        pl.col("defense_snap_pct").cast(pl.Float64, strict=False),
        pl.col("special_teams_snap_pct").cast(pl.Float64, strict=False),
    ])

    # In case duplicates exist for the same player-week-team, keep the max snap values
    df = (
        df.group_by(["season", "week", "team_norm", "player_name_norm"])
        .agg([
            pl.col("team").drop_nulls().first().alias("team"),
            pl.col("player_name").drop_nulls().first().alias("player_name"),
            pl.col("position").drop_nulls().first().alias("position"),
            pl.col("position_norm").drop_nulls().first().alias("position_norm"),
            pl.col("position_group").drop_nulls().first().alias("position_group"),
            pl.col("offense_snaps").max().alias("offense_snaps"),
            pl.col("defense_snaps").max().alias("defense_snaps"),
            pl.col("special_teams_snaps").max().alias("special_teams_snaps"),
            pl.col("offense_snap_pct").max().alias("offense_snap_pct"),
            pl.col("defense_snap_pct").max().alias("defense_snap_pct"),
            pl.col("special_teams_snap_pct").max().alias("special_teams_snap_pct"),
        ])
    )

    return df


def add_ranking_metric(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        pl.when(pl.col("position_group").is_in(["QB", "RB", "WR", "TE", "OL"]))
        .then(pl.col("offense_snap_pct").fill_null(0.0))
        .when(pl.col("position_group").is_in(["DL", "LB", "DB"]))
        .then(pl.col("defense_snap_pct").fill_null(0.0))
        .when(pl.col("position_group").is_in(["K", "P", "LS"]))
        .then(pl.col("special_teams_snap_pct").fill_null(0.0))
        .otherwise(pl.lit(0.0))
        .alias("rank_snap_pct"),

        pl.when(pl.col("position_group").is_in(["QB", "RB", "WR", "TE", "OL"]))
        .then(pl.col("offense_snaps").fill_null(0.0))
        .when(pl.col("position_group").is_in(["DL", "LB", "DB"]))
        .then(pl.col("defense_snaps").fill_null(0.0))
        .when(pl.col("position_group").is_in(["K", "P", "LS"]))
        .then(pl.col("special_teams_snaps").fill_null(0.0))
        .otherwise(pl.lit(0.0))
        .alias("rank_snaps"),
    ])


def filter_candidates(df: pl.DataFrame) -> pl.DataFrame:
    df = df.filter(
        pl.col("season").is_not_null()
        & pl.col("week").is_not_null()
        & pl.col("team_norm").is_not_null() & (pl.col("team_norm") != "")
        & pl.col("player_name_norm").is_not_null() & (pl.col("player_name_norm") != "")
        & pl.col("position_group").is_not_null()
        & (pl.col("position_group") != "OTHER")
    )

    df = add_ranking_metric(df)

    # keep only rows with meaningful snaps for that side of the ball / ST
    return df.filter(pl.col("rank_snaps") > 0)


def rank_players(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort(
        by=[
            "season",
            "week",
            "team_norm",
            "position_group",
            "rank_snap_pct",
            "rank_snaps",
            "player_name_norm",
        ],
        descending=[False, False, False, False, True, True, False],
    )

    return df.with_columns(
        pl.int_range(1, pl.len() + 1)
        .over(["season", "week", "team_norm", "position_group"])
        .alias("group_rank")
    )


def apply_limits(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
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
        .alias("starter_limit")
    )

    return df.filter(pl.col("group_rank") <= pl.col("starter_limit"))


def add_starter_slot(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.concat_str([
            pl.col("position_group"),
            pl.col("group_rank").cast(pl.Utf8),
        ]).alias("starter_slot")
    )


def reorder_long(df: pl.DataFrame) -> pl.DataFrame:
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
        "rank_snap_pct",
        "rank_snaps",
        "offense_snaps",
        "defense_snaps",
        "special_teams_snaps",
        "offense_snap_pct",
        "defense_snap_pct",
        "special_teams_snap_pct",
    ]
    existing = [c for c in preferred if c in df.columns]
    rest = [c for c in df.columns if c not in existing]
    return df.select(existing + rest)


def build_display_name_expr() -> pl.Expr:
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


def build_pivot(df: pl.DataFrame) -> pl.DataFrame:
    small = (
        df.select(["season", "week", "team", "team_norm", "starter_slot", "player_name", "position"])
        .with_columns(build_display_name_expr())
        .group_by(["season", "week", "team", "team_norm", "starter_slot"])
        .agg(pl.col("starter_display").first())
    )

    pivoted = small.pivot(
        values="starter_display",
        index=["season", "week", "team", "team_norm"],
        on="starter_slot",
        aggregate_function="first",
    )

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

    return pivoted.select(base_cols + existing_slots + other_cols).sort(["season", "week", "team_norm"])


def save_outputs(long_df: pl.DataFrame, pivot_df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    long_parquet = OUT_ROOT / f"actual_starters_from_snaps_{season}.parquet"
    long_csv = OUT_ROOT / f"actual_starters_from_snaps_{season}.csv"
    long_schema = OUT_ROOT / f"actual_starters_from_snaps_{season}_schema.json"

    pivot_parquet = OUT_ROOT / f"actual_starters_from_snaps_pivot_{season}.parquet"
    pivot_csv = OUT_ROOT / f"actual_starters_from_snaps_pivot_{season}.csv"
    pivot_schema = OUT_ROOT / f"actual_starters_from_snaps_pivot_{season}_schema.json"

    long_df.write_parquet(long_parquet)
    long_df.write_csv(long_csv)
    pivot_df.write_parquet(pivot_parquet)
    pivot_df.write_csv(pivot_csv)

    long_schema.write_text(
        json.dumps({col: str(dtype) for col, dtype in long_df.schema.items()}, indent=2),
        encoding="utf-8",
    )
    pivot_schema.write_text(
        json.dumps({col: str(dtype) for col, dtype in pivot_df.schema.items()}, indent=2),
        encoding="utf-8",
    )

    print(f"Saved actual starters from snaps for {season}")
    print(f"  long rows={long_df.height:,}, cols={long_df.width}")
    print(f"  pivot rows={pivot_df.height:,}, cols={pivot_df.width}")
    print(f"  {long_parquet}")
    print(f"  {pivot_parquet}")


def build_one_season(season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    path = SNAP_ROOT / f"snap_counts_{season}_normalized.parquet"
    df = read_if_exists(path)
    if df is None:
        raise FileNotFoundError(f"Missing normalized snap counts for season {season}")

    df = prepare_snap_counts(df)
    df = filter_candidates(df)
    df = rank_players(df)
    df = apply_limits(df)
    df = add_starter_slot(df)
    df = reorder_long(df)
    df = df.unique()

    pivot_df = build_pivot(df)
    return df, pivot_df


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            long_df, pivot_df = build_one_season(season)
            save_outputs(long_df, pivot_df, season)
        except FileNotFoundError:
            print(f"Skipping season {season}: missing normalized snap counts")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()