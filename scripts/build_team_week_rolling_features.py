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
    df = df.sort(["team", "season", "week"])

    lag_feature_cols = [
        "off_epa_per_play",
        "def_epa_per_play_allowed",
        "points_for",
        "points_against",
        "off_success_rate",
        "def_success_rate_allowed",
        "off_yards_per_play",
        "def_yards_per_play_allowed",
        "off_explosive_rate",
        "def_explosive_rate_allowed",
        "off_pass_rate",
        "off_turnovers",
        "def_takeaways",
        "off_sacks_allowed",
        "def_sacks_made",
        "off_touchdowns",
        "def_touchdowns_allowed",
        "off_plays",
        "def_plays",
    ]

    existing = [c for c in lag_feature_cols if c in df.columns]

    # lag by 1 game so current game is never included
    df = df.with_columns([
        pl.col(c).shift(1).over("team").alias(f"{c}_lag1")
        for c in existing
    ])

    rolling_exprs = []

    rolling_base_cols = [
        "off_epa_per_play",
        "def_epa_per_play_allowed",
        "points_for",
        "points_against",
        "off_success_rate",
        "def_success_rate_allowed",
        "off_yards_per_play",
        "def_yards_per_play_allowed",
        "off_explosive_rate",
        "def_explosive_rate_allowed",
        "off_pass_rate",
    ]

    for c in rolling_base_cols:
        lag_col = f"{c}_lag1"
        if lag_col in df.columns:
            rolling_exprs.extend([
                pl.col(lag_col).rolling_mean(window_size=3).over("team").alias(f"{c}_last3"),
                pl.col(lag_col).rolling_mean(window_size=5).over("team").alias(f"{c}_last5"),
            ])

    # rate stats from count stats
    if "off_turnovers_lag1" in df.columns and "off_plays_lag1" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("off_plays_lag1") > 0)
            .then(pl.col("off_turnovers_lag1") / pl.col("off_plays_lag1"))
            .otherwise(None)
            .alias("off_turnover_rate_lag1")
        )
        rolling_exprs.extend([
            pl.col("off_turnover_rate_lag1").rolling_mean(window_size=3).over("team").alias("off_turnover_rate_last3"),
            pl.col("off_turnover_rate_lag1").rolling_mean(window_size=5).over("team").alias("off_turnover_rate_last5"),
        ])

    if "def_takeaways_lag1" in df.columns and "def_plays_lag1" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("def_plays_lag1") > 0)
            .then(pl.col("def_takeaways_lag1") / pl.col("def_plays_lag1"))
            .otherwise(None)
            .alias("def_takeaway_rate_lag1")
        )
        rolling_exprs.extend([
            pl.col("def_takeaway_rate_lag1").rolling_mean(window_size=3).over("team").alias("def_takeaway_rate_last3"),
            pl.col("def_takeaway_rate_lag1").rolling_mean(window_size=5).over("team").alias("def_takeaway_rate_last5"),
        ])

    if "off_sacks_allowed_lag1" in df.columns and "off_pass_plays_lag1" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("off_pass_plays_lag1") > 0)
            .then(pl.col("off_sacks_allowed_lag1") / pl.col("off_pass_plays_lag1"))
            .otherwise(None)
            .alias("off_sack_rate_lag1")
        )
        rolling_exprs.extend([
            pl.col("off_sack_rate_lag1").rolling_mean(window_size=3).over("team").alias("off_sack_rate_last3"),
            pl.col("off_sack_rate_lag1").rolling_mean(window_size=5).over("team").alias("off_sack_rate_last5"),
        ])

    if "def_sacks_made_lag1" in df.columns and "def_plays_lag1" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("def_plays_lag1") > 0)
            .then(pl.col("def_sacks_made_lag1") / pl.col("def_plays_lag1"))
            .otherwise(None)
            .alias("def_sack_rate_lag1")
        )
        rolling_exprs.extend([
            pl.col("def_sack_rate_lag1").rolling_mean(window_size=3).over("team").alias("def_sack_rate_last3"),
            pl.col("def_sack_rate_lag1").rolling_mean(window_size=5).over("team").alias("def_sack_rate_last5"),
        ])

    if "off_touchdowns_lag1" in df.columns and "off_plays_lag1" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("off_plays_lag1") > 0)
            .then(pl.col("off_touchdowns_lag1") / pl.col("off_plays_lag1"))
            .otherwise(None)
            .alias("off_touchdown_rate_lag1")
        )
        rolling_exprs.extend([
            pl.col("off_touchdown_rate_lag1").rolling_mean(window_size=3).over("team").alias("off_touchdown_rate_last3"),
            pl.col("off_touchdown_rate_lag1").rolling_mean(window_size=5).over("team").alias("off_touchdown_rate_last5"),
        ])

    if "def_touchdowns_allowed_lag1" in df.columns and "def_plays_lag1" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("def_plays_lag1") > 0)
            .then(pl.col("def_touchdowns_allowed_lag1") / pl.col("def_plays_lag1"))
            .otherwise(None)
            .alias("def_touchdown_rate_allowed_lag1")
        )
        rolling_exprs.extend([
            pl.col("def_touchdown_rate_allowed_lag1").rolling_mean(window_size=3).over("team").alias("def_touchdown_rate_allowed_last3"),
            pl.col("def_touchdown_rate_allowed_lag1").rolling_mean(window_size=5).over("team").alias("def_touchdown_rate_allowed_last5"),
        ])

    df = df.with_columns(rolling_exprs)

    # helpful composite features
    composite_exprs = []

    if "off_epa_per_play_last3" in df.columns and "def_epa_per_play_allowed_last3" in df.columns:
        composite_exprs.append(
            (pl.col("off_epa_per_play_last3") - pl.col("def_epa_per_play_allowed_last3")).alias("net_epa_last3")
        )
    if "off_epa_per_play_last5" in df.columns and "def_epa_per_play_allowed_last5" in df.columns:
        composite_exprs.append(
            (pl.col("off_epa_per_play_last5") - pl.col("def_epa_per_play_allowed_last5")).alias("net_epa_last5")
        )

    if "off_success_rate_last3" in df.columns and "def_success_rate_allowed_last3" in df.columns:
        composite_exprs.append(
            (pl.col("off_success_rate_last3") - pl.col("def_success_rate_allowed_last3")).alias("net_success_rate_last3")
        )
    if "off_success_rate_last5" in df.columns and "def_success_rate_allowed_last5" in df.columns:
        composite_exprs.append(
            (pl.col("off_success_rate_last5") - pl.col("def_success_rate_allowed_last5")).alias("net_success_rate_last5")
        )

    if "off_explosive_rate_last3" in df.columns and "def_explosive_rate_allowed_last3" in df.columns:
        composite_exprs.append(
            (pl.col("off_explosive_rate_last3") - pl.col("def_explosive_rate_allowed_last3")).alias("net_explosive_rate_last3")
        )
    if "off_explosive_rate_last5" in df.columns and "def_explosive_rate_allowed_last5" in df.columns:
        composite_exprs.append(
            (pl.col("off_explosive_rate_last5") - pl.col("def_explosive_rate_allowed_last5")).alias("net_explosive_rate_last5")
        )

    if composite_exprs:
        df = df.with_columns(composite_exprs)

    return df

def add_rest_days(df: pl.DataFrame) -> pl.DataFrame:
    if "gameday" not in df.columns:
        return df.with_columns([
            pl.lit(None, dtype=pl.Int64).alias("days_rest"),
            pl.lit(False).alias("is_bye_week_after"),
            pl.lit(False).alias("is_short_rest"),
            pl.lit(False).alias("is_long_rest"),
        ])

    df = df.with_columns(
        pl.col("gameday").str.strptime(pl.Date, strict=False)
    ).sort(["team", "season", "gameday"])

    df = df.with_columns([
        (pl.col("gameday") - pl.col("gameday").shift(1).over("team"))
        .dt.total_days()
        .alias("days_rest")
    ])

    df = df.with_columns([
        (pl.col("days_rest") >= 13).fill_null(False).alias("is_bye_week_after"),
        (pl.col("days_rest") <= 6).fill_null(False).alias("is_short_rest"),
        (pl.col("days_rest") >= 9).fill_null(False).alias("is_long_rest"),
    ])

    return df

def add_team_strength_rating(df: pl.DataFrame) -> pl.DataFrame:
    exprs = []

    if all(c in df.columns for c in ["net_epa_last3", "net_epa_last5"]):
        exprs.append(
            (0.4 * pl.col("net_epa_last3") + 0.6 * pl.col("net_epa_last5")).alias("strength_epa_core")
        )

    if all(c in df.columns for c in ["net_success_rate_last3", "net_success_rate_last5"]):
        exprs.append(
            (0.4 * pl.col("net_success_rate_last3") + 0.6 * pl.col("net_success_rate_last5")).alias("strength_success_core")
        )

    if all(c in df.columns for c in ["points_for_last3", "points_against_last3"]):
        exprs.append(
            (pl.col("points_for_last3") - pl.col("points_against_last3")).alias("point_diff_last3")
        )

    if exprs:
        df = df.with_columns(exprs)

    strength_components = []
    if "strength_epa_core" in df.columns:
        strength_components.append(0.55 * pl.col("strength_epa_core"))
    if "strength_success_core" in df.columns:
        strength_components.append(25.0 * pl.col("strength_success_core"))
    if "point_diff_last3" in df.columns:
        strength_components.append(0.03 * pl.col("point_diff_last3"))

    if strength_components:
        total_expr = strength_components[0]
        for e in strength_components[1:]:
            total_expr = total_expr + e
        df = df.with_columns(total_expr.alias("team_strength_rating"))

    return df

def build_one_season(season: int):

    path = INPUT_ROOT / f"team_week_pbp_features_{season}.parquet"
    df = read_if_exists(path)

    if df is None:
        raise FileNotFoundError(f"Missing PBP features for {season}")
    
    ### call add rest days helper, simple team strength helper
    df = add_rest_days(df)
    df = add_lagged_features(df)
    df = add_team_strength_rating(df)
    ###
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