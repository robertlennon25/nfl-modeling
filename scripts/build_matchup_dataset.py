from __future__ import annotations

from pathlib import Path
import json

import polars as pl


ROLLING_ROOT = Path("data/processed/team_week_rolling_features")
LINEUP_ROOT = Path("data/processed/team_lineup_features")
OUT_ROOT = Path("data/processed/matchup_dataset")

SEASONS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_if_exists(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_parquet(path)


def prefix_columns(df: pl.DataFrame, prefix: str, exclude: set[str]) -> pl.DataFrame:
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in exclude}
    return df.rename(rename_map)


def build_game_base(rolling: pl.DataFrame) -> pl.DataFrame:
    """
    Build one row per game from the home-team rows in the rolling table.
    """
    needed = [
        "season",
        "week",
        "game_id",
        "team",
        "opponent",
        "is_home",
        "points_for",
        "points_against",
        "margin",
        "total_points",
    ]
    missing = [c for c in needed if c not in rolling.columns]
    if missing:
        raise ValueError(f"Rolling features missing required columns: {missing}")

    home_games = (
        rolling.filter(pl.col("is_home") == 1)
        .select([
            "season",
            "week",
            "game_id",
            pl.col("team").alias("home_team"),
            pl.col("opponent").alias("away_team"),
            pl.col("points_for").alias("home_score"),
            pl.col("points_against").alias("away_score"),
            pl.col("margin").alias("target_margin"),
            pl.col("total_points").alias("target_total"),
        ])
        .unique()
        .sort(["season", "week", "game_id"])
    )

    return home_games


def build_one_season(season: int) -> pl.DataFrame:
    rolling_path = ROLLING_ROOT / f"team_week_rolling_features_{season}.parquet"
    lineup_path = LINEUP_ROOT / f"team_lineup_features_{season}.parquet"

    rolling = read_if_exists(rolling_path)
    lineup = read_if_exists(lineup_path)

    if rolling is None:
        raise FileNotFoundError(f"Missing rolling features for season {season}")
    if lineup is None:
        raise FileNotFoundError(f"Missing lineup features for season {season}")

    game_base = build_game_base(rolling)

    # Team rolling features to join for home and away
    rolling_join = rolling.drop([
        c for c in ["opponent", "is_home", "points_for", "points_against", "margin", "total_points"]
        if c in rolling.columns
    ])
    

    # Add net EPA helpers if possible
    if "off_epa_last3" in rolling_join.columns and "def_epa_last3" in rolling_join.columns:
        rolling_join = rolling_join.with_columns(
            (pl.col("off_epa_last3") - pl.col("def_epa_last3")).alias("net_epa_last3")
        )
    if "off_epa_last5" in rolling_join.columns and "def_epa_last5" in rolling_join.columns:
        rolling_join = rolling_join.with_columns(
            (pl.col("off_epa_last5") - pl.col("def_epa_last5")).alias("net_epa_last5")
        )

    rolling_join = rolling_join.unique(subset=["season", "week", "game_id", "team"])

    lineup_join = lineup.unique(subset=["season", "week", "team"])

    # Prefix home and away feature tables
    rolling_home = prefix_columns(
        rolling_join,
        "home_",
        exclude={"season", "week", "game_id", "team"},
    ).rename({"team": "home_team"})

    rolling_away = prefix_columns(
        rolling_join,
        "away_",
        exclude={"season", "week", "game_id", "team"},
    ).rename({"team": "away_team"})

    lineup_home = prefix_columns(
        lineup_join,
        "home_",
        exclude={"season", "week", "team"},
    ).rename({"team": "home_team"})

    lineup_away = prefix_columns(
        lineup_join,
        "away_",
        exclude={"season", "week", "team"},
    ).rename({"team": "away_team"})

    out = (
        game_base
        .join(
            rolling_home,
            on=["season", "week", "game_id", "home_team"],
            how="left",
        )
        .join(
            rolling_away,
            on=["season", "week", "game_id", "away_team"],
            how="left",
        )
        .join(
            lineup_home,
            on=["season", "week", "home_team"],
            how="left",
        )
        .join(
            lineup_away,
            on=["season", "week", "away_team"],
            how="left",
        )
    )

    ## add home field, bye info
    out = out.with_columns([
        pl.lit(1).alias("home_field_adv"),
    ])

    if "home_days_rest" in out.columns and "away_days_rest" in out.columns:
        out = out.with_columns([
            (pl.col("home_days_rest") - pl.col("away_days_rest")).alias("diff_days_rest"),
        ])

    if "home_is_bye_week_after" in out.columns and "away_is_bye_week_after" in out.columns:
        out = out.with_columns([
            (pl.col("home_is_bye_week_after").cast(pl.Int64) - pl.col("away_is_bye_week_after").cast(pl.Int64)).alias("diff_bye_week_flag"),
        ])
    ## end add info

    # Difference features for some common stats
    diff_pairs = [
        ("off_epa_last3", "diff_off_epa_last3"),
        ("off_epa_last5", "diff_off_epa_last5"),
        ("def_epa_last3", "diff_def_epa_last3"),
        ("def_epa_last5", "diff_def_epa_last5"),
        ("net_epa_last3", "diff_net_epa_last3"),
        ("net_epa_last5", "diff_net_epa_last5"),
        ("points_for_last3", "diff_points_for_last3"),
        ("points_against_last3", "diff_points_against_last3"),
        ("num_returning_starters", "diff_num_returning_starters"),
        ("avg_starter_snap_pct", "diff_avg_starter_snap_pct"),
        ("sum_starter_snap_pct", "diff_sum_starter_snap_pct"),
        ("qb_starter_count", "diff_qb_starter_count"),
        ("rb_starter_count", "diff_rb_starter_count"),
        ("wr_starter_count", "diff_wr_starter_count"),
        ("te_starter_count", "diff_te_starter_count"),
        ("ol_starter_count", "diff_ol_starter_count"),
        ("dl_starter_count", "diff_dl_starter_count"),
        ("lb_starter_count", "diff_lb_starter_count"),
        ("db_starter_count", "diff_db_starter_count"),
        ("off_success_rate_last3", "diff_off_success_rate_last3"),
        ("off_success_rate_last5", "diff_off_success_rate_last5"),
        ("def_success_rate_allowed_last3", "diff_def_success_rate_allowed_last3"),
        ("def_success_rate_allowed_last5", "diff_def_success_rate_allowed_last5"),
        ("off_explosive_rate_last3", "diff_off_explosive_rate_last3"),
        ("off_explosive_rate_last5", "diff_off_explosive_rate_last5"),
        ("def_explosive_rate_allowed_last3", "diff_def_explosive_rate_allowed_last3"),
        ("def_explosive_rate_allowed_last5", "diff_def_explosive_rate_allowed_last5"),
        ("off_pass_rate_last3", "diff_off_pass_rate_last3"),
        ("off_pass_rate_last5", "diff_off_pass_rate_last5"),
        ("off_turnover_rate_last3", "diff_off_turnover_rate_last3"),
        ("off_turnover_rate_last5", "diff_off_turnover_rate_last5"),
        ("def_takeaway_rate_last3", "diff_def_takeaway_rate_last3"),
        ("def_takeaway_rate_last5", "diff_def_takeaway_rate_last5"),
        ("off_sack_rate_last3", "diff_off_sack_rate_last3"),
        ("off_sack_rate_last5", "diff_off_sack_rate_last5"),
        ("def_sack_rate_last3", "diff_def_sack_rate_last3"),
        ("def_sack_rate_last5", "diff_def_sack_rate_last5"),
        ("net_success_rate_last3", "diff_net_success_rate_last3"),
        ("net_success_rate_last5", "diff_net_success_rate_last5"),
        ("net_explosive_rate_last3", "diff_net_explosive_rate_last3"),
        ("net_explosive_rate_last5", "diff_net_explosive_rate_last5"),
        ("team_strength_rating", "diff_team_strength_rating"),
    ]

    diff_exprs = []
    for base_name, diff_name in diff_pairs:
        home_col = f"home_{base_name}"
        away_col = f"away_{base_name}"
        if home_col in out.columns and away_col in out.columns:
            diff_exprs.append((pl.col(home_col) - pl.col(away_col)).alias(diff_name))

    if diff_exprs:
        out = out.with_columns(diff_exprs)

    # Useful binary targets
    out = out.with_columns([
        (pl.col("home_score") > pl.col("away_score")).alias("home_win"),
        (pl.col("target_margin") > 0).alias("home_win_margin_flag"),
    ])

    out = out.sort(["season", "week", "game_id"]).unique()

    return out


def save_outputs(df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"matchup_dataset_{season}.parquet"
    csv_path = OUT_ROOT / f"matchup_dataset_{season}.csv"
    schema_path = OUT_ROOT / f"matchup_dataset_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema_path.write_text(
        json.dumps({col: str(dtype) for col, dtype in df.schema.items()}, indent=2),
        encoding="utf-8",
    )

    print(f"Saved matchup_dataset {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df, season)
        except FileNotFoundError as exc:
            print(f"Skipping season {season}: {exc}")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()