from __future__ import annotations

from pathlib import Path
import json

import polars as pl


RAW_PBP_ROOT = Path("data/raw/pbps")
OUT_ROOT = Path("data/processed/team_week_pbp_features")
SEASONS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_pbp_csv(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=10000, ignore_errors=True)


def add_missing_columns(df: pl.DataFrame) -> pl.DataFrame:
    defaults = {
        "season": pl.Int64,
        "week": pl.Int64,
        "game_id": pl.Utf8,
        "home_team": pl.Utf8,
        "away_team": pl.Utf8,
        "posteam": pl.Utf8,
        "defteam": pl.Utf8,
        "play_type": pl.Utf8,
        "epa": pl.Float64,
        "success": pl.Float64,
        "yards_gained": pl.Float64,
        "interception": pl.Float64,
        "fumble_lost": pl.Float64,
        "sack": pl.Float64,
        "pass": pl.Float64,
        "rush": pl.Float64,
        "touchdown": pl.Float64,
        "home_score": pl.Float64,
        "away_score": pl.Float64,
        "total_home_score": pl.Float64,
        "total_away_score": pl.Float64,
        "game_date": pl.Utf8,
    }

    for col, dtype in defaults.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))

    return df


def prepare_pbp(df: pl.DataFrame) -> pl.DataFrame:
    df = add_missing_columns(df)
    date_source = "gameday" if "game_date" in df.columns else None
    if date_source is not None:
        df = df.with_columns(
            pl.col(date_source).cast(pl.Utf8, strict=False).alias("gameday")
        )
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("gameday")
        )

    df = df.with_columns([
        pl.col("season").cast(pl.Int64, strict=False),
        pl.col("week").cast(pl.Int64, strict=False),
        pl.col("epa").cast(pl.Float64, strict=False),
        pl.col("success").cast(pl.Float64, strict=False),
        pl.col("yards_gained").cast(pl.Float64, strict=False),
        pl.col("interception").cast(pl.Float64, strict=False).fill_null(0),
        pl.col("fumble_lost").cast(pl.Float64, strict=False).fill_null(0),
        pl.col("sack").cast(pl.Float64, strict=False).fill_null(0),
        pl.col("pass").cast(pl.Float64, strict=False).fill_null(0),
        pl.col("rush").cast(pl.Float64, strict=False).fill_null(0),
        pl.col("touchdown").cast(pl.Float64, strict=False).fill_null(0),
        pl.col("home_score").cast(pl.Float64, strict=False),
        pl.col("away_score").cast(pl.Float64, strict=False),
        pl.col("total_home_score").cast(pl.Float64, strict=False),
        pl.col("total_away_score").cast(pl.Float64, strict=False),
    ])

    # Prefer final score columns if present; otherwise fall back
    df = df.with_columns([
        pl.coalesce([pl.col("home_score"), pl.col("total_home_score")]).alias("final_home_score"),
        pl.coalesce([pl.col("away_score"), pl.col("total_away_score")]).alias("final_away_score"),
    ])

    # Keep offensive plays only
    valid_play_types = [
        "run", "pass", "no_play", "qb_kneel", "qb_spike"
    ]

    df = df.filter(
        pl.col("posteam").is_not_null()
        & pl.col("defteam").is_not_null()
        & pl.col("week").is_not_null()
        & pl.col("game_id").is_not_null()
        & (
            pl.col("play_type").is_in(valid_play_types)
            | (pl.col("pass") == 1)
            | (pl.col("rush") == 1)
            | (pl.col("sack") == 1)
        )
    )

    df = df.with_columns([
        pl.when((pl.col("pass") == 1) | (pl.col("sack") == 1))
        .then(1)
        .otherwise(0)
        .alias("is_pass_play"),

        pl.when(pl.col("rush") == 1)
        .then(1)
        .otherwise(0)
        .alias("is_rush_play"),

        pl.when((pl.col("interception") == 1) | (pl.col("fumble_lost") == 1))
        .then(1)
        .otherwise(0)
        .alias("is_turnover"),

        pl.when(
            ((pl.col("pass") == 1) | (pl.col("sack") == 1)) & (pl.col("yards_gained") >= 16)
        )
        .then(1)
        .when((pl.col("rush") == 1) & (pl.col("yards_gained") >= 12))
        .then(1)
        .otherwise(0)
        .alias("is_explosive"),
    ])

    return df


def build_team_game_scores(df: pl.DataFrame) -> pl.DataFrame:
    games = (
        df.select([
            "season", "week", "game_id", "home_team", "away_team",
            "gameday",
            "final_home_score", "final_away_score"
        ])
        .group_by(["season", "week", "game_id", "home_team", "away_team", "gameday"])
        .agg([
            pl.col("final_home_score").max().alias("home_score"),
            pl.col("final_away_score").max().alias("away_score"),
        ])
    )

    home_rows = games.select([
        "season",
        "week",
        "game_id",
        "gameday",
        pl.col("home_team").alias("team"),
        pl.col("away_team").alias("opponent"),
        pl.lit(1).alias("is_home"),
        pl.col("home_score").alias("points_for"),
        pl.col("away_score").alias("points_against"),
    ])

    away_rows = games.select([
        "season",
        "week",
        "game_id",
        "gameday",
        pl.col("away_team").alias("team"),
        pl.col("home_team").alias("opponent"),
        pl.lit(0).alias("is_home"),
        pl.col("away_score").alias("points_for"),
        pl.col("home_score").alias("points_against"),
    ])

    scores = pl.concat([home_rows, away_rows], how="vertical").with_columns([
        (pl.col("points_for") - pl.col("points_against")).alias("margin"),
        (pl.col("points_for") + pl.col("points_against")).alias("total_points"),
    ])

    return scores


def build_offense_features(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by(["season", "week", "game_id", pl.col("posteam").alias("team")])
        .agg([
            pl.len().alias("off_plays"),
            pl.col("is_pass_play").sum().alias("off_pass_plays"),
            pl.col("is_rush_play").sum().alias("off_rush_plays"),
            pl.col("epa").mean().alias("off_epa_per_play"),
            pl.col("success").mean().alias("off_success_rate"),
            pl.col("yards_gained").mean().alias("off_yards_per_play"),
            pl.col("is_explosive").mean().alias("off_explosive_rate"),
            pl.col("is_turnover").sum().alias("off_turnovers"),
            pl.col("sack").sum().alias("off_sacks_allowed"),
            pl.col("touchdown").sum().alias("off_touchdowns"),
        ])
        .with_columns([
            pl.when(pl.col("off_plays") > 0)
            .then(pl.col("off_pass_plays") / pl.col("off_plays"))
            .otherwise(None)
            .alias("off_pass_rate")
        ])
    )


def build_defense_features(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by(["season", "week", "game_id", pl.col("defteam").alias("team")])
        .agg([
            pl.len().alias("def_plays"),
            pl.col("epa").mean().alias("def_epa_per_play_allowed"),
            pl.col("success").mean().alias("def_success_rate_allowed"),
            pl.col("yards_gained").mean().alias("def_yards_per_play_allowed"),
            pl.col("is_explosive").mean().alias("def_explosive_rate_allowed"),
            pl.col("is_turnover").sum().alias("def_takeaways"),
            pl.col("sack").sum().alias("def_sacks_made"),
            pl.col("touchdown").sum().alias("def_touchdowns_allowed"),
        ])
    )


def build_one_season(season: int) -> pl.DataFrame:
    path = RAW_PBP_ROOT / f"play_by_play_{season}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")

    df = read_pbp_csv(path)
    df = prepare_pbp(df)

    scores = build_team_game_scores(df)
    off = build_offense_features(df)
    deff = build_defense_features(df)

    out = (
        scores.join(
            off,
            on=["season", "week", "game_id", "team"],
            how="left",
        )
        .join(
            deff,
            on=["season", "week", "game_id", "team"],
            how="left",
        )
        .sort(["season", "week", "team"])
    )

    # Fill some count columns with 0 where missing
    zero_fill_cols = [
        "off_plays", "off_pass_plays", "off_rush_plays",
        "off_turnovers", "off_sacks_allowed", "off_touchdowns",
        "def_plays", "def_takeaways", "def_sacks_made", "def_touchdowns_allowed",
    ]
    existing_zero_fill = [c for c in zero_fill_cols if c in out.columns]
    if existing_zero_fill:
        out = out.with_columns([pl.col(c).fill_null(0) for c in existing_zero_fill])

    return out


def save_outputs(df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"team_week_pbp_features_{season}.parquet"
    csv_path = OUT_ROOT / f"team_week_pbp_features_{season}.csv"
    schema_path = OUT_ROOT / f"team_week_pbp_features_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema_path.write_text(
        json.dumps({col: str(dtype) for col, dtype in df.schema.items()}, indent=2),
        encoding="utf-8",
    )

    print(f"Saved team_week_pbp_features {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df, season)
        except FileNotFoundError:
            print(f"Skipping season {season}: missing PBP file")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()