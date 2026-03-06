from __future__ import annotations

from pathlib import Path
import json
import re
from typing import Iterable

import polars as pl


RAW_ROOT = Path("data/raw")
OUT_ROOT = Path("data/normalized")
SEASONS = [2022, 2023, 2024, 2025]


DATASET_DIRS = {
    "depth_charts": RAW_ROOT / "depth_charts",
    "injuries": RAW_ROOT / "injuries",
    "rosters_weekly": RAW_ROOT / "rosters_weekly",
    "snap_counts": RAW_ROOT / "snap_counts",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_name_value(name: str | None) -> str:
    if name is None:
        return ""
    x = name.lower().strip()

    # normalize punctuation
    x = x.replace("’", "'")
    x = x.replace("`", "'")
    x = x.replace("-", " ")

    # remove punctuation
    x = re.sub(r"[.,']", "", x)

    # remove common suffixes
    x = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", x)

    # collapse whitespace
    x = re.sub(r"\s+", " ", x).strip()
    return x


def normalize_team_value(team: str | None) -> str:
    if team is None:
        return ""
    return team.strip().upper()


def normalize_position_value(pos: str | None) -> str:
    if pos is None:
        return ""
    return pos.strip().upper()


def choose_first_existing(df: pl.DataFrame, candidates: Iterable[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def with_missing_column(df: pl.DataFrame, col_name: str, dtype: pl.DataType = pl.Utf8) -> pl.DataFrame:
    if col_name in df.columns:
        return df
    return df.with_columns(pl.lit(None, dtype=dtype).alias(col_name))


def coerce_season_week_types(df: pl.DataFrame) -> pl.DataFrame:
    exprs = []
    if "season" in df.columns:
        exprs.append(pl.col("season").cast(pl.Int64, strict=False).alias("season"))
    if "week" in df.columns:
        exprs.append(pl.col("week").cast(pl.Int64, strict=False).alias("week"))
    return df.with_columns(exprs) if exprs else df


def standardize_base_columns(df: pl.DataFrame, dataset_name: str) -> pl.DataFrame:
    """
    Create common columns:
      player_name, team, position, season, week
    while preserving raw source columns.
    """
    name_col = choose_first_existing(df, ["full_name", "player", "player_name", "name"])
    team_col = choose_first_existing(df, ["team", "club", "recent_team", "current_team"])
    position_col = choose_first_existing(df, ["position", "pos"])
    season_col = choose_first_existing(df, ["season"])
    week_col = choose_first_existing(df, ["week"])
    date_col = choose_first_existing(df, ["date", "game_date", "gameday", "report_date"])

    exprs = []

    if name_col:
        exprs.append(pl.col(name_col).cast(pl.Utf8, strict=False).alias("player_name"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Utf8).alias("player_name"))

    if team_col:
        exprs.append(pl.col(team_col).cast(pl.Utf8, strict=False).alias("team"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Utf8).alias("team"))

    if position_col:
        exprs.append(pl.col(position_col).cast(pl.Utf8, strict=False).alias("position"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Utf8).alias("position"))

    if season_col:
        exprs.append(pl.col(season_col).cast(pl.Int64, strict=False).alias("season"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Int64).alias("season"))

    if week_col:
        exprs.append(pl.col(week_col).cast(pl.Int64, strict=False).alias("week"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Int64).alias("week"))

    if date_col:
        exprs.append(pl.col(date_col).cast(pl.Utf8, strict=False).alias("source_date"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Utf8).alias("source_date"))

    exprs.extend(
        [
            pl.lit(dataset_name).alias("source_dataset"),
            pl.col("player_name")
            .map_elements(normalize_name_value, return_dtype=pl.Utf8)
            .alias("player_name_norm"),
            pl.col("team")
            .map_elements(normalize_team_value, return_dtype=pl.Utf8)
            .alias("team_norm"),
            pl.col("position")
            .map_elements(normalize_position_value, return_dtype=pl.Utf8)
            .alias("position_norm"),
        ]
    )

    # We need the base aliases to exist before using them in normalization.
    df = df.with_columns(exprs[:6])

    df = df.with_columns(
        [
            pl.lit(dataset_name).alias("source_dataset"),
            pl.col("player_name")
            .map_elements(normalize_name_value, return_dtype=pl.Utf8)
            .alias("player_name_norm"),
            pl.col("team")
            .map_elements(normalize_team_value, return_dtype=pl.Utf8)
            .alias("team_norm"),
            pl.col("position")
            .map_elements(normalize_position_value, return_dtype=pl.Utf8)
            .alias("position_norm"),
        ]
    )

    return coerce_season_week_types(df)


def dataset_specific_cleanup(df: pl.DataFrame, dataset_name: str) -> pl.DataFrame:
    """
    Preserve useful dataset-specific fields and create a few standardized aliases.
    """
    if dataset_name == "depth_charts":
        depth_col = choose_first_existing(df, ["depth_team", "depth_position", "depth", "order"])
        formation_col = choose_first_existing(df, ["formation"])
        gsis_col = choose_first_existing(df, ["gsis_id", "player_gsis_id"])

        exprs = []
        if depth_col:
            exprs.append(pl.col(depth_col).cast(pl.Utf8, strict=False).alias("depth_rank"))
        else:
            exprs.append(pl.lit(None, dtype=pl.Utf8).alias("depth_rank"))

        if formation_col:
            exprs.append(pl.col(formation_col).cast(pl.Utf8, strict=False).alias("formation"))
        else:
            exprs.append(pl.lit(None, dtype=pl.Utf8).alias("formation"))

        if gsis_col:
            exprs.append(pl.col(gsis_col).cast(pl.Utf8, strict=False).alias("gsis_id"))
        else:
            exprs.append(pl.lit(None, dtype=pl.Utf8).alias("gsis_id"))

        return df.with_columns(exprs)

    if dataset_name == "injuries":
        practice_col = choose_first_existing(df, ["practice_status", "practice", "practice_participation"])
        report_col = choose_first_existing(df, ["report_status", "injury_status"])
        game_col = choose_first_existing(df, ["game_status", "status"])
        injury_col = choose_first_existing(df, ["injury", "injury_type", "body_part"])

        exprs = []
        exprs.append(
            pl.col(practice_col).cast(pl.Utf8, strict=False).alias("practice_status")
            if practice_col else pl.lit(None, dtype=pl.Utf8).alias("practice_status")
        )
        exprs.append(
            pl.col(report_col).cast(pl.Utf8, strict=False).alias("report_status")
            if report_col else pl.lit(None, dtype=pl.Utf8).alias("report_status")
        )
        exprs.append(
            pl.col(game_col).cast(pl.Utf8, strict=False).alias("game_status")
            if game_col else pl.lit(None, dtype=pl.Utf8).alias("game_status")
        )
        exprs.append(
            pl.col(injury_col).cast(pl.Utf8, strict=False).alias("injury_type")
            if injury_col else pl.lit(None, dtype=pl.Utf8).alias("injury_type")
        )
        return df.with_columns(exprs)

    if dataset_name == "rosters_weekly":
        jersey_col = choose_first_existing(df, ["jersey_number", "jersey"])
        status_col = choose_first_existing(df, ["status", "roster_status"])
        height_col = choose_first_existing(df, ["height"])
        weight_col = choose_first_existing(df, ["weight"])
        age_col = choose_first_existing(df, ["age"])
        years_col = choose_first_existing(df, ["years_exp", "exp", "experience"])

        exprs = []
        exprs.append(
            pl.col(jersey_col).cast(pl.Utf8, strict=False).alias("jersey_number")
            if jersey_col else pl.lit(None, dtype=pl.Utf8).alias("jersey_number")
        )
        exprs.append(
            pl.col(status_col).cast(pl.Utf8, strict=False).alias("roster_status")
            if status_col else pl.lit(None, dtype=pl.Utf8).alias("roster_status")
        )
        exprs.append(
            pl.col(height_col).cast(pl.Utf8, strict=False).alias("height")
            if height_col else pl.lit(None, dtype=pl.Utf8).alias("height")
        )
        exprs.append(
            pl.col(weight_col).cast(pl.Float64, strict=False).alias("weight")
            if weight_col else pl.lit(None, dtype=pl.Float64).alias("weight")
        )
        exprs.append(
            pl.col(age_col).cast(pl.Float64, strict=False).alias("age")
            if age_col else pl.lit(None, dtype=pl.Float64).alias("age")
        )
        exprs.append(
            pl.col(years_col).cast(pl.Float64, strict=False).alias("years_exp")
            if years_col else pl.lit(None, dtype=pl.Float64).alias("years_exp")
        )
        return df.with_columns(exprs)

    if dataset_name == "snap_counts":
        offense_col = choose_first_existing(df, ["offense_snaps", "off_snaps", "offense"])
        defense_col = choose_first_existing(df, ["defense_snaps", "def_snaps", "defense"])
        st_col = choose_first_existing(df, ["st_snaps", "special_teams_snaps", "special_teams"])
        off_pct_col = choose_first_existing(df, ["offense_pct", "off_pct"])
        def_pct_col = choose_first_existing(df, ["defense_pct", "def_pct"])
        st_pct_col = choose_first_existing(df, ["st_pct", "special_teams_pct"])

        exprs = []
        exprs.append(
            pl.col(offense_col).cast(pl.Float64, strict=False).alias("offense_snaps")
            if offense_col else pl.lit(None, dtype=pl.Float64).alias("offense_snaps")
        )
        exprs.append(
            pl.col(defense_col).cast(pl.Float64, strict=False).alias("defense_snaps")
            if defense_col else pl.lit(None, dtype=pl.Float64).alias("defense_snaps")
        )
        exprs.append(
            pl.col(st_col).cast(pl.Float64, strict=False).alias("special_teams_snaps")
            if st_col else pl.lit(None, dtype=pl.Float64).alias("special_teams_snaps")
        )
        exprs.append(
            pl.col(off_pct_col).cast(pl.Float64, strict=False).alias("offense_snap_pct")
            if off_pct_col else pl.lit(None, dtype=pl.Float64).alias("offense_snap_pct")
        )
        exprs.append(
            pl.col(def_pct_col).cast(pl.Float64, strict=False).alias("defense_snap_pct")
            if def_pct_col else pl.lit(None, dtype=pl.Float64).alias("defense_snap_pct")
        )
        exprs.append(
            pl.col(st_pct_col).cast(pl.Float64, strict=False).alias("special_teams_snap_pct")
            if st_pct_col else pl.lit(None, dtype=pl.Float64).alias("special_teams_snap_pct")
        )
        return df.with_columns(exprs)

    return df


def add_keys(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        [
            pl.concat_str(
                [
                    pl.col("team_norm").fill_null(""),
                    pl.lit("|"),
                    pl.col("player_name_norm").fill_null(""),
                    pl.lit("|"),
                    pl.col("position_norm").fill_null(""),
                ]
            ).alias("player_team_pos_key"),
            pl.concat_str(
                [
                    pl.col("season").cast(pl.Utf8).fill_null(""),
                    pl.lit("|"),
                    pl.col("week").cast(pl.Utf8).fill_null(""),
                    pl.lit("|"),
                    pl.col("team_norm").fill_null(""),
                    pl.lit("|"),
                    pl.col("player_name_norm").fill_null(""),
                    pl.lit("|"),
                    pl.col("position_norm").fill_null(""),
                ]
            ).alias("player_week_key"),
        ]
    )


def reorder_columns(df: pl.DataFrame) -> pl.DataFrame:
    preferred = [
        "source_dataset",
        "season",
        "week",
        "source_date",
        "team",
        "team_norm",
        "position",
        "position_norm",
        "player_name",
        "player_name_norm",
        "player_team_pos_key",
        "player_week_key",
    ]
    existing_preferred = [c for c in preferred if c in df.columns]
    remaining = [c for c in df.columns if c not in existing_preferred]
    return df.select(existing_preferred + remaining)


def save_normalized(df: pl.DataFrame, dataset_name: str, season: int) -> None:
    out_dir = OUT_ROOT / dataset_name
    ensure_dir(out_dir)

    parquet_path = out_dir / f"{dataset_name}_{season}_normalized.parquet"
    csv_path = out_dir / f"{dataset_name}_{season}_normalized.csv"
    schema_path = out_dir / f"{dataset_name}_{season}_normalized_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema = {col: str(dtype) for col, dtype in df.schema.items()}
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"Saved normalized {dataset_name} {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def normalize_one_file(dataset_name: str, path: Path) -> pl.DataFrame:
    df = pl.read_parquet(path)
    df = standardize_base_columns(df, dataset_name)
    df = dataset_specific_cleanup(df, dataset_name)
    df = add_keys(df)
    df = reorder_columns(df)
    return df


def main() -> None:
    ensure_dir(OUT_ROOT)

    for dataset_name, input_dir in DATASET_DIRS.items():
        if not input_dir.exists():
            print(f"Skipping missing directory: {input_dir}")
            continue

        for season in SEASONS:
            path = input_dir / f"{dataset_name}_{season}.parquet"
            if not path.exists():
                print(f"Missing file: {path}")
                continue

            try:
                df = normalize_one_file(dataset_name, path)
                save_normalized(df, dataset_name, season)
            except Exception as exc:
                print(f"FAILED: {dataset_name} {season} -> {exc}")
                raise


if __name__ == "__main__":
    main()