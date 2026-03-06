from __future__ import annotations

from pathlib import Path
import json

import polars as pl


NORM_ROOT = Path("data/normalized")
OUT_ROOT = Path("data/processed/player_week_status")
SEASONS = [2022, 2023, 2024, 2025]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_if_exists(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_parquet(path)


def make_join_keys(df: pl.DataFrame) -> pl.DataFrame:
    needed = {
        "season": pl.Int64,
        "week": pl.Int64,
        "team_norm": pl.Utf8,
        "player_name_norm": pl.Utf8,
        "position_norm": pl.Utf8,
    }
    for col, dtype in needed.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))
    return df


def backfill_identity_columns(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        pl.when(pl.col("team").is_null() | (pl.col("team") == ""))
        .then(pl.col("team_norm"))
        .otherwise(pl.col("team"))
        .alias("team"),

        pl.when(pl.col("position").is_null() | (pl.col("position") == ""))
        .then(pl.col("position_norm"))
        .otherwise(pl.col("position"))
        .alias("position"),

        pl.when(pl.col("player_name").is_null() | (pl.col("player_name") == ""))
        .then(pl.col("player_name_norm"))
        .otherwise(pl.col("player_name"))
        .alias("player_name"),
    ])


def prep_depth(df: pl.DataFrame) -> pl.DataFrame:
    df = make_join_keys(df)

    cols = [
        "season",
        "week",
        "team",
        "team_norm",
        "position",
        "position_norm",
        "player_name",
        "player_name_norm",
        "depth_rank",
        "source_date",
        "player_team_pos_key",
        "player_week_key",
    ]
    existing = [c for c in cols if c in df.columns]

    return (
        df.select(existing)
        .rename({
            "team": "team_depth",
            "position": "position_depth",
            "player_name": "player_name_depth",
        })
        .unique()
        .with_columns(pl.lit(True).alias("has_depth_chart"))
    )


def prep_injuries(df: pl.DataFrame) -> pl.DataFrame:
    df = make_join_keys(df)

    cols = [
        "season",
        "week",
        "team",
        "team_norm",
        "position",
        "position_norm",
        "player_name",
        "player_name_norm",
        "practice_status",
        "report_status",
        "game_status",
        "injury_type",
    ]
    existing = [c for c in cols if c in df.columns]

    return (
        df.select(existing)
        .rename({
            "team": "team_inj",
            "position": "position_inj",
            "player_name": "player_name_inj",
        })
        .unique()
        .with_columns(pl.lit(True).alias("has_injury_report"))
    )


def prep_rosters(df: pl.DataFrame) -> pl.DataFrame:
    df = make_join_keys(df)

    cols = [
        "season",
        "week",
        "team",
        "team_norm",
        "position",
        "position_norm",
        "player_name",
        "player_name_norm",
        "roster_status",
        "jersey_number",
        "years_exp",
        "age",
        "height",
        "weight",
    ]
    existing = [c for c in cols if c in df.columns]

    rename_map = {}
    if "team" in existing:
        rename_map["team"] = "team_rost"
    if "position" in existing:
        rename_map["position"] = "position_rost"
    if "player_name" in existing:
        rename_map["player_name"] = "player_name_rost"

    return (
        df.select(existing)
        .rename(rename_map)
        .unique()
        .with_columns(pl.lit(True).alias("has_roster_record"))
    )


def prep_snap_counts(df: pl.DataFrame) -> pl.DataFrame:
    df = make_join_keys(df)

    for col in [
        "offense_snaps", "defense_snaps", "special_teams_snaps",
        "offense_snap_pct", "defense_snap_pct", "special_teams_snap_pct"
    ]:
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))

    cols = [
        "season",
        "week",
        "team",
        "team_norm",
        "position",
        "position_norm",
        "player_name",
        "player_name_norm",
        "offense_snaps",
        "defense_snaps",
        "special_teams_snaps",
        "offense_snap_pct",
        "defense_snap_pct",
        "special_teams_snap_pct",
    ]
    existing = [c for c in cols if c in df.columns]

    snap = df.select(existing)

    if "team" in snap.columns:
        snap = snap.rename({"team": "team_snap"})
    if "position" in snap.columns:
        snap = snap.rename({"position": "position_snap"})
    if "player_name" in snap.columns:
        snap = snap.rename({"player_name": "player_name_snap"})

    snap = snap.group_by(
        ["season", "week", "team_norm", "player_name_norm"]
    ).agg([
        pl.col("team_snap").drop_nulls().first(),
        pl.col("position_snap").drop_nulls().first(),
        pl.col("position_norm").drop_nulls().first(),
        pl.col("player_name_snap").drop_nulls().first(),
        pl.col("offense_snaps").max(),
        pl.col("defense_snaps").max(),
        pl.col("special_teams_snaps").max(),
        pl.col("offense_snap_pct").max(),
        pl.col("defense_snap_pct").max(),
        pl.col("special_teams_snap_pct").max(),
    ]).with_columns(
        pl.lit(True).alias("has_snap_record")
    )

    return snap

def normalize_text_columns(df: pl.DataFrame) -> pl.DataFrame:
    text_cols = [
        "depth_rank",
        "practice_status",
        "report_status",
        "game_status",
        "injury_type",
        "roster_status",
        "team",
        "position",
        "player_name",
    ]
    exprs = []
    for c in text_cols:
        if c in df.columns:
            exprs.append(
                pl.col(c)
                .cast(pl.Utf8, strict=False)
                .str.strip_chars()
                .alias(c)
            )
    return df.with_columns(exprs) if exprs else df


def add_position_group(df: pl.DataFrame) -> pl.DataFrame:
    if "position_norm" not in df.columns:
        return df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("position_group"))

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


def add_status_flags(df: pl.DataFrame) -> pl.DataFrame:
    for col in ["practice_status", "report_status", "game_status", "roster_status", "depth_rank"]:
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias(col))

    out_keywords = ["out", "doubtful", "reserve", "ir", "injured reserve", "suspended"]
    limited_keywords = ["questionable", "limited"]
    active_keywords = ["active", "available", "full"]
    roster_not_active_keywords = ["cut", "reserve", "res", "ina", "suspended", "retired"]

    def contains_any_expr(col_name: str, keywords: list[str]) -> pl.Expr:
        expr = pl.lit(False)
        for kw in keywords:
            expr = expr | (
                pl.col(col_name)
                .cast(pl.Utf8, strict=False)
                .str.to_lowercase()
                .fill_null("")
                .str.contains(kw, literal=True)
            )
        return expr

    game_out = contains_any_expr("game_status", out_keywords)
    report_out = contains_any_expr("report_status", out_keywords)
    roster_out = contains_any_expr("roster_status", out_keywords)
    roster_not_active = contains_any_expr("roster_status", roster_not_active_keywords)

    questionable = (
        contains_any_expr("game_status", limited_keywords)
        | contains_any_expr("report_status", limited_keywords)
    )
    practice_full = contains_any_expr("practice_status", active_keywords)

    df = df.with_columns(
        pl.col("depth_rank").cast(pl.Int64, strict=False).alias("depth_num")
    )

    df = df.with_columns([
        (
            pl.col("has_roster_record").fill_null(False)
            & (~roster_not_active)
        ).alias("on_roster"),

        (~(game_out | report_out | roster_out)).alias("not_ruled_out"),

        pl.when(game_out | report_out | roster_out | roster_not_active)
        .then(False)
        .when(questionable)
        .then(True)
        .otherwise(True)
        .alias("likely_available"),

        pl.when(
            (
                pl.col("has_roster_record").fill_null(False)
                & (~roster_not_active)
                & (~(game_out | report_out | roster_out))
            )
            & (
                (pl.col("depth_num").is_not_null() & (pl.col("depth_num") <= 1))
                | practice_full
            )
        )
        .then(True)
        .otherwise(False)
        .alias("eligible_to_start"),
    ])

    return df


def add_preferred_identity(df: pl.DataFrame) -> pl.DataFrame:
    for col, dtype in {
        "team_depth": pl.Utf8,
        "team_inj": pl.Utf8,
        "team_rost": pl.Utf8,
        "team_snap": pl.Utf8,
        "position_depth": pl.Utf8,
        "position_inj": pl.Utf8,
        "position_rost": pl.Utf8,
        "position_snap": pl.Utf8,
        "player_name_depth": pl.Utf8,
        "player_name_inj": pl.Utf8,
        "player_name_rost": pl.Utf8,
        "player_name_snap": pl.Utf8,
        "source_date": pl.Utf8,
        "player_team_pos_key": pl.Utf8,
        "player_week_key": pl.Utf8,
    }.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))

    return df.with_columns([
        pl.coalesce([
            pl.col("team_depth"),
            pl.col("team_inj"),
            pl.col("team_rost"),
            pl.col("team_snap"),
            pl.col("team_norm"),
        ]).alias("team"),

        pl.coalesce([
            pl.col("position_depth"),
            pl.col("position_inj"),
            pl.col("position_rost"),
            pl.col("position_snap"),
            pl.col("position_norm"),
        ]).alias("position"),

        pl.coalesce([
            pl.col("player_name_depth"),
            pl.col("player_name_inj"),
            pl.col("player_name_rost"),
            pl.col("player_name_snap"),
            pl.col("player_name_norm"),
        ]).alias("player_name"),
    ])


def rebuild_keys(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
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
    ])


def reorder_columns(df: pl.DataFrame) -> pl.DataFrame:
    preferred = [
        "season",
        "week",
        "team",
        "team_norm",
        "position",
        "position_norm",
        "position_group",
        "player_name",
        "player_name_norm",
        "depth_rank",
        "depth_num",
        "practice_status",
        "report_status",
        "game_status",
        "injury_type",
        "roster_status",
        "on_roster",
        "not_ruled_out",
        "likely_available",
        "eligible_to_start",
        "has_depth_chart",
        "has_injury_report",
        "has_roster_record",
        "has_snap_record",
        "offense_snaps",
        "defense_snaps",
        "special_teams_snaps",
        "offense_snap_pct",
        "defense_snap_pct",
        "special_teams_snap_pct",
        "source_date",
        "player_team_pos_key",
        "player_week_key",
        "jersey_number",
        "years_exp",
        "age",
        "height",
        "weight",
    ]
    existing = [c for c in preferred if c in df.columns]
    rest = [c for c in df.columns if c not in existing]
    return df.select(existing + rest)


def save_outputs(df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"player_week_status_{season}.parquet"
    csv_path = OUT_ROOT / f"player_week_status_{season}.csv"
    schema_path = OUT_ROOT / f"player_week_status_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema = {col: str(dtype) for col, dtype in df.schema.items()}
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"Saved player_week_status {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def build_one_season(season: int) -> pl.DataFrame:
    depth_path = NORM_ROOT / "depth_charts" / f"depth_charts_{season}_normalized.parquet"
    inj_path = NORM_ROOT / "injuries" / f"injuries_{season}_normalized.parquet"
    rost_path = NORM_ROOT / "rosters_weekly" / f"rosters_weekly_{season}_normalized.parquet"
    snap_path = NORM_ROOT / "snap_counts" / f"snap_counts_{season}_normalized.parquet"

    depth = read_if_exists(depth_path)
    injuries = read_if_exists(inj_path)
    rosters = read_if_exists(rost_path)
    snap_counts = read_if_exists(snap_path)

    if depth is None and injuries is None and rosters is None and snap_counts is None:
        raise FileNotFoundError(f"No normalized inputs found for season {season}")

    base = None

    if depth is not None:
        base = prep_depth(depth)

    if injuries is not None:
        inj_p = prep_injuries(injuries)
        base = inj_p if base is None else base.join(
            inj_p,
            on=["season", "week", "team_norm", "player_name_norm", "position_norm"],
            how="full",
            coalesce=True,
        )

    if rosters is not None:
        rost_p = prep_rosters(rosters)
        base = rost_p if base is None else base.join(
            rost_p,
            on=["season", "week", "team_norm", "player_name_norm", "position_norm"],
            how="full",
            coalesce=True,
        )

    if snap_counts is not None:
        snap_p = prep_snap_counts(snap_counts)
        base = snap_p if base is None else base.join(
            snap_p,
            on=["season", "week", "team_norm", "player_name_norm"],
            how="left",
            coalesce=True,
        )

    assert base is not None

    base = add_preferred_identity(base)
    base = backfill_identity_columns(base)
    base = rebuild_keys(base)
    base = normalize_text_columns(base)
    base = add_position_group(base)
    base = add_status_flags(base)
    base = reorder_columns(base)

    base = base.filter(
        pl.col("season").is_not_null()
        & pl.col("week").is_not_null()
        & pl.col("team_norm").is_not_null() & (pl.col("team_norm") != "")
        & pl.col("player_name_norm").is_not_null() & (pl.col("player_name_norm") != "")
        & pl.col("position_norm").is_not_null() & (pl.col("position_norm") != "")
    )

    base = base.unique()

    return base


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df, season)
        except FileNotFoundError:
            print(f"Skipping season {season}: no normalized inputs found")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()