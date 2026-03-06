from __future__ import annotations

from pathlib import Path
import json

import polars as pl


STARTERS_ROOT = Path("data/processed/actual_starters_from_snaps")
OUT_ROOT = Path("data/processed/team_lineup_features")
SEASONS = [2022, 2023, 2024, 2025]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_if_exists(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_parquet(path)


def add_is_returning_from_prior_week(df: pl.DataFrame) -> pl.DataFrame:
    """
    Marks whether the same player/team appeared in the immediately prior week.
    """
    current = (
        df.select(["season", "week", "team_norm", "player_name_norm"])
        .unique()
        .rename({"week": "current_week"})
    )

    prior = (
        df.select(["season", "week", "team_norm", "player_name_norm"])
        .unique()
        .with_columns((pl.col("week") + 1).alias("current_week"))
        .drop("week")
        .with_columns(pl.lit(True).alias("was_on_prior_week"))
    )

    joined = current.join(
        prior,
        on=["season", "current_week", "team_norm", "player_name_norm"],
        how="left",
    )

    return joined.rename({"current_week": "week"}).with_columns(
        pl.col("was_on_prior_week").fill_null(False)
    )


def build_one_season(season: int) -> pl.DataFrame:
    path = STARTERS_ROOT / f"actual_starters_from_snaps_{season}.parquet"
    df = read_if_exists(path)
    if df is None:
        raise FileNotFoundError(f"Missing actual starters from snaps for season {season}")

    needed = [
        "season",
        "week",
        "team",
        "team_norm",
        "player_name",
        "player_name_norm",
        "position_group",
        "starter_slot",
        "rank_snap_pct",
        "rank_snaps",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {missing}")

    df = df.select(needed).unique()

    continuity = add_is_returning_from_prior_week(df)

    df = df.join(
        continuity,
        on=["season", "week", "team_norm", "player_name_norm"],
        how="left",
    ).with_columns(
        pl.col("was_on_prior_week").fill_null(False)
    )

    # Overall team-week features
    overall = (
        df.group_by(["season", "week", "team", "team_norm"])
        .agg([
            pl.len().alias("num_starters_found"),
            pl.col("was_on_prior_week").cast(pl.Int64).sum().alias("num_returning_starters"),
            pl.col("rank_snap_pct").mean().alias("avg_starter_snap_pct"),
            pl.col("rank_snap_pct").sum().alias("sum_starter_snap_pct"),
            pl.col("rank_snaps").mean().alias("avg_starter_snaps"),
            pl.col("rank_snaps").sum().alias("sum_starter_snaps"),
            pl.col("player_name_norm")
            .filter(pl.col("starter_slot") == "QB1")
            .first()
            .alias("qb1_name_norm"),
            pl.col("player_name")
            .filter(pl.col("starter_slot") == "QB1")
            .first()
            .alias("qb1_name"),
            (pl.col("starter_slot") == "QB1").any().alias("has_qb1"),
        ])
    )

    # Position-group counts
    counts = (
        df.group_by(["season", "week", "team_norm", "position_group"])
        .agg([
            pl.len().alias("group_count"),
            pl.col("was_on_prior_week").cast(pl.Int64).sum().alias("group_returning_count"),
            pl.col("rank_snap_pct").mean().alias("group_avg_snap_pct"),
            pl.col("rank_snap_pct").sum().alias("group_sum_snap_pct"),
            pl.col("rank_snaps").mean().alias("group_avg_snaps"),
            pl.col("rank_snaps").sum().alias("group_sum_snaps"),
        ])
    )

    # Pivot counts
    count_pivot = counts.pivot(
        values="group_count",
        index=["season", "week", "team_norm"],
        on="position_group",
        aggregate_function="first",
    )
    count_pivot = count_pivot.rename({
        c: f"{c.lower()}_starter_count"
        for c in count_pivot.columns
        if c not in {"season", "week", "team_norm"}
    })

    # Pivot returning counts
    returning_pivot = counts.pivot(
        values="group_returning_count",
        index=["season", "week", "team_norm"],
        on="position_group",
        aggregate_function="first",
    )
    returning_pivot = returning_pivot.rename({
        c: f"{c.lower()}_returning_count"
        for c in returning_pivot.columns
        if c not in {"season", "week", "team_norm"}
    })

    # Pivot average snap pct
    avg_pct_pivot = counts.pivot(
        values="group_avg_snap_pct",
        index=["season", "week", "team_norm"],
        on="position_group",
        aggregate_function="first",
    )
    avg_pct_pivot = avg_pct_pivot.rename({
        c: f"{c.lower()}_avg_snap_pct"
        for c in avg_pct_pivot.columns
        if c not in {"season", "week", "team_norm"}
    })

    # Pivot total snap pct
    sum_pct_pivot = counts.pivot(
        values="group_sum_snap_pct",
        index=["season", "week", "team_norm"],
        on="position_group",
        aggregate_function="first",
    )
    sum_pct_pivot = sum_pct_pivot.rename({
        c: f"{c.lower()}_sum_snap_pct"
        for c in sum_pct_pivot.columns
        if c not in {"season", "week", "team_norm"}
    })

    # Join them together
    out = overall.join(
        count_pivot, on=["season", "week", "team_norm"], how="left"
    ).join(
        returning_pivot, on=["season", "week", "team_norm"], how="left"
    ).join(
        avg_pct_pivot, on=["season", "week", "team_norm"], how="left"
    ).join(
        sum_pct_pivot, on=["season", "week", "team_norm"], how="left"
    )

    # QB continuity
        # QB continuity
    qb_prev = (
        out.select(["season", "week", "team_norm", "qb1_name_norm"])
        .rename({"qb1_name_norm": "prev_qb1_name_norm"})
        .with_columns((pl.col("week") + 1).alias("week"))
    )

    out = out.join(
        qb_prev,
        on=["season", "week", "team_norm"],
        how="left",
    ).with_columns([
        (
            pl.col("qb1_name_norm").is_not_null()
            & pl.col("prev_qb1_name_norm").is_not_null()
            & (pl.col("qb1_name_norm") == pl.col("prev_qb1_name_norm"))
        ).alias("qb1_same_as_prior_week")
    ])


    # Fill null numeric columns with 0 where appropriate
    numeric_fill_zero = [
        c for c, dtype in out.schema.items()
        if dtype in {pl.Int64, pl.Int32, pl.Float64, pl.Float32}
        and c not in {"season", "week"}
    ]
    out = out.with_columns([
        pl.col(c).fill_null(0) for c in numeric_fill_zero
    ])

    # Sort nicely
    out = out.sort(["season", "week", "team_norm"])

    return out


def save_outputs(df: pl.DataFrame, season: int) -> None:
    ensure_dir(OUT_ROOT)

    parquet_path = OUT_ROOT / f"team_lineup_features_{season}.parquet"
    csv_path = OUT_ROOT / f"team_lineup_features_{season}.csv"
    schema_path = OUT_ROOT / f"team_lineup_features_{season}_schema.json"

    df.write_parquet(parquet_path)
    df.write_csv(csv_path)

    schema_path.write_text(
        json.dumps({col: str(dtype) for col, dtype in df.schema.items()}, indent=2),
        encoding="utf-8",
    )

    print(f"Saved team_lineup_features {season}")
    print(f"  rows={df.height:,}, cols={df.width}")
    print(f"  {parquet_path}")


def main() -> None:
    ensure_dir(OUT_ROOT)

    for season in SEASONS:
        try:
            df = build_one_season(season)
            save_outputs(df, season)
        except FileNotFoundError:
            print(f"Skipping season {season}: missing actual starters from snaps")
        except Exception as exc:
            print(f"FAILED season {season}: {exc}")
            raise


if __name__ == "__main__":
    main()