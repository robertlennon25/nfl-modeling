from pathlib import Path
import polars as pl

STATUS_PATH = Path("data/processed/player_week_status/player_week_status_2024.parquet")
SNAP_PATH = Path("data/normalized/snap_counts/snap_counts_2024_normalized.parquet")


def main() -> None:
    status = pl.read_parquet(STATUS_PATH)
    snaps = pl.read_parquet(SNAP_PATH)

    status_keys = (
        status.select([
            "season", "week", "team_norm", "player_name_norm", "position_norm",
            "player_name", "team", "position"
        ])
        .unique()
        .with_columns(pl.lit(True).alias("in_status"))
    )

    snap_keys = (
        snaps.select([
            "season", "week", "team_norm", "player_name_norm", "position_norm",
            "player_name", "team", "position",
            "offense_snap_pct", "defense_snap_pct", "special_teams_snap_pct"
        ])
        .unique()
        .with_columns(pl.lit(True).alias("in_snaps"))
    )

    # Match on season/week/team/player only
    joined = status_keys.join(
        snap_keys,
        on=["season", "week", "team_norm", "player_name_norm"],
        how="left",
        suffix="_snap",
    )

    missing = joined.filter(pl.col("in_snaps").is_null())

    print("\nMissing snap matches:")
    print(missing.select([
        "season", "week", "team_norm",
        "player_name", "player_name_norm",
        "position", "position_norm"
    ]).head(100))

    print(f"\nTotal status rows: {status_keys.height}")
    print(f"Missing snap matches: {missing.height}")

    # Also show rows where same player matched but position differs
    matched = joined.filter(pl.col("in_snaps").is_not_null())

    position_mismatch = matched.filter(
        pl.col("position_norm") != pl.col("position_norm_snap")
    )

    print("\nMatched but position mismatch:")
    print(position_mismatch.select([
        "season", "week", "team_norm",
        "player_name", "player_name_norm",
        "position", "position_norm",
        "position_snap", "position_norm_snap"
    ]).head(100))


if __name__ == "__main__":
    main()