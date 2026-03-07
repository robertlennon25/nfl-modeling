from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import polars as pl
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MATCHUP_ROOT = PROJECT_ROOT / "data/processed/matchup_dataset"
ROLLING_ROOT = PROJECT_ROOT / "data/processed/team_week_rolling_features"
LINEUP_ROOT = PROJECT_ROOT / "data/processed/team_lineup_features"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"


def load_artifact_bundle(bundle_dir: Path):
    model = joblib.load(bundle_dir / "model.pkl")
    scaler = joblib.load(bundle_dir / "scaler.pkl")
    metadata = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, scaler, metadata


def load_parquet_dir(root: Path, prefix: str, seasons: list[int]) -> pl.DataFrame:
    dfs = []
    for season in seasons:
        path = root / f"{prefix}_{season}.parquet"
        if path.exists():
            dfs.append(pl.read_parquet(path))
    if not dfs:
        raise FileNotFoundError(f"No files found for {prefix} in {root}")
    return pl.concat(dfs, how="diagonal_relaxed")


def build_feature_array(row_df: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
    existing = [c for c in feature_names if c in row_df.columns]
    missing = [c for c in feature_names if c not in row_df.columns]

    X = row_df.select(existing)

    for c in missing:
        X = X.with_columns(pl.lit(0.0).alias(c))

    X = (
        X.select(feature_names)
        .with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in feature_names])
        .fill_null(0.0)
    )

    return X.to_numpy()


def simulate_scores(
    pred_margin: float,
    pred_total: float,
    margin_std: float,
    total_std: float,
    n: int = 10000,
):
    margin_samples = np.random.normal(pred_margin, margin_std, n)
    total_samples = np.random.normal(pred_total, total_std, n)

    home_scores = (total_samples + margin_samples) / 2.0
    away_scores = (total_samples - margin_samples) / 2.0

    return home_scores, away_scores


def try_historical_matchup_row(
    season: int,
    week: int,
    home_team: str,
    away_team: str,
) -> pl.DataFrame:
    df = load_parquet_dir(MATCHUP_ROOT, "matchup_dataset", [season])

    row = df.filter(
        (pl.col("season") == season)
        & (pl.col("week") == week)
        & (pl.col("home_team") == home_team)
        & (pl.col("away_team") == away_team)
    )

    return row


def get_team_snapshot(
    df: pl.DataFrame,
    team_col: str,
    team: str,
    season: int | None = None,
    week: int | None = None,
    recency_rank: int = 4,
) -> pl.DataFrame:
    out = df.filter(pl.col(team_col) == team)

    if season is not None:
        out = out.filter(pl.col("season") == season)

    if week is not None:
        out = out.filter(pl.col("week") == week)

    if out.height == 0:
        raise ValueError(
            f"No snapshot found for team={team}, season={season}, week={week}"
        )

    out = out.sort(["season", "week"], descending=[True, True]).unique(
        subset=["season", "week", team_col]
    )

    if week is not None:
        # exact requested week
        return out.head(1)

    # otherwise choose nth most recent row, default 4th
    idx = min(max(recency_rank - 1, 0), out.height - 1)
    return out.slice(idx, 1)


def prefix_columns(df: pl.DataFrame, prefix: str, exclude: set[str]) -> pl.DataFrame:
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in exclude}
    return df.rename(rename_map)


def build_synthetic_matchup_row(
    home_team: str,
    away_team: str,
    season: int | None = None,
    week: int | None = None,
    recency_rank: int = 4,
) -> pl.DataFrame:
    all_seasons = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
    rolling = load_parquet_dir(ROLLING_ROOT, "team_week_rolling_features", all_seasons)
    lineup = load_parquet_dir(LINEUP_ROOT, "team_lineup_features", [2022, 2023, 2024, 2025])

    home_roll = get_team_snapshot(rolling, "team", home_team, season, week, recency_rank)
    away_roll = get_team_snapshot(rolling, "team", away_team, season, week, recency_rank)

    home_line = get_team_snapshot(lineup, "team", home_team, season, week, recency_rank)
    away_line = get_team_snapshot(lineup, "team", away_team, season, week, recency_rank)

    # use the selected season/week labels from the home snapshot
    use_season = int(home_roll["season"][0])
    use_week = int(home_roll["week"][0])

    home_roll = prefix_columns(
        home_roll.drop([c for c in ["opponent", "is_home", "game_id"] if c in home_roll.columns]),
        "home_",
        exclude={"season", "week", "team", "gameday"},
    ).rename({"team": "home_team"})

    away_roll = prefix_columns(
        away_roll.drop([c for c in ["opponent", "is_home", "game_id"] if c in away_roll.columns]),
        "away_",
        exclude={"season", "week", "team", "gameday"},
    ).rename({"team": "away_team"})

    home_line = prefix_columns(
        home_line,
        "home_",
        exclude={"season", "week", "team"},
    ).rename({"team": "home_team"})

    away_line = prefix_columns(
        away_line,
        "away_",
        exclude={"season", "week", "team"},
    ).rename({"team": "away_team"})

    row = (
        pl.DataFrame(
            {
                "season": [use_season],
                "week": [use_week],
                "game_id": [f"SIM_{use_season}_{use_week}_{away_team}_{home_team}"],
                "home_team": [home_team],
                "away_team": [away_team],
            }
        )
        .join(home_roll, on=["season", "week", "home_team"], how="left")
        .join(away_roll, on=["season", "week", "away_team"], how="left")
        .join(home_line, on=["season", "week", "home_team"], how="left")
        .join(away_line, on=["season", "week", "away_team"], how="left")
    )

    row = row.with_columns(pl.lit(1).alias("home_field_adv"))

    if "home_days_rest" in row.columns and "away_days_rest" in row.columns:
        row = row.with_columns(
            (pl.col("home_days_rest") - pl.col("away_days_rest")).alias("diff_days_rest")
        )

    if "home_is_bye_week_after" in row.columns and "away_is_bye_week_after" in row.columns:
        row = row.with_columns(
            (
                pl.col("home_is_bye_week_after").cast(pl.Int64)
                - pl.col("away_is_bye_week_after").cast(pl.Int64)
            ).alias("diff_bye_week_flag")
        )

    diff_pairs = [
        ("net_epa_last3", "diff_net_epa_last3"),
        ("net_epa_last5", "diff_net_epa_last5"),
        ("points_for_last3", "diff_points_for_last3"),
        ("points_against_last3", "diff_points_against_last3"),
        ("off_success_rate_last3", "diff_off_success_rate_last3"),
        ("off_success_rate_last5", "diff_off_success_rate_last5"),
        ("def_success_rate_allowed_last3", "diff_def_success_rate_allowed_last3"),
        ("def_success_rate_allowed_last5", "diff_def_success_rate_allowed_last5"),
        ("net_success_rate_last3", "diff_net_success_rate_last3"),
        ("net_success_rate_last5", "diff_net_success_rate_last5"),
        ("off_explosive_rate_last3", "diff_off_explosive_rate_last3"),
        ("off_explosive_rate_last5", "diff_off_explosive_rate_last5"),
        ("def_explosive_rate_allowed_last3", "diff_def_explosive_rate_allowed_last3"),
        ("def_explosive_rate_allowed_last5", "diff_def_explosive_rate_allowed_last5"),
        ("net_explosive_rate_last3", "diff_net_explosive_rate_last3"),
        ("net_explosive_rate_last5", "diff_net_explosive_rate_last5"),
        ("off_pass_rate_last3", "diff_off_pass_rate_last3"),
        ("off_pass_rate_last5", "diff_off_pass_rate_last5"),
        ("off_turnover_rate_last3", "diff_off_turnover_rate_last3"),
        ("off_turnover_rate_last5", "diff_off_turnover_rate_last5"),
        ("def_takeaway_rate_last3", "diff_def_takeaway_rate_last3"),
        ("def_takeaway_rate_last5", "diff_def_takeaway_rate_last5"),
        ("def_sack_rate_last3", "diff_def_sack_rate_last3"),
        ("def_sack_rate_last5", "diff_def_sack_rate_last5"),
        ("team_strength_rating", "diff_team_strength_rating"),
        ("num_returning_starters", "diff_num_returning_starters"),
        ("avg_starter_snap_pct", "diff_avg_starter_snap_pct"),
        ("sum_starter_snap_pct", "diff_sum_starter_snap_pct"),
    ]

    diff_exprs = []
    for base_name, diff_name in diff_pairs:
        home_col = f"home_{base_name}"
        away_col = f"away_{base_name}"
        if home_col in row.columns and away_col in row.columns:
            diff_exprs.append((pl.col(home_col) - pl.col(away_col)).alias(diff_name))

    if diff_exprs:
        row = row.with_columns(diff_exprs)

    return row


def parse_args():
    parser = argparse.ArgumentParser(description="Simulate historical or synthetic NFL matchup.")
    parser.add_argument("--home", required=True, help="Home team abbreviation, e.g. BUF")
    parser.add_argument("--away", required=True, help="Away team abbreviation, e.g. KC")
    parser.add_argument("--season", type=int, default=None, help="Season to use")
    parser.add_argument("--week", type=int, default=None, help="Week to use")
    parser.add_argument(
        "--recency-rank",
        type=int,
        default=4,
        help="If no exact week is given, use nth most recent snapshot (default: 4)",
    )
    parser.add_argument(
        "--spread-line",
        type=float,
        default=-2.5,
        help="Example home spread line for cover probability",
    )
    parser.add_argument(
        "--total-line",
        type=float,
        default=48.5,
        help="Example total line for over probability",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    home_team = args.home.upper()
    away_team = args.away.upper()
    season = args.season
    week = args.week
    recency_rank = args.recency_rank

    if week is not None and season is None:
        raise ValueError("If --week is provided, --season must also be provided.")

    row = pl.DataFrame()
    mode = "synthetic"

    if season is not None and week is not None:
        try:
            row = try_historical_matchup_row(season, week, home_team, away_team)
            if row.height > 0:
                mode = "historical"
        except FileNotFoundError:
            row = pl.DataFrame()

    if row.height == 0:
        row = build_synthetic_matchup_row(
            home_team=home_team,
            away_team=away_team,
            season=season,
            week=week,
            recency_rank=recency_rank,
        )
        mode = "synthetic"

    log_model, log_scaler, log_meta = load_artifact_bundle(ARTIFACT_ROOT / "logistic_win")
    margin_model, margin_scaler, margin_meta = load_artifact_bundle(ARTIFACT_ROOT / "margin")
    total_model, total_scaler, total_meta = load_artifact_bundle(ARTIFACT_ROOT / "total")

    X_log = build_feature_array(row, log_meta["feature_names"])
    X_log_scaled = log_scaler.transform(X_log)
    log_home_win_prob = float(log_model.predict_proba(X_log_scaled)[:, 1][0])

    X_margin = build_feature_array(row, margin_meta["feature_names"])
    X_margin_scaled = margin_scaler.transform(X_margin)
    pred_margin = float(margin_model.predict(X_margin_scaled)[0])

    X_total = build_feature_array(row, total_meta["feature_names"])
    X_total_scaled = total_scaler.transform(X_total)
    pred_total = float(total_model.predict(X_total_scaled)[0])

    margin_std = float(margin_meta.get("margin_std", 13.8))
    total_std = float(total_meta.get("total_std", 10.5))
    margin_home_win_prob = float(norm.cdf(pred_margin / margin_std))

    pred_home_score = (pred_total + pred_margin) / 2.0
    pred_away_score = (pred_total - pred_margin) / 2.0

    home_scores, away_scores = simulate_scores(
        pred_margin,
        pred_total,
        margin_std,
        total_std,
        n=10000,
    )

    sim_home_win_prob = float(np.mean(home_scores > away_scores))
    sim_total_mean = float(np.mean(home_scores + away_scores))
    sim_margin_mean = float(np.mean(home_scores - away_scores))

    used_season = row["season"][0] if "season" in row.columns else None
    used_week = row["week"][0] if "week" in row.columns else None

    print("\nMode:", mode)
    print(f"{away_team} at {home_team}")
    print(f"Snapshot season/week used: {used_season}, {used_week}")

    print("\nPoint Estimates")
    print(f"Predicted margin (home - away): {pred_margin:.2f}")
    print(f"Predicted total: {pred_total:.2f}")
    print(f"Predicted home score: {pred_home_score:.2f}")
    print(f"Predicted away score: {pred_away_score:.2f}")

    print("\nWin Probabilities")
    print(f"Logistic home win prob: {log_home_win_prob:.3f}")
    print(f"Margin-derived home win prob: {margin_home_win_prob:.3f}")
    print(f"Simulation home win prob: {sim_home_win_prob:.3f}")

    print("\nSimulation Means")
    print(f"Sim mean margin: {sim_margin_mean:.2f}")
    print(f"Sim mean total: {sim_total_mean:.2f}")

    cover_prob = float(np.mean((home_scores - away_scores) > abs(args.spread_line)))
    over_prob = float(np.mean((home_scores + away_scores) > args.total_line))

    print("\nExample Market Lines")
    print(f"Home {args.spread_line:+.1f} cover prob: {cover_prob:.3f}")
    print(f"Over {args.total_line:.1f} prob: {over_prob:.3f}")


if __name__ == "__main__":
    main()