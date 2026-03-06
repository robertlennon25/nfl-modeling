from pathlib import Path
import polars as pl
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_ROOT = Path("data/processed/matchup_dataset")


SEASONS = [2019,2020,2021,2022,2023,2024]


def load_data():
    dfs = []

    for s in SEASONS:
        path = DATA_ROOT / f"matchup_dataset_{s}.parquet"
        if path.exists():
            dfs.append(pl.read_parquet(path))

    if not dfs:
        raise FileNotFoundError("No matchup datasets found.")

    df = pl.concat(dfs, how="diagonal_relaxed")
    return df

def build_feature_matrix(df):
    allowed_cols = [
        # Home rolling team features
        "home_off_epa_lag1",
        "home_def_epa_lag1",
        "home_points_for_lag1",
        "home_points_against_lag1",
        "home_off_epa_last3",
        "home_off_epa_last5",
        "home_def_epa_last3",
        "home_def_epa_last5",
        "home_points_for_last3",
        "home_points_against_last3",
        "home_net_epa_last3",
        "home_net_epa_last5",

        # Away rolling team features
        "away_off_epa_lag1",
        "away_def_epa_lag1",
        "away_points_for_lag1",
        "away_points_against_lag1",
        "away_off_epa_last3",
        "away_off_epa_last5",
        "away_def_epa_last3",
        "away_def_epa_last5",
        "away_points_for_last3",
        "away_points_against_last3",
        "away_net_epa_last3",
        "away_net_epa_last5",

        # Home lineup features
        "home_num_returning_starters",
        "home_avg_starter_snap_pct",
        # "home_sum_starter_snap_pct",
        # "home_avg_starter_snaps",
        # "home_sum_starter_snaps",
        "home_dl_returning_count",
        "home_qb_returning_count",
        "home_rb_returning_count",
        "home_te_returning_count",
        "home_k_returning_count",
        "home_ol_returning_count",
        "home_p_returning_count",
        "home_wr_returning_count",
        "home_lb_returning_count",
        "home_db_returning_count",
        "home_ls_returning_count",
        # "home_dl_avg_snap_pct",
        # "home_qb_avg_snap_pct",
        # "home_rb_avg_snap_pct",
        # "home_te_avg_snap_pct",
        # "home_k_avg_snap_pct",
        # "home_ol_avg_snap_pct",
        # "home_p_avg_snap_pct",
        # "home_wr_avg_snap_pct",
        # "home_lb_avg_snap_pct",
        # "home_db_avg_snap_pct",
        # "home_ls_avg_snap_pct",
        # "home_dl_sum_snap_pct",
        # "home_qb_sum_snap_pct",
        # "home_rb_sum_snap_pct",
        # "home_te_sum_snap_pct",
        # "home_k_sum_snap_pct",
        # "home_ol_sum_snap_pct",
        # "home_p_sum_snap_pct",
        # "home_wr_sum_snap_pct",
        # "home_lb_sum_snap_pct",
        # "home_db_sum_snap_pct",
        # "home_ls_sum_snap_pct",

        # Away lineup features
        "away_num_returning_starters",
        "away_avg_starter_snap_pct",
        # "away_sum_starter_snap_pct",
        # "away_avg_starter_snaps",
        # "away_sum_starter_snaps",
        "away_dl_returning_count",
        "away_qb_returning_count",
        "away_rb_returning_count",
        "away_te_returning_count",
        "away_k_returning_count",
        "away_ol_returning_count",
        "away_p_returning_count",
        "away_wr_returning_count",
        "away_lb_returning_count",
        "away_db_returning_count",
        "away_ls_returning_count",
        # "away_dl_avg_snap_pct",
        # "away_qb_avg_snap_pct",
        # "away_rb_avg_snap_pct",
        # "away_te_avg_snap_pct",
        # "away_k_avg_snap_pct",
        # "away_ol_avg_snap_pct",
        # "away_p_avg_snap_pct",
        # "away_wr_avg_snap_pct",
        # "away_lb_avg_snap_pct",
        # "away_db_avg_snap_pct",
        # "away_ls_avg_snap_pct",
        # "away_dl_sum_snap_pct",
        # "away_qb_sum_snap_pct",
        # "away_rb_sum_snap_pct",
        # "away_te_sum_snap_pct",
        # "away_k_sum_snap_pct",
        # "away_ol_sum_snap_pct",
        # "away_p_sum_snap_pct",
        # "away_wr_sum_snap_pct",
        # "away_lb_sum_snap_pct",
        # "away_db_sum_snap_pct",
        # "away_ls_sum_snap_pct",

        # Safe diffs
        "diff_off_epa_last3",
        "diff_off_epa_last5",
        "diff_def_epa_last3",
        "diff_def_epa_last5",
        "diff_net_epa_last3",
        "diff_net_epa_last5",
        "diff_points_for_last3",
        "diff_points_against_last3",
        "diff_num_returning_starters",
        "diff_avg_starter_snap_pct",
        "diff_sum_starter_snap_pct",
    ]

    existing_allowed = [c for c in allowed_cols if c in df.columns]
    missing_allowed = [c for c in allowed_cols if c not in df.columns]

    print(f"Using {len(existing_allowed)} allowed features.")
    if missing_allowed:
        print(f"Missing {len(missing_allowed)} allowed features.")
        print("First few missing:", missing_allowed[:15])

    X = (
        df.select(existing_allowed)
        .with_columns([
            pl.col(c).cast(pl.Float64, strict=False) for c in existing_allowed
        ])
        .fill_null(0.0)
    )

    return X.to_numpy(), existing_allowed

def main():

    df = load_data()

    X, feature_names = build_feature_matrix(df)
    print(feature_names)

    y_home = df["home_score"].to_numpy()
    y_away = df["away_score"].to_numpy()

    X_train, X_test, y_home_train, y_home_test, y_away_train, y_away_test = train_test_split(
            X, y_home, y_away, test_size=0.2, random_state=42
        )

    # Home score model
    home_model = LinearRegression()
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    home_model.fit(X_train_scaled, y_home_train)
    home_preds = home_model.predict(X_test_scaled)
    home_rmse = np.sqrt(mean_squared_error(y_home_test, home_preds))

    print("\nHome Score Model")
    print("RMSE:", round(home_rmse,3))

    # Away score model
    away_model = LinearRegression()

    away_model.fit(X_train_scaled, y_away_train)
    away_preds = away_model.predict(X_test_scaled)
    away_rmse = np.sqrt(mean_squared_error(y_away_test, away_preds))

    print("\nAway Score Model")
    print("RMSE:", round(away_rmse,3))

    # Feature importance (linear coefficients)
    coef_df = pl.DataFrame({
        "feature": feature_names,
        "coef_home": home_model.coef_,
        "coef_away": away_model.coef_,
    })

    print("\nTop Home Score Drivers")
    print(
        coef_df.sort("coef_home", descending=True)
        .head(10)
    )

    print("\nTop Away Score Drivers")
    print(
        coef_df.sort("coef_away", descending=True)
        .head(10)
    )


if __name__ == "__main__":
    main()