from pathlib import Path

import polars as pl
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


DATA_ROOT = Path("data/processed/matchup_dataset")


SEASONS_TRAIN = [2019,2020,2021,2022]
SEASONS_TEST = [2023,2024]


allowed_cols = [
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
]


def load_data(seasons):

    dfs = []

    for s in seasons:
        path = DATA_ROOT / f"matchup_dataset_{s}.parquet"
        if path.exists():
            dfs.append(pl.read_parquet(path))

    return pl.concat(dfs, how="diagonal_relaxed")


def build_matrix(df):

    feature_cols = [c for c in allowed_cols if c in df.columns]

    X = (
        df.select(feature_cols)
        .with_columns([
            pl.col(c).cast(pl.Float64, strict=False) for c in feature_cols
        ])
        .fill_null(0.0)
    )

    return X.to_numpy(), feature_cols


def train_model(X_train, y_train):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    return model, scaler


def evaluate(model, scaler, X_test, y_test):

    X_test_scaled = scaler.transform(X_test)

    preds = model.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, preds))

    return rmse, preds


def main():

    train_df = load_data(SEASONS_TRAIN)
    test_df = load_data(SEASONS_TEST)

    X_train, feature_names = build_matrix(train_df)
    X_test, _ = build_matrix(test_df)

    y_margin_train = train_df["target_margin"].to_numpy()
    y_margin_test = test_df["target_margin"].to_numpy()

    y_total_train = train_df["target_total"].to_numpy()
    y_total_test = test_df["target_total"].to_numpy()

    # ---- Margin model ----

    margin_model, margin_scaler = train_model(X_train, y_margin_train)

    margin_rmse, margin_preds = evaluate(
        margin_model,
        margin_scaler,
        X_test,
        y_margin_test
    )

    print("\nMargin Model")
    print("RMSE:", round(margin_rmse,3))

    # ---- Total model ----

    total_model, total_scaler = train_model(X_train, y_total_train)

    total_rmse, total_preds = evaluate(
        total_model,
        total_scaler,
        X_test,
        y_total_test
    )

    print("\nTotal Model")
    print("RMSE:", round(total_rmse,3))

    # Recover scores

    home_score_preds = (total_preds + margin_preds) / 2
    away_score_preds = (total_preds - margin_preds) / 2

    home_score_true = test_df["home_score"].to_numpy()
    away_score_true = test_df["away_score"].to_numpy()

    home_rmse = np.sqrt(mean_squared_error(home_score_true, home_score_preds))
    away_rmse = np.sqrt(mean_squared_error(away_score_true, away_score_preds))

    print("\nRecovered Scores")
    print("Home Score RMSE:", round(home_rmse,3))
    print("Away Score RMSE:", round(away_rmse,3))

    # Feature importance

    coef_df = pl.DataFrame({
        "feature": feature_names,
        "margin_coef": margin_model.coef_,
        "total_coef": total_model.coef_,
    })

    print("\nTop Margin Drivers")
    print(coef_df.sort("margin_coef", descending=True).head(10))

    print("\nTop Total Drivers")
    print(coef_df.sort("total_coef", descending=True).head(10))


if __name__ == "__main__":
    main()