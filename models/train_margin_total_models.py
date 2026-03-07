from pathlib import Path

import numpy as np
import polars as pl

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
from sklearn.metrics import accuracy_score, roc_auc_score

from feature_config import LINEAR_MARGIN_TOTAL_FEATURES, TRAIN_SEASONS, TEST_SEASONS

import json
from pathlib import Path
import joblib
from helpers.save_artifacts import save_artifact_bundle
import sys


DATA_ROOT = Path("data/processed/matchup_dataset")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"


def load_data(seasons: list[int]) -> pl.DataFrame:
    dfs = []

    for season in seasons:
        path = DATA_ROOT / f"matchup_dataset_{season}.parquet"
        if path.exists():
            dfs.append(pl.read_parquet(path))

    if not dfs:
        raise FileNotFoundError("No matchup datasets found.")

    return pl.concat(dfs, how="diagonal_relaxed")


def build_matrix(df: pl.DataFrame, allowed_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    feature_cols = [c for c in allowed_cols if c in df.columns]
    missing_cols = [c for c in allowed_cols if c not in df.columns]

    print(f"Using {len(feature_cols)} features.")
    if missing_cols:
        print(f"Missing {len(missing_cols)} configured features.")
        print("First few missing:", missing_cols[:15])

    X = (
        df.select(feature_cols)
        .with_columns([
            pl.col(c).cast(pl.Float64, strict=False) for c in feature_cols
        ])
        .fill_null(0.0)
    )

    return X.to_numpy(), feature_cols


def train_model(X_train: np.ndarray, y_train: np.ndarray) -> tuple[LinearRegression, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    return model, scaler


def evaluate(model: LinearRegression, scaler: StandardScaler, X_test: np.ndarray, y_test: np.ndarray) -> tuple[float, np.ndarray]:
    X_test_scaled = scaler.transform(X_test)
    preds = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse, preds


def main() -> None:
    train_df = load_data(TRAIN_SEASONS)
    test_df = load_data(TEST_SEASONS)

    X_train, feature_names = build_matrix(train_df, LINEAR_MARGIN_TOTAL_FEATURES)
    X_test, _ = build_matrix(test_df, LINEAR_MARGIN_TOTAL_FEATURES)

    y_margin_train = train_df["target_margin"].to_numpy()
    y_margin_test = test_df["target_margin"].to_numpy()

    y_total_train = train_df["target_total"].to_numpy()
    y_total_test = test_df["target_total"].to_numpy()

    margin_model, margin_scaler = train_model(X_train, y_margin_train)
    margin_rmse, margin_preds = evaluate(
        margin_model,
        margin_scaler,
        X_test,
        y_margin_test,
    )
    # Estimate margin variance from training data
    margin_std = np.std(train_df["target_margin"].to_numpy())
    print("Estimated margin std:", round(margin_std,3))

    # Convert predicted margin to win probability
    margin_win_probs = norm.cdf(margin_preds / margin_std)

    # Quick evaluation
    margin_win_preds = (margin_win_probs >= 0.5).astype(int)

    ## save for sim later
    save_artifact_bundle(
        margin_model,
        margin_scaler,
        feature_names,
        Path(ARTIFACT_ROOT / "margin"),
        {
            "train_seasons": TRAIN_SEASONS,
            "test_seasons": TEST_SEASONS,
            "target": "target_margin",
            "model_type": "linear_regression",
            "margin_std": float(margin_std),
        },
    )
    # end save

    

    margin_acc = accuracy_score(test_df["home_win"].to_numpy(), margin_win_preds)
    margin_auc = roc_auc_score(test_df["home_win"].to_numpy(), margin_win_probs)

    print("\nMargin→Win Probability Conversion")
    print("Accuracy:", round(margin_acc,4))
    print("ROC AUC:", round(margin_auc,4))

    print("\nMargin Model")
    print("Train seasons:", TRAIN_SEASONS)
    print("Test seasons:", TEST_SEASONS)
    print("RMSE:", round(margin_rmse, 3))

    total_model, total_scaler = train_model(X_train, y_total_train)
    total_rmse, total_preds = evaluate(
        total_model,
        total_scaler,
        X_test,
        y_total_test,
    )
    total_std = float(np.std(train_df["target_total"].to_numpy()))

    save_artifact_bundle(
        total_model,
        total_scaler,
        feature_names,
        Path("artifacts/total"),
        {
            "train_seasons": TRAIN_SEASONS,
            "test_seasons": TEST_SEASONS,
            "target": "target_total",
            "model_type": "linear_regression",
            "total_std": total_std,
        },
    )

    print("\nTotal Model")
    print("Train seasons:", TRAIN_SEASONS)
    print("Test seasons:", TEST_SEASONS)
    print("RMSE:", round(total_rmse, 3))

    home_score_preds = (total_preds + margin_preds) / 2.0
    away_score_preds = (total_preds - margin_preds) / 2.0

    home_score_true = test_df["home_score"].to_numpy()
    away_score_true = test_df["away_score"].to_numpy()

    home_rmse = np.sqrt(mean_squared_error(home_score_true, home_score_preds))
    away_rmse = np.sqrt(mean_squared_error(away_score_true, away_score_preds))

    print("\nRecovered Scores")
    print("Home Score RMSE:", round(home_rmse, 3))
    print("Away Score RMSE:", round(away_rmse, 3))

    coef_df = pl.DataFrame({
        "feature": feature_names,
        "margin_coef": margin_model.coef_,
        "total_coef": total_model.coef_,
        "margin_abs": np.abs(margin_model.coef_),
        "total_abs": np.abs(total_model.coef_),
    })

    print("\nTop Margin Drivers")
    print(
        coef_df.sort("margin_abs", descending=True)
        .select(["feature", "margin_coef"])
        .head(100)
    )

    print("\nTop Total Drivers")
    print(
        coef_df.sort("total_abs", descending=True)
        .select(["feature", "total_coef"])
        .head(100)
    )
    


if __name__ == "__main__":
    main()