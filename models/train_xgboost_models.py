from pathlib import Path

import numpy as np
import polars as pl
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score

from feature_config import (
    XGBOOST_WIN_FEATURES,
    XGBOOST_MARGIN_TOTAL_FEATURES,
    TRAIN_SEASONS,
    TEST_SEASONS,
)

DATA_ROOT = Path("data/processed/matchup_dataset")

import json
from pathlib import Path
import joblib
from helpers.save_artifacts import save_artifact_bundle



def load_data(seasons: list[int]) -> pl.DataFrame:
    dfs = []
    for season in seasons:
        path = DATA_ROOT / f"matchup_dataset_{season}.parquet"
        if path.exists():
            dfs.append(pl.read_parquet(path))
    if not dfs:
        raise FileNotFoundError("No matchup datasets found.")
    return pl.concat(dfs, how="diagonal_relaxed")


def build_matrix(df: pl.DataFrame, allowed_cols: list[str]):
    feature_cols = [c for c in allowed_cols if c in df.columns]
    X = (
        df.select(feature_cols)
        .with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in feature_cols])
        .fill_null(0.0)
    )
    return X.to_numpy(), feature_cols


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    train_df = load_data(TRAIN_SEASONS)
    test_df = load_data(TEST_SEASONS)

    # Win model
    X_train_win, win_features = build_matrix(train_df, XGBOOST_WIN_FEATURES)
    X_test_win, _ = build_matrix(test_df, XGBOOST_WIN_FEATURES)

    y_train_win = train_df["home_win"].cast(pl.Int64).to_numpy()
    y_test_win = test_df["home_win"].cast(pl.Int64).to_numpy()

    win_model = XGBClassifier(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss",
    )
    win_model.fit(X_train_win, y_train_win)

    win_probs = win_model.predict_proba(X_test_win)[:, 1]
    win_preds = (win_probs >= 0.5).astype(int)

    print("\nXGBoost Win Model")
    print("Accuracy:", round(accuracy_score(y_test_win, win_preds), 4))
    print("Log Loss:", round(log_loss(y_test_win, win_probs), 4))
    print("ROC AUC:", round(roc_auc_score(y_test_win, win_probs), 4))

    # Margin model
    X_train_reg, reg_features = build_matrix(train_df, XGBOOST_MARGIN_TOTAL_FEATURES)
    X_test_reg, _ = build_matrix(test_df, XGBOOST_MARGIN_TOTAL_FEATURES)

    y_train_margin = train_df["target_margin"].to_numpy()
    y_test_margin = test_df["target_margin"].to_numpy()
    y_train_total = train_df["target_total"].to_numpy()
    y_test_total = test_df["target_total"].to_numpy()

    margin_model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=42,
    )
    margin_model.fit(X_train_reg, y_train_margin)
    margin_preds = margin_model.predict(X_test_reg)

    total_model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=42,
    )
    total_model.fit(X_train_reg, y_train_total)
    total_preds = total_model.predict(X_test_reg)

    print("\nXGBoost Margin Model")
    print("RMSE:", round(rmse(y_test_margin, margin_preds), 3))

    print("\nXGBoost Total Model")
    print("RMSE:", round(rmse(y_test_total, total_preds), 3))

    home_score_preds = (total_preds + margin_preds) / 2.0
    away_score_preds = (total_preds - margin_preds) / 2.0

    home_score_true = test_df["home_score"].to_numpy()
    away_score_true = test_df["away_score"].to_numpy()

    print("\nRecovered Scores")
    print("Home Score RMSE:", round(rmse(home_score_true, home_score_preds), 3))
    print("Away Score RMSE:", round(rmse(away_score_true, away_score_preds), 3))

    importances = pl.DataFrame({
        "feature": reg_features,
        "margin_importance": margin_model.feature_importances_,
        "total_importance": total_model.feature_importances_,
    })

    print("\nTop Margin Feature Importances")
    print(importances.sort("margin_importance", descending=True).head(20))

    print("\nTop Total Feature Importances")
    print(importances.sort("total_importance", descending=True).head(20))


if __name__ == "__main__":
    main()