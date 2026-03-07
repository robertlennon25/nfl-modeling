from pathlib import Path

import numpy as np
import polars as pl

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

import json
from pathlib import Path
import joblib
import sys
from helpers.save_artifacts import save_artifact_bundle

from feature_config import LOGISTIC_WIN_FEATURES, TRAIN_SEASONS, TEST_SEASONS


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
        raise FileNotFoundError("No matchup dataset files found.")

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


def main() -> None:
    train_df = load_data(TRAIN_SEASONS)

    # print([c for c in train_df.columns if "sack" in c])
    print([c for c in train_df.columns if "epa" in c])
    test_df = load_data(TEST_SEASONS)

    if "home_win" not in train_df.columns or "home_win" not in test_df.columns:
        raise ValueError("matchup dataset must contain 'home_win' target column.")

    X_train, feature_names = build_matrix(train_df, LOGISTIC_WIN_FEATURES)
    X_test, _ = build_matrix(test_df, LOGISTIC_WIN_FEATURES)

    y_train = train_df["home_win"].cast(pl.Int64).to_numpy()
    y_test = test_df["home_win"].cast(pl.Int64).to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    base_model = LogisticRegression(max_iter=5000, random_state=42)

    calibrated_model = CalibratedClassifierCV(
        base_model,
        method="sigmoid",
        cv=5
    )

    calibrated_model.fit(X_train_scaled, y_train)
    #save for matchup sim later
    save_artifact_bundle(
        calibrated_model,
        scaler,
        feature_names,
        Path(ARTIFACT_ROOT / "logistic_win"),
        {
            "train_seasons": TRAIN_SEASONS,
            "test_seasons": TEST_SEASONS,
            "target": "home_win",
            "model_type": "calibrated_logistic_regression",
        },
    )
    ## end save

    pred_probs = calibrated_model.predict_proba(X_test_scaled)[:,1]
    pred_labels = (pred_probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, pred_labels)
    ll = log_loss(y_test, pred_probs)
    auc = roc_auc_score(y_test, pred_probs)

    print("\nLogistic Regression Home Win Model")
    print("Train seasons:", TRAIN_SEASONS)
    print("Test seasons:", TEST_SEASONS)
    print("Accuracy:", round(acc, 4))
    print("Log Loss:", round(ll, 4))
    print("ROC AUC:", round(auc, 4))

    # coef_df = pl.DataFrame({
    #     "feature": feature_names,
    #     "coefficient": base_model.coef_[0],
    #     "abs_coefficient": np.abs(base_model.coef_[0]),
    # }).sort("abs_coefficient", descending=True)

    # print("\nTop Feature Drivers")
    # print(coef_df.select(["feature", "coefficient"]).head(100))

    preview_cols = []
    for c in ["season", "week", "home_team", "away_team", "home_score", "away_score"]:
        if c in test_df.columns:
            preview_cols.append(c)

    preview = test_df.select(preview_cols).with_columns([
        pl.Series("home_win_prob", pred_probs),
        pl.Series("pred_home_win", pred_labels),
        pl.Series("actual_home_win", y_test),
    ])

    print("\nPrediction Preview")
    print(preview.head(15))


if __name__ == "__main__":
    main()