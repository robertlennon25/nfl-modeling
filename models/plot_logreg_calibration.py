from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss

from feature_config import LOGISTIC_WIN_FEATURES, TRAIN_SEASONS, TEST_SEASONS

DATA_ROOT = Path("data/processed/matchup_dataset")


def load_data(seasons: list[int]) -> pl.DataFrame:
    dfs = []
    for season in seasons:
        path = DATA_ROOT / f"matchup_dataset_{season}.parquet"
        if path.exists():
            dfs.append(pl.read_parquet(path))
    if not dfs:
        raise FileNotFoundError("No matchup dataset files found.")
    return pl.concat(dfs, how="diagonal_relaxed")


def build_matrix(df: pl.DataFrame, allowed_cols: list[str]):
    feature_cols = [c for c in allowed_cols if c in df.columns]
    X = (
        df.select(feature_cols)
        .with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in feature_cols])
        .fill_null(0.0)
    )
    return X.to_numpy(), feature_cols


def main():
    train_df = load_data(TRAIN_SEASONS)
    test_df = load_data(TEST_SEASONS)

    X_train, _ = build_matrix(train_df, LOGISTIC_WIN_FEATURES)
    X_test, _ = build_matrix(test_df, LOGISTIC_WIN_FEATURES)

    y_train = train_df["home_win"].cast(pl.Int64).to_numpy()
    y_test = test_df["home_win"].cast(pl.Int64).to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=5000, random_state=42)
    model.fit(X_train_scaled, y_train)

    probs = model.predict_proba(X_test_scaled)[:, 1]

    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_test, probs)

    plt.figure(figsize=(7, 7))
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.plot(mean_pred, frac_pos, marker="o")
    plt.xlabel("Predicted home win probability")
    plt.ylabel("Observed home win rate")
    plt.title(f"Logistic Regression Calibration Curve\nBrier Score = {brier:.4f}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()