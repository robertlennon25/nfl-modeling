from pathlib import Path
import json
import joblib


def save_artifact_bundle(model, scaler, feature_names, out_dir, metadata: dict):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out_dir / "model.pkl")
    joblib.dump(scaler, out_dir / "scaler.pkl")

    payload = {
        "feature_names": list(feature_names),
        **metadata,
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )