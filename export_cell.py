# ============================================================
# NEW NOTEBOOK CELL: export artefacts for the Flask app
# Run AFTER section 21 (best_model, X_val, y_val, X_test, y_test exist)
# ============================================================
import json, zipfile, sklearn, skimage
from pathlib import Path
from sklearn.linear_model import LogisticRegression

ART_DIR = Path("/content/artefacts")
ART_DIR.mkdir(exist_ok=True)

# 1. LinearSVC has no predict_proba, so fit a small Platt-scaling layer
#    (logistic regression on the SVM decision score) using the validation split.
val_scores = best_model.decision_function(X_val).reshape(-1, 1)
calibrator = LogisticRegression().fit(val_scores, y_val)

# 2. Weights: the scaler + LinearSVC pipeline and the calibrator
joblib.dump(best_model, ART_DIR / "svm_pipeline.joblib")
joblib.dump(calibrator, ART_DIR / "calibrator.joblib")

# 3. Configuration + labels: everything the app needs to rebuild the same features
config = {
    "labels": {"0": "REAL", "1": "FAKE"},
    "image_size": [32, 32],
    "hog": {"orientations": 9, "pixels_per_cell": [4, 4], "cells_per_block": [2, 2],
            "block_norm": "L2-Hys", "transform_sqrt": True},
    "colour_hist_bins": 16,
    "feature_length": int(X_train.shape[1]),
    "best_C": best_C,
    "test_accuracy": round(float(test_accuracy), 4),
    "test_f1": round(float(test_f1), 4),
    "versions": {"scikit-learn": sklearn.__version__, "scikit-image": skimage.__version__},
}
(ART_DIR / "config.json").write_text(json.dumps(config, indent=2))

# 4. Zip and download
with zipfile.ZipFile("/content/artefacts.zip", "w") as z:
    for f in ART_DIR.iterdir():
        z.write(f, f.name)

from google.colab import files
files.download("/content/artefacts.zip")
print(json.dumps(config, indent=2))
