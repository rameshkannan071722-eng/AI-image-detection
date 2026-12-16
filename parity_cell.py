# ============================================================
# NEW NOTEBOOK CELL: parity reference (notebook side)
# Upload the SAME three images you will test in the app.
# ============================================================
from google.colab import files

def notebook_probs(path):
    feats = extract_features(path).reshape(1, -1)          # notebook's own function
    score = best_model.decision_function(feats).reshape(-1, 1)
    p_fake = calibrator.predict_proba(score)[0, 1]
    return 1 - p_fake, p_fake

up = files.upload()
for name in up:
    p_real, p_fake = notebook_probs(name)
    print(f"{name:30s} REAL={p_real:.4f}  FAKE={p_fake:.4f}")
