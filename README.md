# CIFAKE image detector (HOG + colour histogram + SVM)

Flask app that serves the model trained in the Colab notebook.

## Structure
    app.py              Flask routes (/ and /predict), input validation
    inference.py        loads artefacts, extracts features, returns probabilities
    templates/index.html  upload page and result view
    artefacts/          svm_pipeline.joblib, calibrator.joblib, config.json (from Colab)
    evidence.py         parity / unseen / invalid-input / timing checks

## Run it
    git clone <your-repo-url>
    cd <repo-folder>
    python -m venv .venv
    .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    # unzip artefacts.zip from Colab into ./artefacts
    python app.py
    # open http://127.0.0.1:5000

## Checks
    python evidence.py parity img1.jpg img2.jpg img3.jpg
    python evidence.py invalid
    python evidence.py timing img1.jpg
