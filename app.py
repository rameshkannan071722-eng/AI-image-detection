"""Flask route layer: receives the upload, calls the inference module, returns JSON."""
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from inference import Detector, InvalidInputError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_MB = 5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Loaded once at start-up, not on every request.
detector = Detector(Path(__file__).parent / "artefacts")


@app.get("/")
def index():
    return render_template("index.html", test_accuracy=detector.config.get("test_accuracy"))


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No file was uploaded. Choose an image first."), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify(
            error=f"'{ext or 'this file type'}' is not supported. Upload a JPG, PNG, BMP or WebP image."
        ), 400

    try:
        return jsonify(detector.predict_bytes(file.read()))
    except InvalidInputError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        app.logger.exception("Unexpected prediction error")
        return jsonify(error="Something went wrong while analysing the image. Try a different file."), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"The file is larger than {MAX_UPLOAD_MB} MB. Choose a smaller image."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
