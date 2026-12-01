from __future__ import annotations

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from waste_classifier import WasteClassifier, WasteImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
classifier = WasteClassifier()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", **classifier.status()})


@app.post("/api/predict")
def predict():
    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify({"error": "Choose an image before classifying."}), 400

    try:
        result = classifier.predict(image_file.read())
    except WasteImageError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Image classification failed")
        return jsonify({"error": "Classification failed. Check the server log and try again."}), 500

    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):
    return jsonify({"error": "Image is too large. The maximum upload size is 10 MB."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
