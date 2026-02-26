"""
Smart Sorting: Transfer Learning for Identifying Rotten Fruits and Vegetables
Flask Web Application

Loads the trained VGG16 model and serves a web interface for users
to upload fruit/vegetable images and receive classification predictions.
"""

import os
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
import tensorflow as tf

# ─────────────────────────────────────────────
# App Configuration
# ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "smart-sorting-secret-key-2024"

UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

# Ensure the upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─────────────────────────────────────────────
# Class Label Mapping (28 classes)
# ─────────────────────────────────────────────
CLASS_LABELS = [
    "Apple__Healthy", "Apple__Rotten",
    "Banana__Healthy", "Banana__Rotten",
    "Bellpepper__Healthy", "Bellpepper__Rotten",
    "Carrot__Healthy", "Carrot__Rotten",
    "Cucumber__Healthy", "Cucumber__Rotten",
    "Grape__Healthy", "Grape__Rotten",
    "Guava__Healthy", "Guava__Rotten",
    "Jujube__Healthy", "Jujube__Rotten",
    "Mango__Healthy", "Mango__Rotten",
    "Orange__Healthy", "Orange__Rotten",
    "Pomegranate__Healthy", "Pomegranate__Rotten",
    "Potato__Healthy", "Potato__Rotten",
    "Strawberry__Healthy", "Strawberry__Rotten",
    "Tomato__Healthy", "Tomato__Rotten",
]

# ─────────────────────────────────────────────
# Load Trained Model (once at startup)
# ─────────────────────────────────────────────
MODEL_PATH = "healthy_vs_rotten.h5"

if os.path.exists(MODEL_PATH):
    print(f"[INFO] Loading model from '{MODEL_PATH}' ...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[INFO] Model loaded successfully.")
else:
    print(f"[WARNING] Model file '{MODEL_PATH}' not found.")
    print("[WARNING] Please train the model first using model_training.py")
    model = None


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────
def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def format_class_name(raw_label):
    """
    Convert a raw class label to a readable format.
    e.g. 'Tomato_rotten' → 'Tomato Rotten'
    """
    return raw_label.replace("__", " ").replace("_", " ").title()


def preprocess_image(image_path):
    """
    Load and preprocess an image for model prediction.
    - Resize to 224×224
    - Convert to RGB array
    - Expand dimensions (batch axis)
    - Normalize pixel values to [0, 1]
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    """Render the homepage."""
    return render_template("index.html")


@app.route("/inspect")
def inspect():
    """Render the image upload / inspection page."""
    return render_template("inspect.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Receive an uploaded image, preprocess it, run prediction,
    and render the result page.
    """
    # Check if model is loaded
    if model is None:
        flash("Model not loaded. Please train the model first.", "error")
        return redirect(url_for("inspect"))

    # Check if file was included in the request
    if "file" not in request.files:
        flash("No file part in the request.", "error")
        return redirect(url_for("inspect"))

    file = request.files["file"]

    # Check if user actually selected a file
    if file.filename == "":
        flash("No image selected. Please choose an image to upload.", "error")
        return redirect(url_for("inspect"))

    # Validate file type
    if not allowed_file(file.filename):
        flash("Invalid file type. Please upload a JPG, PNG, BMP, or WEBP image.", "error")
        return redirect(url_for("inspect"))

    # Save the uploaded file securely
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Preprocess and predict
    try:
        img_array = preprocess_image(filepath)
        predictions = model.predict(img_array)
        class_index = np.argmax(predictions[0])
        confidence = float(predictions[0][class_index]) * 100
        raw_label = CLASS_LABELS[class_index]
        readable_label = format_class_name(raw_label)
    except Exception as e:
        flash(f"Prediction failed: {str(e)}", "error")
        return redirect(url_for("inspect"))

    # Build the image URL for display
    image_url = url_for("static", filename=f"uploads/{filename}")

    return render_template(
        "output.html",
        image_url=image_url,
        prediction=readable_label,
        confidence=f"{confidence:.2f}",
    )


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
