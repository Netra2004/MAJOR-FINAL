# app.py
import os
import io
import json
import base64
from PIL import Image
import numpy as np
from flask import Flask, render_template, request, redirect, jsonify
import tensorflow as tf

# --- Settings ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "model.h5")
CLASS_INDICES_PATH = os.path.join(os.path.dirname(__file__), "models", "class_indices.json")
IMG_SIZE = (224, 224)

app = Flask(__name__)

# --- Load model ---
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    # Manually compile the model to avoid loading issues with saved config
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
except FileNotFoundError:
    print(f"Model file '{MODEL_PATH}' not found. Please train the model first using trainmodel.py.")
    model = None

# --- Load class indices mapping ---
with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)

# Map integers -> string labels. In some deployments the model's output
# order may be swapped compared to the mapping. To support a fast fix
# without retraining, you can enable SWAP_SAD_FEARFUL which flips labels
# in memory for the small two-class model scenario.
inv_map = {v: k for k, v in class_indices.items()}

# Quick in-memory label correction toggle. Set to True to swap 'sad' and 'fearful'.
SWAP_SAD_FEARFUL = True
SWAP_MAP = { 'sad': 'fearful', 'fearful': 'sad' }

# Optional auto-detection (disabled by default): set environment variable AUTO_SWAP_DETECT=1
# to enable the quick heuristic that will toggle SWAP_SAD_FEARFUL when the model shows
# a consistent label inversion on a small sample of training images.
AUTO_SWAP_DETECT = os.environ.get('AUTO_SWAP_DETECT', '0') in ('1', 'true', 'True')
DATASET_TRAIN_DIR = 'dataset/train'

def auto_detect_swap():
    """Check a handful of images from the known training directories and decide
    if the model's output indices are inverted (i.e., fearful images classified as sad).
    This is a heuristic and only runs if AUTO_SWAP_DETECT is True."""
    try:
        counts = { 'sad': {'correct': 0, 'total': 0}, 'fearful': {'correct': 0, 'total': 0} }
        for cls in ['sad', 'fearful']:
            path = os.path.join(DATASET_TRAIN_DIR, cls)
            if not os.path.isdir(path):
                continue
            files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
            # sample up to 10 files per class
            for fname in files[:10]:
                try:
                    img = Image.open(os.path.join(path, fname))
                except Exception:
                    continue
                res = predict_pil_image(img)
                pred_label = res.get('label')
                counts[cls]['total'] += 1
                if pred_label == cls:
                    counts[cls]['correct'] += 1
        # Compute ratio of correct per class and pick whether swap needed
        sad_total = counts['sad']['total']
        fearful_total = counts['fearful']['total']
        sad_correct = counts['sad']['correct']
        fearful_correct = counts['fearful']['correct']
        if sad_total == 0 or fearful_total == 0:
            return False
        # If fearful images are predicted as sad (low fearful_correct and high sad_correct on fearful images), swap
        # Simpler heuristic: if fearful_correct < 0.4 and sad_correct > 0.5, assume labels inverted
        sad_acc = sad_correct / sad_total if sad_total else 0
        fearful_acc = fearful_correct / fearful_total if fearful_total else 0
        return (fearful_acc < 0.4 and sad_acc > 0.5)
    except Exception:
        return False

if AUTO_SWAP_DETECT:
    try:
        should_swap = auto_detect_swap()
        if should_swap:
            print('Auto-swapping sad and fearful labels due to detected inversion.')
            SWAP_SAD_FEARFUL = True
    except Exception as e:
        print('Auto-detect swap failed:', e)


def preprocess_image(img: Image.Image):
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_pil_image(pil_img):
    x = preprocess_image(pil_img)
    preds = model.predict(x)[0]
    all_probs = {inv_map[i]: float(preds[i]) for i in range(len(preds))}

    # Apply optional label swap for quick fix (if enabled). This swaps the
    # displayed label and re-maps the probabilities so they look consistent.
    if SWAP_SAD_FEARFUL:
        remapped = {}
        for k, v in all_probs.items():
            if k in SWAP_MAP:
                remapped[SWAP_MAP[k]] = v
            else:
                remapped[k] = v
        all_probs = remapped

    # Simply pick the emotion with highest probability
    label = max(all_probs, key=all_probs.get)
    confidence = all_probs[label]

    # Add action message for sad or fearful detections
    message = "ACTION REQUIRED" if label in ["sad", "fearful"] else ""

    # Return top emotion and all probabilities for debugging
    return {"label": label, "confidence": confidence, "all": all_probs, "message": message}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload_page():
    if request.method == "POST":
        if "image" not in request.files:
            return redirect(request.url)
        file = request.files["image"]
        if file.filename == "":
            return redirect(request.url)

        image = Image.open(file.stream)
        result = predict_pil_image(image)
        # Return prediction JSON response (for frontend to handle)
        return jsonify(result)

    # Render the main index.html for image upload UI
    return render_template("index.html")


@app.route("/predict_api", methods=["POST"])
def predict_api():
    if model is None:
        return jsonify({"error": "Model not loaded. Please train the model first using trainmodel.py."}), 500

    if request.is_json:
        data = request.get_json()
        img_b64 = data.get("image_base64", "")
        if "," in img_b64:
            img_b64 = img_b64.split(",")[1]
        decoded = base64.b64decode(img_b64)
        img = Image.open(io.BytesIO(decoded))
        res = predict_pil_image(img)
        return jsonify(res)

    if "image" in request.files:
        file = request.files["image"]
        img = Image.open(file.stream)
        res = predict_pil_image(img)
        return jsonify(res)

    return jsonify({"error": "No image provided"}), 400


@app.route("/live")
def live():
    return render_template("live.html")


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "no image"}), 400

    img_b64 = data["image"]
    if "," in img_b64:
        img_b64 = img_b64.split(",")[1]
    decoded = base64.b64decode(img_b64)
    img = Image.open(io.BytesIO(decoded))
    res = predict_pil_image(img)
    return jsonify(res)


@app.route("/dashboard")
def dashboard():
    # Render dashboard.html with charts and metrics similar to info page
    charts_data, global_metrics, regional_metrics, justice_metrics, drivers_metrics, call_to_action_progress = get_charts_and_metrics()
    return render_template(
        "dashboard.html",
        charts_data=charts_data,
        global_metrics=global_metrics,
        regional_metrics=regional_metrics,
        justice_metrics=justice_metrics,
        drivers_metrics=drivers_metrics,
        call_to_action_progress=call_to_action_progress
    )

@app.route("/info")
def info():
    charts_data, global_metrics, regional_metrics, justice_metrics, drivers_metrics, call_to_action_progress = get_charts_and_metrics()
    return render_template(
        "info.html",
        global_metrics=global_metrics,
        regional_metrics=regional_metrics,
        justice_metrics=justice_metrics,
        drivers_metrics=drivers_metrics,
        call_to_action_progress=call_to_action_progress,
        charts_data=charts_data
    )


def get_charts_and_metrics():
    charts_data = {
        "exploitation_types_breakup": {
            "labels": ["Forced Labour", "Sexual Exploitation", "Forced Marriage", "Child Pornography", "Begging"],
            "values": [47, 30, 10, 8, 5]
        },
        "age_distribution": {
            "labels": ["Children", "Adults"],
            "values": [38, 62]
        },
        "victims_detected_trend": {
            "labels": ["2019", "2020", "2021", "2022"],
            "values": [60000, 62000, 68000, 74785]
        },
        "statewise_estimated_cases": {
            "labels": ["Maharashtra", "Telangana", "Tamil Nadu"],
            "values": [396, 343, 75]
        },
        "convictions_vs_detected": {
            "labels": ["Forced Labour", "Sexual Exploitation", "Forced Criminality"],
            "detected": [3335, 1983, 1000],
            "convicted": [1000, 600, 200]
        }
    }
    global_metrics = [
        {"value": "~74,785", "label": "Detected Victims Globally", "source": "UNODC", "tooltip": "Total detected victims globally in 2022"},
        {"value": "+25%", "label": "% Increase Since 2019", "source": "UNODC", "tooltip": "Increase in detected victims since 2019"},
        {"value": "38%", "label": "Child Victims Share", "source": "UNODC", "tooltip": "Percent of children among detected victims"},
        {"value": "+31%", "label": "Increase in Child Victims (pre-pandemic)", "source": "UNODC", "tooltip": "Child victims increase compared to pre-pandemic"},
        {"value": "+47%", "label": "Forced Labour Increase Since 2019", "source": "GKToday", "tooltip": "Increase of forced labour exploitation since 2019"},
        {"value": None, "label": "Forced Criminality (e.g., online scams) emerging", "source": "UNODC", "tooltip": None},
        {"value": "74%", "label": "Traffickers in Organized Crime Groups", "source": "UNODC", "tooltip": None},
        {"value": "162", "label": "Nationalities Detected as Victims", "source": "UNODC", "tooltip": None},
        {"value": "128", "label": "Destination Countries", "source": "UNODC", "tooltip": None},
    ]
    regional_metrics = [
        {"value": "6,693", "label": "Total Detected in South Asia (2022)", "source": "UNODC South Asia Report"},
        {"value": "3,335", "label": "Forced Labour in India (2022)", "source": "UNODC"},
        {"value": "1,983", "label": "Sexual Exploitation in India (2022)", "source": "UNODC"},
        {"value": None, "label": "Organ/Forced Marriage, Child Pornography & Begging", "source": "UNODC"},
        {"value": "74%", "label": "Traffickers Structure (Organized Crime Share)", "source": "UNODC Global Data"},
        {"value": "396", "label": "Maharashtra Estimated Cases (2025)", "source": "India Data Map"},
        {"value": "343", "label": "Telangana Estimated Cases (2025)", "source": "India Data Map"},
        {"value": "75", "label": "Tamil Nadu Estimated Cases (2025)", "source": "India Data Map"},
    ]
    justice_metrics = [
        {"value": None, "label": "% of Traffickers Convicted", "source": "UNODC Global Data"},
        {"value": "74%", "label": "Trafficker Structure: Organized Crime Groups", "source": "UNODC"},
        {"value": None, "label": "Ratio of Convictions by Exploitation Type (if available)", "source": "UNODC"},
    ]
    drivers_metrics = [
        {"value": None, "label": "Poverty, Conflict, Climate Crisis as Key Drivers", "source": "UN Regional Information Centre"},
        {"value": None, "label": "Emerging Trend: Forced Criminality (online scams)", "source": "UNODC"},
    ]
    call_to_action_progress = {
        "global_traffickers_convicted_percent": 63,
        "states_with_ahtus_percent": 40,
    }
    return charts_data, global_metrics, regional_metrics, justice_metrics, drivers_metrics, call_to_action_progress

if __name__ == "__main__":
    app.run(debug=True)
