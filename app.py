import math
import os
import pickle
from pathlib import Path

import numpy as np
from flask import Flask, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent


def _load_artifacts():
    with (BASE_DIR / "model11.pkl").open("rb") as model_file:
        loaded_model = pickle.load(model_file)
    with (BASE_DIR / "standscaler1.pkl").open("rb") as scaler_file:
        loaded_sc = pickle.load(scaler_file)
    with (BASE_DIR / "minmaxscaler1.pkl").open("rb") as minmax_file:
        loaded_mx = pickle.load(minmax_file)
    return loaded_model, loaded_sc, loaded_mx


try:
    model, sc, mx = _load_artifacts()
except Exception:
    from train_model import train_and_save

    train_and_save()
    model, sc, mx = _load_artifacts()

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

CROP_DICT = {
    1: "Rice",
    2: "Maize",
    3: "Jute",
    4: "Cotton",
    5: "Coconut",
    6: "Papaya",
    7: "Orange",
    8: "Apple",
    9: "Muskmelon",
    10: "Watermelon",
    11: "Grapes",
    12: "Mango",
    13: "Banana",
    14: "Pomegranate",
    15: "Lentil",
    16: "Blackgram",
    17: "Mungbean",
    18: "Mothbeans",
    19: "Pigeonpeas",
    20: "Kidneybeans",
    21: "Chickpea",
    22: "Coffee",
}

FIELD_SPECS = [
    ("Nitrogen", ("Nitrogen", "N"), "Nitrogen", 0.0, 500.0),
    ("Phosporus", ("Phosporus", "Phosphorus", "P"), "Phosphorus", 0.0, 500.0),
    ("Potassium", ("Potassium", "K"), "Potassium", 0.0, 500.0),
    ("Temperature", ("Temperature", "temperature"), "Temperature (°C)", -20.0, 60.0),
    ("Humidity", ("Humidity", "humidity"), "Humidity (%)", 0.0, 100.0),
    ("pH", ("pH", "ph"), "pH", 0.0, 14.0),
    ("Rainfall", ("Rainfall", "rainfall"), "Rainfall (mm)", 0.0, 5000.0),
]


def _get_crop_image_path(crop_name: str) -> str:
    slug = crop_name.lower()
    for ext in ("jpg", "jpeg", "png", "webp"):
        candidate = f"images/{slug}.{ext}"
        if (BASE_DIR / "static" / candidate).is_file():
            return candidate
    if (BASE_DIR / "static" / "crop.png").is_file():
        return "crop.png"
    return f"images/{slug}.jpg"


def _parse_features(form):
    form_data = {}
    features = []

    for canonical_key, aliases, label, min_val, max_val in FIELD_SPECS:
        raw_val = None
        for alias in aliases:
            if alias in form and form[alias].strip() != "":
                raw_val = form[alias].strip()
                break

        if raw_val is None:
            return None, form_data, f"Please enter a value for {label}."

        form_data[canonical_key] = raw_val
        try:
            num_val = float(raw_val)
        except ValueError:
            return None, form_data, f"{label} must be a valid number."

        if not math.isfinite(num_val):
            return None, form_data, f"{label} must be a finite number."

        if num_val < min_val or num_val > max_val:
            return (
                None,
                form_data,
                f"{label} must be between {min_val:g} and {max_val:g}.",
            )

        features.append(num_val)

    return features, form_data, None


@app.route("/")
def index():
    return render_template("mm.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("index"))

    feature_list, form_data, error = _parse_features(request.form)
    if error:
        return render_template("mm.html", error=error, form_data=form_data), 400

    single_pred = np.array(feature_list, dtype=float).reshape(1, -1)
    mx_features = mx.transform(single_pred)
    sc_mx_features = sc.transform(mx_features)
    prediction = model.predict(sc_mx_features)

    pred_id = int(prediction[0])
    if pred_id in CROP_DICT:
        crop = CROP_DICT[pred_id]
        result = f"{crop} is the best crop to be cultivated right there."
        crop_image = _get_crop_image_path(crop)
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(sc_mx_features)[0]
            class_idx = list(model.classes_).index(pred_id)
            confidence = round(float(probs[class_idx]) * 100, 1)
    else:
        crop = None
        crop_image = None
        confidence = None
        result = "Sorry, we could not determine the best crop to be cultivated with the provided data."

    return render_template(
        "mm.html",
        result=result,
        crop_name=crop,
        crop_image=crop_image,
        confidence=confidence,
        form_data=form_data,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
