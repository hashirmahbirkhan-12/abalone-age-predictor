from flask import Flask, render_template, request
import numpy as np, pandas as pd, joblib, json
from tensorflow import keras

app = Flask(__name__)

model = keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")
feature_order = json.load(open("feature_order.json"))

NUMERIC = ["Length", "Diameter", "Height", "Whole_weight",
           "Shucked_weight", "Viscera_weight", "Shell_weight"]

@app.route("/")
def home():
    return render_template("index.html", error=None, values={})

@app.route("/predict", methods=["POST"])
def predict():
    values = request.form.to_dict()
    row = {}

    # Validate the inputs
    sex = values.get("Sex", "")
    if sex not in ("F", "I", "M"):
        return render_template("index.html", error="Please select a valid Sex.", values=values)

    for name in NUMERIC:
        raw = values.get(name, "").strip()
        if raw == "":
            return render_template("index.html", error=f"{name} is required.", values=values)
        try:
            val = float(raw)
        except ValueError:
            return render_template("index.html", error=f"{name} must be a number.", values=values)
        if val <= 0 or val > 5:
            return render_template("index.html", error=f"{name} must be greater than 0 and at most 5.", values=values)
        row[name] = val

    # Same encoding as training (one-hot Sex)
    row["Sex_F"] = 1 if sex == "F" else 0
    row["Sex_I"] = 1 if sex == "I" else 0
    row["Sex_M"] = 1 if sex == "M" else 0

    # Same feature order and scaling as training
    X = pd.DataFrame([row])[feature_order]
    X_scaled = scaler.transform(X)
    rings = float(model.predict(X_scaled, verbose=0)[0][0])

    return render_template("result.html",
                           rings=round(rings, 1),
                           age=round(rings + 1.5, 1),
                           values=values)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)