import os
from flask import Flask, request, jsonify
import pickle
import joblib
import numpy as np

app = Flask(__name__)


model = joblib.load("models\\best_model.pkl")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "message": "Servicio funcionando"}), 200

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    if data is None or "features" not in data:
        return jsonify({"error": "Debes enviar un campo 'features' en el JSON"}), 400

    try:
        features = np.array(data["features"]).reshape(1, -1)
        prediction = model.predict(features)
        proba = model.predict_proba(features).tolist() if hasattr(model, "predict_proba") else None

        return jsonify({
            "prediction": int(prediction[0]),
            "probability": proba
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
