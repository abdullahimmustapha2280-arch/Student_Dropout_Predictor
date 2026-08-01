from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/student_dropout_pipeline.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    student = pd.DataFrame([data])

    prediction = model.predict(student)[0]
    probability = float(model.predict_proba(student).max())

    return jsonify({
        "prediction": prediction,
        "probability": probability
    })

if __name__ == "__main__":
    app.run(debug=True)

