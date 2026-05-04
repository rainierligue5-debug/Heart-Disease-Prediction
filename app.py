from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model.pkl")

try:
    scaler = joblib.load("scaler.pkl")
except:
    scaler = None


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form

        # Get input safely
        features = [
            float(data.get('age', 0)),
            float(data.get('sex', 0)),
            float(data.get('cp', 0)),
            float(data.get('trestbps', 0)),
            float(data.get('chol', 0)),
            float(data.get('fbs', 0)),
            float(data.get('restecg', 0)),
            float(data.get('thalach', 0)),
            float(data.get('exang', 0)),
            float(data.get('oldpeak', 0)),
            float(data.get('slope', 0)),
            float(data.get('ca', 0)),
            float(data.get('thal', 0))
        ]

        # IMPORTANT: must match training order exactly
        columns = [
            'age','sex','cp','trestbps','chol','fbs',
            'restecg','thalach','exang','oldpeak',
            'slope','ca','thal'
        ]

        features_df = pd.DataFrame([features], columns=columns)

        # Apply scaling if available
        if scaler is not None:
            features_input = scaler.transform(features_df)
        else:
            features_input = features_df

        # Prediction
        prediction = model.predict(features_input)[0]

        # Confidence score (if model supports it)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(features_input)[0]
            confidence = max(prob) * 100
        else:
            confidence = 0

        # Result output
        if prediction == 1:
            result = f" High Risk ({confidence:.2f}%) - Please consult a doctor."
        else:
            result = f" Low Risk ({confidence:.2f}%)"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")


if __name__ == "__main__":
    app.run(debug=True)