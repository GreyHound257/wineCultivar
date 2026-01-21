from flask import Flask, request, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load Model and Scaler
# We use absolute paths to ensure Vercel finds the files correctly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'wine_cultivar_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get data from form
        features = [
            float(request.form['alcohol']),
            float(request.form['malic_acid']),
            float(request.form['ash']),
            float(request.form['magnesium']),
            float(request.form['flavanoids']),
            float(request.form['color_intensity'])
        ]
        
        # 2. Scale features
        final_features = np.array([features])
        final_features_scaled = scaler.transform(final_features)
        
        # 3. Predict
        prediction = model.predict(final_features_scaled)[0]
        
        # 4. Map to name
        cultivar_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
        result = cultivar_map.get(prediction, "Unknown")
        
        return render_template('index.html', prediction_text=f'Result: {result}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

# Required for Vercel
if __name__ == "__main__":
    app.run(debug=True)