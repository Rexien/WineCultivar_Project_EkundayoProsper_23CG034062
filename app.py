from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
# Ensure paths are correct relative to app.py
MODEL_PATH = os.path.join('model', 'wine_cultivar_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Feature names for reference
FEATURES = ['alcohol', 'flavanoids', 'color_intensity', 'hue', 'proline', 'magnesium']

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            # Get data from form
            input_data = [
                float(request.form['alcohol']),
                float(request.form['flavanoids']),
                float(request.form['color_intensity']),
                float(request.form['hue']),
                float(request.form['proline']),
                float(request.form['magnesium'])
            ]
            
            # Convert to numpy array and reshape
            input_array = np.array(input_data).reshape(1, -1)
            
            # Scale the input
            input_scaled = scaler.transform(input_array)
            
            # Predict
            pred_class = model.predict(input_scaled)[0]
            
            # Class mapping (0, 1, 2) to Cultivars
            # The dataset target names are 'class_0', 'class_1', 'class_2' usually mapped to Cultivar 1, 2, 3
            cultivar_map = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
            prediction = cultivar_map.get(pred_class, f"Unknown (Class {pred_class})")
            
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
