from flask import Flask, request, render_template
import joblib
import numpy as np
import pandas as pd  # Add this line

app = Flask(__name__)
model = joblib.load('model/car_price_model.pkl')  # Trained model

# Feature names used during training
feature_names =['present_price', 'fuel_type', 'transmission','age']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect all input values from the form
        features = [float(x) for x in request.form.values()]
        
        # Wrap it in a DataFrame with correct feature names
        input_df = pd.DataFrame([features], columns=feature_names)
        
        # Make prediction
        prediction = model.predict(input_df)

        return render_template('index.html', prediction_text=f"Predicted Car Price: ₹{prediction[0]:,.2f} lakhs")
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
