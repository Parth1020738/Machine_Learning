from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np

# Load model and feature columns
rf_model = joblib.load("used_car_price_rf_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

app = Flask(__name__)

def predict_price(input_dict):
    df_input = pd.DataFrame([input_dict])
    df_input['car_age'] = 2025 - df_input['yr_mfr']
    df_input['price_per_km'] = 0
    df_input['depreciation_rate'] = 0

    categorical_cols = ['fuel_type', 'transmission', 'body_type', 'car_rating', 'car_availability']
    df_input = pd.get_dummies(df_input, columns=categorical_cols, drop_first=True)

    for col in feature_columns:
        if col not in df_input.columns:
            df_input[col] = 0

    df_input = df_input[feature_columns]
    log_price_pred = rf_model.predict(df_input)[0]
    return round(np.expm1(log_price_pred), 0)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    input_data = {key: request.form[key] for key in request.form}
    
    # Convert numeric fields
    numeric_fields = ['yr_mfr','kms_run','original_price','total_owners','assured_buy',
                      'is_hot','fitness_certificate','emi_starts_from','booking_down_pymnt',
                      'reserved','warranty_avail']
    for field in numeric_fields:
        input_data[field] = float(input_data[field])
    
    price = predict_price(input_data)
    return render_template('index.html', prediction_text=f"Predicted Price: ₹ {price}")

if __name__ == "__main__":
    app.run(debug=True)
