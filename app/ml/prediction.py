# app/ml/prediction.py
import xgboost as xgb
import pandas as pd
import os

def _scale_to_credit_score(probability: float) -> float:
    return 300 + (probability * 550)

def predict_krishi_score(model_path: str, feature_dict: dict) -> float:
    """
    Loads the original 'snapshot' Krishi model and predicts a score.
    """
    # --- THIS IS PART OF THE FIX ---
    # Add 'farm_size_acres' to the list of expected features
    MODEL_FEATURES = [
        'total_rainfall_last_12m', 
        'avg_temp_last_12m', 
        'avg_ndvi_last_12m',
        'farm_size_acres' 
    ]
    try:
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        features_df = pd.DataFrame([feature_dict])[MODEL_FEATURES]
        probability = model.predict_proba(features_df)[0][1]
        credit_score = _scale_to_credit_score(probability)
        return float(round(credit_score, 2))
    except Exception as e:
        print(f"Error during krishi model prediction: {e}")
        return 300.0

def predict_financial_score(model_path: str, feature_dict: dict) -> float:
    """
    Loads the financial model and predicts a score based on financial data.
    """
    try:
        model = xgb.XGBClassifier()
        model.load_model(model_path)

        # Load the exact feature order the model was trained on
        with open('ml_development/financial_model/X_processed_column_order.txt', 'r') as f:
            model_features = [line.strip() for line in f]
            
        # Create a DataFrame with the correct columns, initialized to zero
        input_df = pd.DataFrame(columns=model_features)
        input_df.loc[0] = 0.0
        
        # Fill in the values we have from the input dictionary
        for key, value in feature_dict.items():
            if key in input_df.columns:
                input_df.loc[0, key] = value

        probability = model.predict_proba(input_df)[0][1]
        financial_score = _scale_to_credit_score(probability)
        
        # --- THIS IS THE FIX ---
        # Ensure we return a standard Python float
        return float(round(financial_score, 2))

    except Exception as e:
        print(f"Error during financial model prediction: {e}")
        return 300.0