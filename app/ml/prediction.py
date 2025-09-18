# app/ml/prediction.py
import xgboost as xgb
import pandas as pd

def _scale_to_credit_score(probability: float) -> float:
    return 300 + (probability * 550)

def predict_krishi_score(model_path: str, feature_dict: dict) -> float:
    MODEL_FEATURES = ['total_rainfall_last_12m', 'avg_temp_last_12m', 'avg_ndvi_last_12m', 'farm_size_acres']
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
    try:
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        with open('ml_development/financial_model/X_processed_column_order.txt', 'r') as f:
            model_features = [line.strip() for line in f]
        input_df = pd.DataFrame(columns=model_features)
        input_df.loc[0] = 0.0
        for key, value in feature_dict.items():
            if key in input_df.columns:
                input_df.loc[0, key] = value
        probability = model.predict_proba(input_df)[0][1]
        financial_score = _scale_to_credit_score(probability)
        return float(round(financial_score, 2))
    except Exception as e:
        print(f"Error during financial model prediction: {e}")
        return 300.0