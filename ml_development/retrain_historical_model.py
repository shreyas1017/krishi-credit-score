# ml_development/retrain_historical_model.py
# This script combines data generation and training for speed.
import pandas as pd
import numpy as np
import xgboost as xgb

# 1. Generate new synthetic data with historical features
features = {
    'avg_peak_ndvi_last_3y': np.random.uniform(0.3, 0.9, 5000),
    'years_of_low_peak_ndvi': np.random.randint(0, 4, 5000),
}
df = pd.DataFrame(features)
# Rule: high peak ndvi and low number of bad years = likely to repay
y = ((df['avg_peak_ndvi_last_3y'] > 0.7) & (df['years_of_low_peak_ndvi'] < 1)).astype(int)
df['loan_repaid'] = y
X = df.drop('loan_repaid', axis=1)

# 2. Train and save the new model
final_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
final_model.fit(X, y)
final_model.save_model("model_artefacts/krishi_model_historical.xgb")
print("New historical model saved successfully!")