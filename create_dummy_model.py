# create_dummy_model.py
import xgboost as xgb
import pandas as pd
import numpy as np

print("Creating a dummy pre-trained model...")

# Create a synthetic dataset that matches our feature names
data = {
    'total_rainfall_last_12m': np.random.uniform(500, 2000, 100),
    'avg_temp_last_12m': np.random.uniform(20, 35, 100),
    'avg_ndvi_last_12m': np.random.uniform(0.2, 0.9, 100)
}
df = pd.DataFrame(data)

# Create a dummy target variable (1 = good loan, 0 = bad loan)
# Let's pretend higher NDVI and rainfall are good
y = ((df['avg_ndvi_last_12m'] > 0.6) & (df['total_rainfall_last_12m'] > 1000)).astype(int)

# Train a simple XGBoost Classifier
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(df, y)

# Save the model to the designated folder
model_path = "model_artefacts/krishi_model.xgb"
model.save_model(model_path)

print(f"Dummy model saved successfully to {model_path}!")