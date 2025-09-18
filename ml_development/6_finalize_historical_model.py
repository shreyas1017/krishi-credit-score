# ml_development/6_finalize_historical_model.py
import pandas as pd
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

print("Starting final historical model training...")

# --- 1. Load the Historical Dataset ---
df = pd.read_csv("ml_development/synthetic_krishi_historical_data.csv")

# --- 2. Define Features (X) and Target (y) using ALL data ---
features = ['avg_peak_ndvi_last_3y', 'years_of_low_peak_ndvi']
X = df[features]
y = df['loan_repaid']
print(f"Training final model on {len(df)} samples.")

# --- 3. Define the Final Model with our Best Parameters ---
# These are the optimal parameters we found in the tuning step
best_params = {
    'learning_rate': 0.05,
    'max_depth': 5,
    'n_estimators': 100,
    'eval_metric': 'logloss',
    'random_state': 42
}
final_historical_model = xgb.XGBClassifier(**best_params)

# --- 4. Train the Model on 100% of the Data ---
final_historical_model.fit(X, y)
print("Final historical model training complete.")

# --- 5. Save the Production-Ready Model Artefact ---
output_path = "model_artefacts/krishi_model_historical.xgb"
final_historical_model.save_model(output_path)

print(f"\nProduction historical model saved successfully to: {output_path}")