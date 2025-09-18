# ml_development/financial_model/4_finalize_financial_model.py
import pandas as pd
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

print("Starting final financial model training...")

# --- 1. Load the Preprocessed Dataset ---
X = pd.read_csv("ml_development/financial_model/X_processed.csv")
y = pd.read_csv("ml_development/financial_model/y_processed.csv")

# --- 2. Define the Final Model with our Best Parameters ---
# These are the optimal parameters we found in the tuning step
best_params = {
    'learning_rate': 0.05,
    'max_depth': 5,
    'n_estimators': 100,
    'eval_metric': 'logloss',
    'random_state': 42
}

final_financial_model = xgb.XGBClassifier(**best_params)

# --- 3. Train the Model on 100% of the Data ---
final_financial_model.fit(X, y)
print("Final financial model training complete.")

# --- 4. Save the Production-Ready Model Artefact ---
# IMPORTANT: We are saving to a NEW file name.
output_path = "model_artefacts/financial_model.xgb"
final_financial_model.save_model(output_path)

print(f"\nProduction financial model saved successfully to: {output_path}")