# ml_development/6_finalize_model.py
import pandas as pd
import xgboost as xgb
import warnings

# Suppress XGBoost UserWarning
warnings.filterwarnings("ignore", category=UserWarning)

print("Starting final model training...")

# --- 1. Load the ENTIRE Dataset ---
df = pd.read_csv("ml_development/synthetic_krishi_data.csv")

# --- 2. Define Features (X) and Target (y) using ALL data ---
X = df.drop('loan_repaid', axis=1)
y = df['loan_repaid']
print(f"Training final model on {len(df)} samples.")


# --- 3. Define the Final Model with our Best Parameters ---
# These are the optimal parameters we discovered in Step 4
best_params = {
    'gamma': 0.1,
    'learning_rate': 0.05,
    'max_depth': 3,
    'n_estimators': 100,
    'eval_metric': 'logloss',
    'random_state': 42
}

final_model = xgb.XGBClassifier(**best_params)


# --- 4. Train the Model on 100% of the Data ---
final_model.fit(X, y)
print("Final model training complete.")


# --- 5. Save the Production-Ready Model Artefact ---
# This will overwrite the dummy model in the application's model folder
output_path = "model_artefacts/krishi_model.xgb"
final_model.save_model(output_path)

print(f"\nProduction model saved successfully to: {output_path}")
print("The FastAPI application will now use this new, improved model.")