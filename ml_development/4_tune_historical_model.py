# ml_development/4_tune_historical_model.py
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import warnings

# Suppress the UserWarning
warnings.filterwarnings("ignore", category=UserWarning)

print("Starting historical model hyperparameter tuning...")

# --- 1. Load the Historical Dataset ---
df = pd.read_csv("ml_development/synthetic_krishi_historical_data.csv")

# --- 2. Define Features (X) and Target (y) ---
features = ['avg_peak_ndvi_last_3y', 'years_of_low_peak_ndvi']
X = df[features]
y = df['loan_repaid']

# --- 3. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 4. Define the Model and Parameter Grid ---
# Note: We've removed the 'use_label_encoder' parameter
model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1],
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='accuracy',
    cv=3,
    verbose=2,
    n_jobs=-1
)

# --- 5. Run the Grid Search ---
print("\nRunning GridSearchCV... This may take a minute.")
grid_search.fit(X_train, y_train)

# --- 6. Evaluate the Best Model ---
print("\n--- Tuning Complete ---")
print(f"Best Parameters Found: {grid_search.best_params_}")

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nTuned Historical Model Accuracy: {accuracy:.4f}")

print("\nClassification Report for Tuned Model:")
print(classification_report(y_test, y_pred, target_names=['Defaulted (0)', 'Repaid (1)']))