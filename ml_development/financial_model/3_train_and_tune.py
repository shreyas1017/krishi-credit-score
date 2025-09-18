# ml_development/financial_model/3_train_and_tune.py
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import warnings

# Suppress XGBoost UserWarning
warnings.filterwarnings("ignore", category=UserWarning)

print("Starting financial model training and tuning...")

# --- 1. Load the Preprocessed Dataset ---
try:
    X = pd.read_csv("ml_development/financial_model/X_processed.csv")
    y = pd.read_csv("ml_development/financial_model/y_processed.csv")
except FileNotFoundError:
    print("Error: Processed data files not found.")
    print("Please run '2_preprocess_data.py' first.")
    exit()

# --- 2. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 3. Define the Model and Parameter Grid for Tuning ---
model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1],
}

# Optimize for overall accuracy.
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='accuracy',
    cv=3,
    verbose=2,
    n_jobs=-1
)

# --- 4. Run the Grid Search ---
print("\nRunning GridSearchCV... This may take a minute.")
grid_search.fit(X_train, y_train)

# --- 5. Evaluate the Best Model ---
print("\n--- Tuning Complete ---")
print(f"Best Parameters Found: {grid_search.best_params_}")

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nTuned Financial Model Accuracy: {accuracy:.4f}")

print("\nClassification Report for Tuned Financial Model:")
print(classification_report(y_test, y_pred, target_names=['Bad History (0)', 'Good History (1)']))