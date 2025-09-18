# ml_development/4_tune_model.py
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import warnings

# Suppress the XGBoost UserWarning about use_label_encoder
warnings.filterwarnings("ignore", category=UserWarning)

print("Starting model hyperparameter tuning...")

# --- 1. Load the Dataset ---
df = pd.read_csv("ml_development/synthetic_krishi_data.csv")

# --- 2. Define Features (X) and Target (y) ---
X = df.drop('loan_repaid', axis=1)
y = df['loan_repaid']

# --- 3. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 4. Define the Model and Parameter Grid for Tuning ---
model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)

# This grid defines the 'settings' we want to test.
# Keeping it small to run quickly in a hackathon setting.
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05, 0.1],
    'gamma': [0, 0.1]
}

# We will optimize for the 'f1_weighted' score, which is a good balance for imbalanced classes.
# cv=3 means 3-fold cross-validation.
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='f1_weighted',
    cv=3,
    verbose=2, # Shows progress
    n_jobs=-1  # Use all available CPU cores
)

# --- 5. Run the Grid Search ---
print("\nRunning GridSearchCV... This may take a few minutes.")
grid_search.fit(X_train, y_train)

# --- 6. Evaluate the Best Model ---
print("\n--- Tuning Complete ---")
print(f"Best Parameters Found: {grid_search.best_params_}")

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nTuned Model Accuracy: {accuracy:.4f}")

print("\nClassification Report for Tuned Model:")
print(classification_report(y_test, y_pred, target_names=['Defaulted (0)', 'Repaid (1)']))