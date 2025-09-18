# ml_development/3_train_historical_model.py
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Starting historical model training...")

# --- 1. Load the Historical Dataset ---
try:
    df = pd.read_csv("ml_development/synthetic_krishi_historical_data.csv")
except FileNotFoundError:
    print("Error: synthetic_krishi_historical_data.csv not found.")
    print("Please run '1_generate_data.py' first.")
    exit()

# --- 2. Define Features (X) and Target (y) ---
# We are only using the core historical features we engineered.
features = ['avg_peak_ndvi_last_3y', 'years_of_low_peak_ndvi']
X = df[features]
y = df['loan_repaid']

# --- 3. Split Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")


# --- 4. Train the Historical XGBoost Model ---
print("\nTraining the XGBoost classifier on historical features...")
historical_model = xgb.XGBClassifier(
    use_label_encoder=False, 
    eval_metric='logloss',
    random_state=42
)
historical_model.fit(X_train, y_train)


# --- 5. Evaluate the Model ---
print("\nEvaluating model performance on the test set...")
y_pred = historical_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Historical Model Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Defaulted (0)', 'Repaid (1)']))