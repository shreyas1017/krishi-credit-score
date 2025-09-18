# ml_development/3_train_baseline_model.py
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Starting baseline model training...")

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv("ml_development/synthetic_krishi_data.csv")
except FileNotFoundError:
    print("Error: synthetic_krishi_data.csv not found.")
    print("Please run '1_generate_data.py' first.")
    exit()

# --- 2. Define Features (X) and Target (y) ---
X = df.drop('loan_repaid', axis=1)
y = df['loan_repaid']

# --- 3. Split Data into Training and Testing Sets ---
# We'll use 80% of the data for training and 20% for testing.
# random_state ensures the split is the same every time we run.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")


# --- 4. Train the Baseline XGBoost Model ---
print("\nTraining the XGBoost classifier...")
# We use standard, un-tuned parameters for our baseline
baseline_model = xgb.XGBClassifier(
    use_label_encoder=False, 
    eval_metric='logloss',
    random_state=42
)
baseline_model.fit(X_train, y_train)


# --- 5. Evaluate the Model ---
print("\nEvaluating model performance on the test set...")
y_pred = baseline_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Baseline Model Accuracy: {accuracy:.4f}")

# Generate a detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Defaulted (0)', 'Repaid (1)']))