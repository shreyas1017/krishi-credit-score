# ml_development/5_evaluate_final_model.py
import pandas as pd
import xgboost as xgb
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

print("Starting final model evaluation...")

# --- 1. Load the Dataset ---
df = pd.read_csv("ml_development/synthetic_krishi_data.csv")

# --- 2. Define Features (X) and Target (y) and Split Data ---
X = df.drop('loan_repaid', axis=1)
y = df['loan_repaid']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 3. Train the Final Model using the BEST Parameters ---
# These are the parameters we found in the previous step
best_params = {
    'gamma': 0.1,
    'learning_rate': 0.05,
    'max_depth': 3,
    'n_estimators': 100,
    'eval_metric': 'logloss',
    'random_state': 42
}

final_model = xgb.XGBClassifier(**best_params)
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)


# --- 4. Generate and Plot a Confusion Matrix ---
print("\nGenerating confusion matrix...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted Default (0)', 'Predicted Repaid (1)'],
            yticklabels=['Actual Default (0)', 'Actual Repaid (1)'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix for Tuned Model')
plt.savefig("ml_development/confusion_matrix.png")
print("Saved to ml_development/confusion_matrix.png")


# --- 5. Generate and Plot Feature Importance ---
print("\nGenerating feature importance plot...")
feature_importances = pd.Series(final_model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances, y=feature_importances.index)
plt.title('Feature Importance')
plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig("ml_development/feature_importance.png")
print("Saved to ml_development/feature_importance.png")

print("\nFinal evaluation complete.")