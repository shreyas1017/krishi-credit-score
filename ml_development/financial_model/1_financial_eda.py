# ml_development/financial_model/1_financial_eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Starting EDA for the financial dataset...")

# --- 1. Load the Dataset ---
# NOTE: This script assumes the new dataset file is named 'farmer_credit_dataset.csv'
# and is located in the root project folder.
try:
    df = pd.read_csv("farmer_credit_dataset.csv")
except FileNotFoundError:
    print("Error: 'farmer_credit_dataset.csv' not found in the root directory.")
    print("Please make sure you have downloaded the file and named it correctly.")
    exit()

# --- 2. Initial Data Inspection ---
print("\n--- Data Info ---")
df.info()

print("\n--- Descriptive Statistics for Numerical Columns ---")
print(df.describe())

print("\n--- Value Counts for Categorical Columns ---")
# Select columns with 'object' datatype
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\n-- {col} --")
    # Show top 5 for brevity if there are many unique values
    if df[col].nunique() > 10:
        print(df[col].value_counts(normalize=True).head())
    else:
        print(df[col].value_counts(normalize=True))


# --- 3. Visualizations ---
print("\nGenerating plots...")
sns.set_style("whitegrid")

# a) Distribution of Loan Repayment History
plt.figure(figsize=(10, 6))
sns.countplot(y='Loan_Repayment_History', data=df, order=df['Loan_Repayment_History'].value_counts().index)
plt.title('Distribution of Loan Repayment History')
plt.xlabel('Count')
plt.ylabel('Repayment History')
plt.tight_layout()
plt.savefig("ml_development/financial_model/repayment_history_distribution.png")
print("Saved repayment distribution plot.")

# b) Credit Score by Repayment History
plt.figure(figsize=(10, 6))
sns.boxplot(y='Loan_Repayment_History', x='Credit_Score', data=df)
plt.title('Credit Score Distribution by Repayment History')
plt.xlabel('Credit Score')
plt.ylabel('Repayment History')
plt.tight_layout()
plt.savefig("ml_development/financial_model/score_vs_history_boxplot.png")
print("Saved score vs. history boxplot.")

print("\nEDA complete. Review the generated PNG files in 'ml_development/financial_model/'.")