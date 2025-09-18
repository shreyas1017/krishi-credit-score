# ml_development/financial_model/2_preprocess_data.py
import pandas as pd
import numpy as np

print("Starting data preprocessing for the financial model...")

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv("farmer_credit_dataset.csv")
except FileNotFoundError:
    print("Error: 'farmer_credit_dataset.csv' not found in the root directory.")
    print("Please make sure you have downloaded the file and named it correctly.")
    exit()

# --- 2. Handle Missing Values ---
# For numerical columns, fill with the median
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# For categorical columns, fill with the mode
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Missing values handled.")


# --- 3. Advanced Feature Engineering (Corrected) ---
# Calculate total household income by summing the two income columns
df['total_household_income'] = df['Annual_Farm_Income'] + df['Off_Farm_Income']

# Replace zeros with a small number to avoid division by zero errors
df['Household_Size'] = df['Household_Size'].replace(0, 1)
df['total_household_income'] = df['total_household_income'].replace(0, 1)

df['income_per_person'] = df['total_household_income'] / df['Household_Size']
# Use the correct column name 'Existing_Loans_Amount'
df['loan_to_income_ratio'] = df['Existing_Loans_Amount'] / df['total_household_income']
print("New features 'income_per_person' and 'loan_to_income_ratio' created.")


# --- 4. Create a Binary Target Variable (y) ---
df['target'] = df['Loan_Repayment_History'].apply(
    lambda x: 1 if x in ['Good', 'Excellent'] else 0
)
y = df['target']


# --- 5. Define Features (X) ---
# We now also need to drop the new 'total_household_income' column from the features
columns_to_drop = [
    'Farmer_ID', 'Loan_Repayment_History', 'target',
    'Credit_Score', 'Eligible_Loan_Amount', 'total_household_income'
]
X = df.drop(columns=columns_to_drop)


# --- 6. One-Hot Encode Categorical Features ---
X_processed = pd.get_dummies(X, drop_first=True)
print(f"Data converted to {X_processed.shape[1]} numerical features.")


# --- 7. Save the Processed Data ---
X_processed_path = "ml_development/financial_model/X_processed.csv"
y_processed_path = "ml_development/financial_model/y_processed.csv"

X_processed.to_csv(X_processed_path, index=False)
y.to_csv(y_processed_path, index=False)

print(f"\nPreprocessing complete.")
print(f"Processed features saved to: {X_processed_path}")
print(f"Processed target saved to: {y_processed_path}")