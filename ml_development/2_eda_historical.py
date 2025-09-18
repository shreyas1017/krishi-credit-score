# ml_development/2_eda_historical.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Starting EDA for the historical dataset...")

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv("ml_development/synthetic_krishi_historical_data.csv")
except FileNotFoundError:
    print("Error: synthetic_krishi_historical_data.csv not found.")
    print("Please run '1_generate_data.py' first.")
    exit()

# --- 2. Initial Data Inspection ---
print("\n--- Data Info ---")
df.info()

print("\n--- Descriptive Statistics ---")
print(df.describe())

# --- 3. Visualizations ---
sns.set_style("whitegrid")

# a) Box plots to compare new features by loan repayment status
print("\nGenerating historical feature comparison plots (box plots)...")
features_to_compare = ['avg_peak_ndvi_last_3y', 'years_of_low_peak_ndvi']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Historical Feature Comparison by Loan Repayment Status")

for i, feature in enumerate(features_to_compare):
    sns.boxplot(x='loan_repaid', y=feature, data=df, ax=axes[i])
    axes[i].set_title(f"{feature} vs. Loan Repaid")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("ml_development/historical_feature_boxplots.png")
print("Saved to ml_development/historical_feature_boxplots.png")

# b) Correlation Heatmap
print("\nGenerating historical correlation heatmap...")
plt.figure(figsize=(10, 7))
# We are only interested in the new features for this heatmap
correlation_matrix = df[['avg_peak_ndvi_last_3y', 'years_of_low_peak_ndvi', 'loan_repaid']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Historical Feature Correlation Heatmap")
plt.savefig("ml_development/historical_correlation_heatmap.png")
print("Saved to ml_development/historical_correlation_heatmap.png")


print("\nEDA complete. Please review the generated PNG files.")