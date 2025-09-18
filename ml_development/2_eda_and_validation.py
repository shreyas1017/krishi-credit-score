# ml_development/2_eda_and_validation.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("Starting Exploratory Data Analysis...")

# --- 1. Load the Dataset ---
try:
    df = pd.read_csv("ml_development/synthetic_krishi_data.csv")
except FileNotFoundError:
    print("Error: synthetic_krishi_data.csv not found.")
    print("Please run '1_generate_data.py' first.")
    exit()

# --- 2. Initial Data Inspection ---
print("\n--- Data Info ---")
df.info()

print("\n--- Descriptive Statistics ---")
print(df.describe())

print("\n--- Target Variable Distribution ---")
print(df['loan_repaid'].value_counts(normalize=True))


# --- 3. Visualizations ---

# Set plot style
sns.set_style("whitegrid")

# a) Histograms for feature distributions
print("\nGenerating feature distribution plots (histograms)...")
df.drop('loan_repaid', axis=1).hist(bins=30, figsize=(12, 8))
plt.suptitle("Distributions of Key Features")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("ml_development/feature_histograms.png")
print("Saved to ml_development/feature_histograms.png")


# b) Box plots to compare features by loan repayment status
# This is the MOST IMPORTANT validation step.
print("\nGenerating feature comparison plots (box plots)...")
features_to_compare = ['total_rainfall_last_12m', 'avg_temp_last_12m', 'avg_ndvi_last_12m', 'farm_size_acres']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Feature Comparison by Loan Repayment Status")

for i, feature in enumerate(features_to_compare):
    sns.boxplot(x='loan_repaid', y=feature, data=df, ax=axes[i//2, i%2])
    axes[i//2, i%2].set_title(f"{feature} vs. Loan Repaid")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("ml_development/feature_boxplots.png")
print("Saved to ml_development/feature_boxplots.png")
# Observation: We expect to see clear differences in these plots. For example,
# the box for 'loan_repaid = 1' should be higher for NDVI and rainfall.


# c) Correlation Heatmap
print("\nGenerating correlation heatmap...")
plt.figure(figsize=(10, 7))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.savefig("ml_development/correlation_heatmap.png")
print("Saved to ml_development/correlation_heatmap.png")


print("\nEDA complete. Please review the generated PNG files in the 'ml_development' folder.")