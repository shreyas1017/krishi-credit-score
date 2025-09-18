# ml_development/1_generate_data.py
import pandas as pd
import numpy as np

print("Starting synthetic data generation...")

# Define the number of sample farmers
NUM_SAMPLES = 5000

# --- Define Logical Rules for Data Generation ---
# We'll create two clusters of farmers: 'high_performers' and 'low_performers'
# to ensure our data has a clear, logical pattern.

# High Performers (likely to repay loans)
high_perf_size = int(NUM_SAMPLES * 0.7) # 70% of farmers
high_perf_features = {
    'total_rainfall_last_12m': np.random.normal(loc=1200, scale=200, size=high_perf_size),
    'avg_temp_last_12m': np.random.normal(loc=25, scale=3, size=high_perf_size),
    'avg_ndvi_last_12m': np.random.normal(loc=0.8, scale=0.05, size=high_perf_size)
}
df_high = pd.DataFrame(high_perf_features)
# Assume 95% of this group successfully repays the loan
df_high['loan_repaid'] = np.random.choice([0, 1], size=high_perf_size, p=[0.05, 0.95])


# Low Performers (less likely to repay loans)
low_perf_size = NUM_SAMPLES - high_perf_size # The remaining 30%
low_perf_features = {
    'total_rainfall_last_12m': np.random.normal(loc=700, scale=300, size=low_perf_size),
    'avg_temp_last_12m': np.random.normal(loc=28, scale=5, size=low_perf_size),
    'avg_ndvi_last_12m': np.random.normal(loc=0.4, scale=0.1, size=low_perf_size)
}
df_low = pd.DataFrame(low_perf_features)
# Assume only 40% of this group successfully repays the loan
df_low['loan_repaid'] = np.random.choice([0, 1], size=low_perf_size, p=[0.60, 0.40])


# --- Combine and Shuffle the Data ---
final_df = pd.concat([df_high, df_low])

# Add some noise and additional features
final_df['farm_size_acres'] = np.random.uniform(1, 20, size=NUM_SAMPLES)
# Add a small chance for high-performing farms to have a bad outcome due to other factors
final_df['loan_repaid'] = np.where(
    (final_df['farm_size_acres'] < 2) & (final_df['loan_repaid'] == 1),
    np.random.choice([0, 1], p=[0.1, 0.9]), # 10% chance of flipping to 0
    final_df['loan_repaid']
)

# Shuffle the dataset to mix the samples
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Ensure data is within realistic bounds
final_df['avg_ndvi_last_12m'] = final_df['avg_ndvi_last_12m'].clip(0, 1)
final_df['total_rainfall_last_12m'] = final_df['total_rainfall_last_12m'].clip(0)


# --- Save the Dataset to a CSV file ---
output_path = "ml_development/synthetic_krishi_data.csv"
final_df.to_csv(output_path, index=False)

print(f"Successfully generated {NUM_SAMPLES} samples.")
print("Dataset preview:")
print(final_df.head())
print(f"\nDataset saved to {output_path}")