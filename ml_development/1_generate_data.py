# ml_development/1_generate_data.py
import pandas as pd
import numpy as np

print("Starting historical synthetic data generation...")

NUM_SAMPLES = 5000

# --- Define Logical Rules for Historical Data ---

# High Performers (good long-term history)
high_perf_size = int(NUM_SAMPLES * 0.7)
high_perf_features = {
    'avg_peak_ndvi_last_3y': np.random.normal(loc=0.85, scale=0.05, size=high_perf_size),
    'years_of_low_peak_ndvi': np.random.randint(0, 2, size=high_perf_size), # 0 or 1 bad year
}
df_high = pd.DataFrame(high_perf_features)
# Assume 95% of this group successfully repays the loan
df_high['loan_repaid'] = np.random.choice([0, 1], size=high_perf_size, p=[0.05, 0.95])


# Low Performers (poor long-term history)
low_perf_size = NUM_SAMPLES - high_perf_size
low_perf_features = {
    'avg_peak_ndvi_last_3y': np.random.normal(loc=0.5, scale=0.1, size=low_perf_size),
    'years_of_low_peak_ndvi': np.random.randint(2, 4, size=low_perf_size), # 2 or 3 bad years
}
df_low = pd.DataFrame(low_perf_features)
# Assume only 40% of this group successfully repays the loan
df_low['loan_repaid'] = np.random.choice([0, 1], size=low_perf_size, p=[0.60, 0.40])


# --- Combine and Shuffle the Data ---
final_df = pd.concat([df_high, df_low])

# Add other features for more realism (though our model won't use them directly)
final_df['farm_size_acres'] = np.random.uniform(1, 20, size=NUM_SAMPLES)
final_df['is_currently_fallow'] = np.random.choice([True, False], size=NUM_SAMPLES, p=[0.2, 0.8])


# Shuffle the dataset to mix the samples
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Ensure data is within realistic bounds
final_df['avg_peak_ndvi_last_3y'] = final_df['avg_peak_ndvi_last_3y'].clip(0, 1)


# --- Save the Dataset to a NEW CSV file ---
output_path = "ml_development/synthetic_krishi_historical_data.csv"
final_df.to_csv(output_path, index=False)

print(f"Successfully generated {NUM_SAMPLES} samples.")
print("Historical dataset preview:")
print(final_df.head())
print(f"\nDataset saved to {output_path}")