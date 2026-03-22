import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Generate 300 datapoints
n_samples = 300

# Create base independent variables
# Temperature in Celsius (floats)
temperature = np.random.normal(20, 5, n_samples)

# Humidity in percentage (floats)
humidity = np.random.normal(60, 15, n_samples)

# Pressure in hPa (floats)
pressure = np.random.normal(1013, 50, n_samples)

# Wind speed in km/h (floats)
wind_speed = np.random.normal(15, 8, n_samples)

# Day of month (integers 1-31)
day_of_month = np.random.randint(1, 32, n_samples)

# Create correlated variables
# Heat index - positively correlated with temperature and humidity
heat_index = 0.8 * temperature + 0.3 * humidity + np.random.normal(0, 2, n_samples)

# Wind chill - negatively correlated with temperature and wind speed
wind_chill = -0.6 * temperature + 0.4 * wind_speed + np.random.normal(0, 3, n_samples)

# Create a variable with near-zero correlation to others
# Elevation in meters (integers)
elevation = np.random.randint(0, 1000, n_samples)

# Create DataFrame
df = pd.DataFrame({
    'temperature_celsius': temperature,
    'humidity_percent': humidity,
    'pressure_hpa': pressure,
    'wind_speed_kmh': wind_speed,
    'day_of_month': day_of_month,
    'heat_index': heat_index,
    'wind_chill_celsius': wind_chill,
    'elevation_meters': elevation
})

# Calculate and print statistics to verify requirements
print("Dataset Statistics:")
print("==================")
print("Means:")
for col in df.columns:
    print(f"{col}: {df[col].mean():.2f}")

print("\nStandard Deviations:")
for col in df.columns:
    print(f"{col}: {df[col].std():.2f}")

print("\nCorrelations:")
correlation_matrix = df.corr()
print(correlation_matrix.round(3))

# Verify requirements
print("\nRequirement Verification:")
print("=========================")

# Check different means
means = [df[col].mean() for col in df.columns]
print(f"All means different: {len(set([round(m, 2) for m in means])) == len(means)}")

# Check different standard deviations
stds = [df[col].std() for col in df.columns]
print(f"All stds different: {len(set([round(s, 2) for s in stds])) == len(stds)}")

# Check integer columns
integer_cols = [col for col in df.columns if df[col].dtype == 'int64']
print(f"Integer columns: {integer_cols}")

# Check float columns
float_cols = [col for col in df.columns if df[col].dtype == 'float64']
print(f"Float columns: {float_cols}")

# Check correlations
corr_pairs = []
for i in range(len(df.columns)):
    for j in range(i+1, len(df.columns)):
        corr_val = correlation_matrix.iloc[i, j]
        corr_pairs.append((df.columns[i], df.columns[j], corr_val))

positive_corr = [pair for pair in corr_pairs if pair[2] > 0.2]
negative_corr = [pair for pair in corr_pairs if pair[2] < -0.4]
zero_corr = [pair for pair in corr_pairs if abs(pair[2]) < 0.1]

print(f"Positive correlations (>0.2): {len(positive_corr)}")
for pair in positive_corr[:3]:  # Show first 3
    print(f"  {pair[0]} - {pair[1]}: {pair[2]:.3f}")

print(f"Negative correlations (<-0.4): {len(negative_corr)}")
for pair in negative_corr[:3]:  # Show first 3
    print(f"  {pair[0]} - {pair[1]}: {pair[2]:.3f}")

print(f"Near-zero correlations (<0.1): {len(zero_corr)}")
for pair in zero_corr[:3]:  # Show first 3
    print(f"  {pair[0]} - {pair[1]}: {pair[2]:.3f}")

# Save to CSV
import os
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artificial_dataset.csv')
df.to_csv(output_path, index=False)
print(f"\nDataset saved to {output_path}")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")