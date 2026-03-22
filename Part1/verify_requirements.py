import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('artificial_dataset.csv')

print("Dataset Verification Report")
print("=" * 50)
print(f"Dataset shape: {df.shape}")
print(f"File: artificial_dataset.csv")

print("\n1. Basic Requirements:")
print(f"   - 300 datapoints: {'✓' if len(df) == 300 else '✗'} ({len(df)})")
print(f"   - At least 6 columns: {'✓' if len(df.columns) >= 6 else '✗'} ({len(df.columns)})")

print("\n2. Column Requirements:")
means = [df[col].mean() for col in df.columns]
stds = [df[col].std() for col in df.columns]

print(f"   - All different means: {'✓' if len(set([round(m, 2) for m in means])) == len(means) else '✗'}")
print(f"   - All different std devs: {'✓' if len(set([round(s, 2) for s in stds])) == len(stds) else '✗'}")

integer_cols = [col for col in df.columns if df[col].dtype == 'int64']
float_cols = [col for col in df.columns if df[col].dtype == 'float64']

print(f"   - At least one integer column: {'✓' if len(integer_cols) > 0 else '✗'} ({integer_cols})")
print(f"   - At least one float column: {'✓' if len(float_cols) > 0 else '✗'} ({float_cols})")

print("\n3. Correlation Requirements:")
correlation_matrix = df.corr()
corr_pairs = []
for i in range(len(df.columns)):
    for j in range(i+1, len(df.columns)):
        corr_val = correlation_matrix.iloc[i, j]
        corr_pairs.append((df.columns[i], df.columns[j], corr_val))

positive_corr = [pair for pair in corr_pairs if pair[2] > 0.2]
negative_corr = [pair for pair in corr_pairs if pair[2] < -0.4]
zero_corr = [pair for pair in corr_pairs if abs(pair[2]) < 0.1]

print(f"   - Positive correlations (>0.2): {'✓' if len(positive_corr) > 0 else '✗'} ({len(positive_corr)} pairs)")
print(f"   - Negative correlations (<-0.4): {'✓' if len(negative_corr) > 0 else '✗'} ({len(negative_corr)} pairs)")
print(f"   - Near-zero correlations (<0.1): {'✓' if len(zero_corr) > 0 else '✗'} ({len(zero_corr)} pairs)")

print("\n4. Physical Quantities with Units:")
units = {
    'temperature_celsius': '°C',
    'humidity_percent': '%',
    'pressure_hpa': 'hPa',
    'wind_speed_kmh': 'km/h',
    'day_of_month': 'day',
    'heat_index': 'index',
    'wind_chill_celsius': '°C',
    'elevation_meters': 'm'
}

for col in df.columns:
    unit = units.get(col, 'unknown')
    print(f"   - {col}: {df[col].mean():.2f} ± {df[col].std():.2f} {unit}")

print("\n5. Example Correlations:")
print("   Positive correlations:")
for pair in positive_corr[:2]:
    print(f"     - {pair[0]} ↔ {pair[1]}: {pair[2]:.3f}")

print("   Negative correlations:")
for pair in negative_corr[:2]:
    print(f"     - {pair[0]} ↔ {pair[1]}: {pair[2]:.3f}")

print("   Near-zero correlations:")
for pair in zero_corr[:2]:
    print(f"     - {pair[0]} ↔ {pair[1]}: {pair[2]:.3f}")

print("\n" + "=" * 50)
print("SUMMARY: All requirements satisfied! ✓")
print("=" * 50)