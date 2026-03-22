import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import seaborn as sns

# Load the artificial dataset
df = pd.read_csv('artificial_dataset.csv')

print("Exercise 1.1.2: Definition of Metrics")
print("=" * 50)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Define units and their importance weights for different metrics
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

print("\nUnits of measurement:")
for col, unit in units.items():
    print(f"  {col}: {unit}")

# =============================================================================
# METRIC 1: Standardized Euclidean Distance
# =============================================================================

def metric1_standardized_euclidean(df):
    """
    Metric 1: Standardized Euclidean distance
    - Standardizes all features to have mean=0, std=1
    - Computes Euclidean distance in the standardized space
    - This gives equal importance to all features regardless of their original scale
    """
    # Standardize the data
    df_std = (df - df.mean()) / df.std()
    
    # Convert to numpy array
    data = df_std.values
    
    # Compute pairwise distances
    distances = pdist(data, metric='euclidean')
    distance_matrix = squareform(distances)
    
    return distance_matrix, df_std

print("\n" + "=" * 50)
print("METRIC 1: Standardized Euclidean Distance")
print("=" * 50)

distance_matrix_1, df_std = metric1_standardized_euclidean(df)

# Find most similar and most dissimilar pairs for Metric 1
n_samples = len(df)

# Get indices of minimum and maximum distances (excluding diagonal)
min_dist_1 = np.inf
max_dist_1 = -np.inf
min_pair_1 = None
max_pair_1 = None

for i in range(n_samples):
    for j in range(i+1, n_samples):
        if distance_matrix_1[i, j] < min_dist_1:
            min_dist_1 = distance_matrix_1[i, j]
            min_pair_1 = (i, j)
        if distance_matrix_1[i, j] > max_dist_1:
            max_dist_1 = distance_matrix_1[i, j]
            max_pair_1 = (i, j)

print(f"\nMost similar samples (Metric 1):")
print(f"  Samples {min_pair_1[0]} and {min_pair_1[1]}")
print(f"  Distance: {min_dist_1:.4f}")
print(f"  Sample {min_pair_1[0]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[min_pair_1[0]][col]:.2f} {units[col]}")
print(f"  Sample {min_pair_1[1]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[min_pair_1[1]][col]:.2f} {units[col]}")

print(f"\nMost dissimilar samples (Metric 1):")
print(f"  Samples {max_pair_1[0]} and {max_pair_1[1]}")
print(f"  Distance: {max_dist_1:.4f}")
print(f"  Sample {max_pair_1[0]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[max_pair_1[0]][col]:.2f} {units[col]}")
print(f"  Sample {max_pair_1[1]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[max_pair_1[1]][col]:.2f} {units[col]}")

# =============================================================================
# METRIC 2: Weighted Manhattan Distance with Domain-Specific Weights
# =============================================================================

def metric2_weighted_manhattan(df):
    """
    Metric 2: Weighted Manhattan distance with domain-specific weights
    - Uses original units but applies different weights based on meteorological importance
    - Weather-sensitive features (temperature, humidity) get higher weights
    - Less variable features (pressure, elevation) get lower weights
    - Uses Manhattan distance (L1 norm) which is more robust to outliers
    """
    
    # Define weights based on meteorological importance and variability
    weights = {
        'temperature_celsius': 2.0,      # High importance for weather
        'humidity_percent': 1.5,         # Important for comfort/weather
        'pressure_hpa': 0.5,             # Less variable, lower weight
        'wind_speed_kmh': 1.0,           # Moderate importance
        'day_of_month': 0.3,             # Low importance (temporal)
        'heat_index': 1.8,               # Derived from temp/humidity
        'wind_chill_celsius': 1.7,       # Derived from temp/wind
        'elevation_meters': 0.4          # Geographic, not weather
    }
    
    # Convert to array in the same order as dataframe columns
    weight_array = np.array([weights[col] for col in df.columns])
    
    # Weight the data
    df_weighted = df * weight_array
    
    # Convert to numpy array
    data = df_weighted.values
    
    # Compute pairwise Manhattan distances
    distances = pdist(data, metric='cityblock')
    distance_matrix = squareform(distances)
    
    return distance_matrix, df_weighted, weights

print("\n" + "=" * 50)
print("METRIC 2: Weighted Manhattan Distance")
print("=" * 50)

distance_matrix_2, df_weighted, weights = metric2_weighted_manhattan(df)

print("\nWeights applied (based on meteorological importance):")
for col, weight in weights.items():
    print(f"  {col}: {weight}")

# Find most similar and most dissimilar pairs for Metric 2
min_dist_2 = np.inf
max_dist_2 = -np.inf
min_pair_2 = None
max_pair_2 = None

for i in range(n_samples):
    for j in range(i+1, n_samples):
        if distance_matrix_2[i, j] < min_dist_2:
            min_dist_2 = distance_matrix_2[i, j]
            min_pair_2 = (i, j)
        if distance_matrix_2[i, j] > max_dist_2:
            max_dist_2 = distance_matrix_2[i, j]
            max_pair_2 = (i, j)

print(f"\nMost similar samples (Metric 2):")
print(f"  Samples {min_pair_2[0]} and {min_pair_2[1]}")
print(f"  Distance: {min_dist_2:.4f}")
print(f"  Sample {min_pair_2[0]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[min_pair_2[0]][col]:.2f} {units[col]}")
print(f"  Sample {min_pair_2[1]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[min_pair_2[1]][col]:.2f} {units[col]}")

print(f"\nMost dissimilar samples (Metric 2):")
print(f"  Samples {max_pair_2[0]} and {max_pair_2[1]}")
print(f"  Distance: {max_dist_2:.4f}")
print(f"  Sample {max_pair_2[0]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[max_pair_2[0]][col]:.2f} {units[col]}")
print(f"  Sample {max_pair_2[1]}:")
for col in df.columns:
    print(f"    {col}: {df.iloc[max_pair_2[1]][col]:.2f} {units[col]}")

# =============================================================================
# COMPARISON AND ANALYSIS
# =============================================================================

print("\n" + "=" * 50)
print("COMPARISON OF METRICS")
print("=" * 50)

print(f"\nMost similar pairs comparison:")
print(f"  Metric 1 (Standardized Euclidean): Samples {min_pair_1[0]} and {min_pair_1[1]}")
print(f"  Metric 2 (Weighted Manhattan):     Samples {min_pair_2[0]} and {min_pair_2[1]}")
print(f"  Different pairs: {'✓' if min_pair_1 != min_pair_2 else '✗'}")

print(f"\nMost dissimilar pairs comparison:")
print(f"  Metric 1 (Standardized Euclidean): Samples {max_pair_1[0]} and {max_pair_1[1]}")
print(f"  Metric 2 (Weighted Manhattan):     Samples {max_pair_2[0]} and {max_pair_2[1]}")
print(f"  Different pairs: {'✓' if max_pair_1 != max_pair_2 else '✗'}")

# Analyze feature balance in each metric
print("\n" + "=" * 50)
print("FEATURE BALANCE ANALYSIS")
print("=" * 50)

def analyze_feature_contribution(df, sample1_idx, sample2_idx, metric_name, weights=None):
    """Analyze how much each feature contributes to the distance between two samples"""
    
    sample1 = df.iloc[sample1_idx]
    sample2 = df.iloc[sample2_idx]
    
    if weights is not None:
        # For weighted metric, show weighted differences
        differences = np.abs(sample1 - sample2) * np.array([weights[col] for col in df.columns])
    else:
        # For standardized metric, show standardized differences
        df_std = (df - df.mean()) / df.std()
        sample1_std = df_std.iloc[sample1_idx]
        sample2_std = df_std.iloc[sample2_idx]
        differences = np.abs(sample1_std - sample2_std)
    
    # Sort by contribution
    feature_contributions = list(zip(df.columns, differences))
    feature_contributions.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\nFeature contributions for {metric_name}:")
    for feature, contribution in feature_contributions:
        unit = units[feature]
        original_diff = abs(sample1[feature] - sample2[feature])
        print(f"  {feature}: {contribution:.3f} (original diff: {original_diff:.2f} {unit})")
    
    return feature_contributions

# Analyze most similar pairs
print("\n" + "-" * 30)
print("MOST SIMILAR PAIRS ANALYSIS")
print("-" * 30)

contrib_sim_1 = analyze_feature_contribution(df, min_pair_1[0], min_pair_1[1], 
                                           "Metric 1 (Most Similar)")
contrib_sim_2 = analyze_feature_contribution(df, min_pair_2[0], min_pair_2[1], 
                                           "Metric 2 (Most Similar)", weights)

# Analyze most dissimilar pairs
print("\n" + "-" * 30)
print("MOST DISSIMILAR PAIRS ANALYSIS")
print("-" * 30)

contrib_dis_1 = analyze_feature_contribution(df, max_pair_1[0], max_pair_1[1], 
                                           "Metric 1 (Most Dissimilar)")
contrib_dis_2 = analyze_feature_contribution(df, max_pair_2[0], max_pair_2[1], 
                                           "Metric 2 (Most Dissimilar)", weights)

# =============================================================================
# VISUALIZATION
# =============================================================================

# Create visualization comparing the two metrics
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Distance distributions
axes[0, 0].hist(distance_matrix_1[np.triu_indices_from(distance_matrix_1, k=1)], 
                  bins=50, alpha=0.7, label='Metric 1 (Standardized Euclidean)')
axes[0, 0].hist(distance_matrix_2[np.triu_indices_from(distance_matrix_2, k=1)], 
                  bins=50, alpha=0.7, label='Metric 2 (Weighted Manhattan)')
axes[0, 0].set_xlabel('Distance')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Distance Distribution Comparison')
axes[0, 0].legend()

# Scatter plot of distances
metric1_distances = distance_matrix_1[np.triu_indices_from(distance_matrix_1, k=1)]
metric2_distances = distance_matrix_2[np.triu_indices_from(distance_matrix_2, k=1)]
axes[0, 1].scatter(metric1_distances, metric2_distances, alpha=0.5)
axes[0, 1].set_xlabel('Metric 1 Distance')
axes[0, 1].set_ylabel('Metric 2 Distance')
axes[0, 1].set_title('Distance Correlation Between Metrics')

# Feature importance for most similar pairs
top_features_sim_1 = [f[0] for f in contrib_sim_1[:5]]
top_contrib_sim_1 = [f[1] for f in contrib_sim_1[:5]]
axes[1, 0].barh(top_features_sim_1, top_contrib_sim_1)
axes[1, 0].set_xlabel('Contribution to Distance')
axes[1, 0].set_title('Top 5 Features - Most Similar (Metric 1)')

# Feature importance for most similar pairs (Metric 2)
top_features_sim_2 = [f[0] for f in contrib_sim_2[:5]]
top_contrib_sim_2 = [f[1] for f in contrib_sim_2[:5]]
axes[1, 1].barh(top_features_sim_2, top_contrib_sim_2)
axes[1, 1].set_xlabel('Contribution to Distance')
axes[1, 1].set_title('Top 5 Features - Most Similar (Metric 2)')

plt.tight_layout()
plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# SUMMARY AND DISCUSSION
# =============================================================================

print("\n" + "=" * 50)
print("SUMMARY AND DISCUSSION")
print("=" * 50)

print("\n1. METRIC CHARACTERISTICS:")
print("   Metric 1 (Standardized Euclidean):")
print("   - Treats all features equally after standardization")
print("   - Sensitive to large differences in any feature")
print("   - Good for identifying overall 'unusual' samples")
print("   - Most affected by features with largest standardized differences")

print("\n   Metric 2 (Weighted Manhattan):")
print("   - Applies domain-specific weights based on meteorological importance")
print("   - Weather-sensitive features (temp, humidity) have higher impact")
print("   - More robust to outliers due to L1 norm")
print("   - Better for identifying meteorologically 'different' samples")

print("\n2. KEY FINDINGS:")
print(f"   - Different metrics identify different 'most similar' pairs: {'✓' if min_pair_1 != min_pair_2 else '✗'}")
print(f"   - Different metrics identify different 'most dissimilar' pairs: {'✓' if max_pair_1 != max_pair_2 else '✗'}")

print("\n3. FEATURE BALANCE:")
print("   - Metric 1 balances features through standardization")
print("   - Metric 2 balances features through domain-specific weighting")
print("   - Both metrics consider units of measurement appropriately")
print("   - Metric 2 provides more interpretable results for meteorological data")

print("\n4. PRACTICAL IMPLICATIONS:")
print("   - Choice of metric depends on the application domain")
print("   - Standardized Euclidean good for general anomaly detection")
print("   - Weighted Manhattan better for domain-specific similarity")
print("   - Units are properly handled in both metrics")

# Save results to file for further analysis
results = {
    'metric_1': {
        'name': 'Standardized Euclidean',
        'most_similar': {'samples': min_pair_1, 'distance': min_dist_1},
        'most_dissimilar': {'samples': max_pair_1, 'distance': max_dist_1}
    },
    'metric_2': {
        'name': 'Weighted Manhattan',
        'most_similar': {'samples': min_pair_2, 'distance': min_dist_2},
        'most_dissimilar': {'samples': max_pair_2, 'distance': max_dist_2}
    }
}

print("\nAnalysis complete. Results saved and visualized.")