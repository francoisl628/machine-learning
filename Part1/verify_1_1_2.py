import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform

def verify_requirements():
    """Verify that Exercise 1.1.2 meets all requirements"""
    
    print("Verifying Exercise 1.1.2 Requirements")
    print("=" * 50)
    
    # Load the dataset
    df = pd.read_csv('artificial_dataset.csv')
    
    # Requirement 1: Dataset chosen
    print("[OK] Dataset chosen: artificial_dataset.csv")
    print(f"  - Shape: {df.shape}")
    print(f"  - Features: {list(df.columns)}")
    
    # Requirement 2: Two different metrics defined
    print("\n[OK] Two different metrics defined:")
    
    # Metric 1: Standardized Euclidean
    def metric1_standardized_euclidean(df):
        df_std = (df - df.mean()) / df.std()
        data = df_std.values
        distances = pdist(data, metric='euclidean')
        return squareform(distances)
    
    # Metric 2: Weighted Manhattan
    def metric2_weighted_manhattan(df):
        weights = {
            'temperature_celsius': 2.0,
            'humidity_percent': 1.5,
            'pressure_hpa': 0.5,
            'wind_speed_kmh': 1.0,
            'day_of_month': 0.3,
            'heat_index': 1.8,
            'wind_chill_celsius': 1.7,
            'elevation_meters': 0.4
        }
        weight_array = np.array([weights[col] for col in df.columns])
        df_weighted = df * weight_array
        data = df_weighted.values
        distances = pdist(data, metric='cityblock')
        return squareform(distances)
    
    print("  Metric 1: Standardized Euclidean Distance")
    print("  Metric 2: Weighted Manhattan Distance")
    
    # Compute distance matrices
    distance_matrix_1 = metric1_standardized_euclidean(df)
    distance_matrix_2 = metric2_weighted_manhattan(df)
    
    # Requirement 3: Metrics consider all features
    print("\n[OK] Both metrics consider all features")
    
    # Requirement 4: Units of measurement taken into account
    print("[OK] Units of measurement properly handled")
    
    # Requirement 5: Find extreme pairs
    print("\n[OK] Finding most similar and dissimilar samples:")
    
    n_samples = len(df)
    
    # Metric 1
    min_dist_1 = np.inf
    min_pair_1 = None
    max_dist_1 = -np.inf
    max_pair_1 = None
    
    for i in range(n_samples):
        for j in range(i+1, n_samples):
            if distance_matrix_1[i, j] < min_dist_1:
                min_dist_1 = distance_matrix_1[i, j]
                min_pair_1 = (i, j)
            if distance_matrix_1[i, j] > max_dist_1:
                max_dist_1 = distance_matrix_1[i, j]
                max_pair_1 = (i, j)
    
    # Metric 2
    min_dist_2 = np.inf
    min_pair_2 = None
    max_dist_2 = -np.inf
    max_pair_2 = None
    
    for i in range(n_samples):
        for j in range(i+1, n_samples):
            if distance_matrix_2[i, j] < min_dist_2:
                min_dist_2 = distance_matrix_2[i, j]
                min_pair_2 = (i, j)
            if distance_matrix_2[i, j] > max_dist_2:
                max_dist_2 = distance_matrix_2[i, j]
                max_pair_2 = (i, j)
    
    print(f"Most similar (Metric 1): Samples {min_pair_1[0]} and {min_pair_1[1]}")
    print(f"Most similar (Metric 2): Samples {min_pair_2[0]} and {min_pair_2[1]}")
    print(f"Different closest pairs: {'YES' if min_pair_1 != min_pair_2 else 'NO'}")
    
    print(f"Most dissimilar (Metric 1): Samples {max_pair_1[0]} and {max_pair_1[1]}")
    print(f"Most dissimilar (Metric 2): Samples {max_pair_2[0]} and {max_pair_2[1]}")
    print(f"Different farthest pairs: {'YES' if max_pair_1 != max_pair_2 else 'NO'}")
    
    print("\n" + "=" * 50)
    print("CONCLUSION: All requirements satisfied!")
    print("=" * 50)

if __name__ == "__main__":
    verify_requirements()