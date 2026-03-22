import pandas as pd
from sklearn.datasets import make_blobs

# Generate synthetic 4D data for clustering
# 4 features, 5 centers (clusters), 300 samples
X, y = make_blobs(n_samples=300, n_features=4, centers=5, cluster_std=1.0, random_state=42)

# Create a DataFrame
df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4'])

# Ensure directory exists
import os
base_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(base_dir, 'data/clustering/customers.csv')
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Save to CSV
df.to_csv(output_path, index=False)

print(f"Generated clustering data at {output_path}")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
