import numpy as np
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.preprocessing import StandardScaler

# Generate synthetic data
# Scenario: Data lies on a non-linear manifold (like moons) embedded in 6D space
# This makes PCA struggle while t-SNE or Isomap should work well.

# 1. Generate 2D Moons (separable by non-linear methods)
n_samples = 800
X_2d, y = make_moons(n_samples=n_samples, noise=0.1, random_state=42)

# 2. Embed in 6D space
# We'll create a 6D matrix and place the 2D data in it, rotated/mixed
rng = np.random.RandomState(42)
transformation_matrix = rng.randn(2, 6)
X_6d = np.dot(X_2d, transformation_matrix)

# 3. Add some noise to the other dimensions
noise = rng.normal(0, 0.1, size=(n_samples, 6))
X_6d += noise

# 4. Save
import os
base_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(base_dir, 'data/dimensionality_reduction/')
os.makedirs(output_dir, exist_ok=True)

np.save(f'{output_dir}data.npy', X_6d)
np.save(f'{output_dir}labels.npy', y)

print(f"Generated data at {output_dir}")
print(f"Data shape: {X_6d.shape}")
print(f"Labels shape: {y.shape}")
print(f"Class distribution: {np.bincount(y)}")
