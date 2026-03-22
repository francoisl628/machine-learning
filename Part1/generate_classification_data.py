import numpy as np
import os

def generate_data():
    print("Generating synthetic basketball data for classification...")
    
    # Create directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data/classification')
    os.makedirs(data_dir, exist_ok=True)
    
    # Create synthetic basketball data
    np.random.seed(42)
    n_features = 10
    n_train = 800
    n_test = 200
    
    # Generate synthetic features (half-time statistics)
    X_train = np.random.randn(n_train, n_features) * 10 + 50
    X_test = np.random.randn(n_test, n_features) * 10 + 50
    
    # Create target with some pattern related to features
    # Higher values in first few features favor home team
    train_scores = X_train[:, :3].sum(axis=1) - X_train[:, 3:6].sum(axis=1)
    test_scores = X_test[:, :3].sum(axis=1) - X_test[:, 3:6].sum(axis=1)
    
    y_train = np.where(train_scores > 0, 1, -1)
    y_test = np.where(test_scores > 0, 1, -1)
    
    # Save data
    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)
    
    print(f"✓ Generated synthetic data: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples")
    print(f"✓ Saved to {data_dir}")

if __name__ == "__main__":
    generate_data()
