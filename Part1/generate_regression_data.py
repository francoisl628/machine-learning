import numpy as np
import os
from sklearn.model_selection import train_test_split

def generate_data():
    print("Generating synthetic windfarm data for regression...")
    
    # Create directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data/regression')
    os.makedirs(data_dir, exist_ok=True)
    
    # Generate synthetic windfarm data
    np.random.seed(42)
    n_samples = 1000
    
    # Generate sensor data
    wind_speed = np.random.normal(15, 5, n_samples)  # m/s
    temperature = np.random.normal(20, 10, n_samples)  # °C
    humidity = np.random.normal(60, 20, n_samples)  # %
    pressure = np.random.normal(1013, 50, n_samples)  # hPa
    wind_direction = np.random.uniform(0, 360, n_samples)  # degrees
    air_density = np.random.normal(1.2, 0.1, n_samples)  # kg/m³
    turbulence = np.random.normal(0.1, 0.05, n_samples)  # turbulence intensity
    altitude = np.random.normal(100, 50, n_samples)  # meters
    
    # Create feature matrix
    X = np.column_stack([
        wind_speed, temperature, humidity, pressure, 
        wind_direction, air_density, turbulence, altitude
    ])
    
    # Generate electricity production (target) based on physics-inspired formula
    # Power = 0.5 * air_density * area * wind_speed³ * efficiency
    efficiency = 0.4 - 0.01 * np.abs(temperature - 25) / 10  # Efficiency decreases with temperature deviation
    efficiency -= 0.02 * turbulence  # Turbulence reduces efficiency
    
    # Power calculation with some noise
    power = 0.5 * air_density * 5000 * np.clip(wind_speed, 0, 25)**3 * efficiency
    power += np.random.normal(0, power * 0.1, n_samples)  # Add 10% noise
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, power, test_size=0.2, random_state=42
    )
    
    # Save generated data
    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)
    
    print(f"✓ Generated synthetic data: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples")
    print(f"✓ Saved to {data_dir}")

if __name__ == "__main__":
    generate_data()
