"""
Exercise 1.1.3: Law of Large Numbers
Demonstrates the law of large numbers with a 2D random variable representing
wind speed and temperature measurements with proper units.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

# Define the 2D random variable Z = (X, Y)
# X: Wind Speed (km/h) - Normally distributed
# Y: Temperature (°C) - Correlated with wind speed, also normally distributed

# Parameters for the bivariate normal distribution
mean_x = 15.0  # Mean wind speed: 15 km/h
mean_y = 20.0  # Mean temperature: 20°C
std_x = 5.0    # Standard deviation wind speed: 5 km/h
std_y = 8.0    # Standard deviation temperature: 8°C
correlation = -0.6  # Negative correlation: higher wind often means lower temperature

# Create covariance matrix
covariance = correlation * std_x * std_y
cov_matrix = np.array([[std_x**2, covariance], 
                      [covariance, std_y**2]])

print("=== Exercise 1.1.3: Law of Large Numbers ===")
print("\n1) 2D Random Variable Definition:")
print(f"Z = (X, Y) where:")
print(f"   X: Wind Speed ~ N({mean_x}, {std_x}²) km/h")
print(f"   Y: Temperature ~ N({mean_y}, {std_y}²) °C")
print(f"   Correlation: {correlation}")

# Expected value (theoretical mean)
expected_value = np.array([mean_x, mean_y])
print(f"\nExpected Value E[Z] = {expected_value}")
print(f"E[X] = {expected_value[0]} km/h")
print(f"E[Y] = {expected_value[1]} °C")

# Function to generate samples
def generate_samples(n):
    """Generate n samples from the bivariate normal distribution"""
    return np.random.multivariate_normal(expected_value, cov_matrix, n)

# 2) Sample points and plot them
n_samples = 1000
samples = generate_samples(n_samples)

plt.figure(figsize=(12, 5))

# Plot 1: Scatter plot of samples
plt.subplot(1, 2, 1)
plt.scatter(samples[:, 0], samples[:, 1], alpha=0.6, s=20)
plt.axvline(x=mean_x, color='red', linestyle='--', alpha=0.7, label=f'E[X] = {mean_x} km/h')
plt.axhline(y=mean_y, color='red', linestyle='--', alpha=0.7, label=f'E[Y] = {mean_y} °C')
plt.xlabel('Wind Speed (km/h)')
plt.ylabel('Temperature (°C)')
plt.title(f'2D Random Variable Z = (X, Y)\n{n_samples} Samples')
plt.grid(True, alpha=0.3)
plt.legend()
plt.axis('equal')

# Plot 2: Empirical averages convergence
plt.subplot(1, 2, 2)

# Function to compute Euclidean distance between empirical average and expected value
def compute_distance_to_expected(empirical_avg):
    return np.linalg.norm(empirical_avg - expected_value)

# Test different sample sizes
sample_sizes = np.logspace(1, 3, 50).astype(int)  # From 10 to 1000
distances = []
empirical_averages = []

for n in sample_sizes:
    current_samples = samples[:n]  # Use first n samples
    empirical_avg = np.mean(current_samples, axis=0)
    empirical_averages.append(empirical_avg)
    distance = compute_distance_to_expected(empirical_avg)
    distances.append(distance)

plt.plot(sample_sizes, distances, 'b-', linewidth=2, label='Distance to Expected Value')
plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Zero Distance (Convergence)')
plt.xlabel('Number of Samples (n)')
plt.ylabel('Euclidean Distance to E[Z]')
plt.title('Law of Large Numbers: Convergence of Empirical Average')
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig('law_of_large_numbers.png', dpi=300, bbox_inches='tight')
plt.show()

# 3) Detailed convergence analysis
print(f"\n3) Convergence Analysis:")
print(f"Sample sizes tested: {len(sample_sizes)} values from {sample_sizes[0]} to {sample_sizes[-1]}")
print(f"Final distance at n={sample_sizes[-1]}: {distances[-1]:.6f}")
print(f"Distance reduction: {((distances[0] - distances[-1]) / distances[0] * 100):.1f}%")

# Show some specific convergence points
key_points = [10, 50, 100, 500, 1000]
print(f"\nConvergence at key sample sizes:")
for point in key_points:
    if point <= n_samples:
        idx = np.argmin(np.abs(sample_sizes - point))
        emp_avg = empirical_averages[idx]
        print(f"n={point:4d}: Distance={distances[idx]:.6f}, Empirical Avg=({emp_avg[0]:.2f}, {emp_avg[1]:.2f})")

# Additional visualization: Evolution of empirical averages
plt.figure(figsize=(12, 8))

# Plot 1: Evolution of X component
plt.subplot(2, 2, 1)
x_averages = [avg[0] for avg in empirical_averages]
plt.plot(sample_sizes, x_averages, 'b-', linewidth=2, label='Empirical Average X')
plt.axhline(y=mean_x, color='red', linestyle='--', alpha=0.7, label=f'Theoretical E[X] = {mean_x}')
plt.xlabel('Number of Samples (n)')
plt.ylabel('Empirical Average X (km/h)')
plt.title('Convergence of Wind Speed Average')
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.legend()

# Plot 2: Evolution of Y component
plt.subplot(2, 2, 2)
y_averages = [avg[1] for avg in empirical_averages]
plt.plot(sample_sizes, y_averages, 'g-', linewidth=2, label='Empirical Average Y')
plt.axhline(y=mean_y, color='red', linestyle='--', alpha=0.7, label=f'Theoretical E[Y] = {mean_y}')
plt.xlabel('Number of Samples (n)')
plt.ylabel('Empirical Average Y (°C)')
plt.title('Convergence of Temperature Average')
plt.xscale('log')
plt.grid(True, alpha=0.3)
plt.legend()

# Plot 3: 2D path of empirical averages
plt.subplot(2, 2, 3)
plt.plot(x_averages, y_averages, 'purple', linewidth=2, alpha=0.7, label='Empirical Average Path')
plt.scatter([x_averages[0]], [y_averages[0]], color='blue', s=100, label=f'Start (n={sample_sizes[0]})')
plt.scatter([x_averages[-1]], [y_averages[-1]], color='green', s=100, label=f'End (n={sample_sizes[-1]})')
plt.scatter([mean_x], [mean_y], color='red', s=200, marker='*', label='Expected Value')
plt.xlabel('Empirical Average X (km/h)')
plt.ylabel('Empirical Average Y (°C)')
plt.title('2D Path of Empirical Averages')
plt.grid(True, alpha=0.3)
plt.legend()

# Plot 4: Distribution of final empirical average
plt.subplot(2, 2, 4)
# Run multiple experiments to show distribution
n_experiments = 100
final_averages = []
for _ in range(n_experiments):
    exp_samples = generate_samples(1000)
    final_avg = np.mean(exp_samples, axis=0)
    final_averages.append(final_avg)

final_averages = np.array(final_averages)
plt.scatter(final_averages[:, 0], final_averages[:, 1], alpha=0.6, s=20)
plt.scatter([mean_x], [mean_y], color='red', s=200, marker='*', label='Expected Value')
plt.xlabel('Final Average X (km/h)')
plt.ylabel('Final Average Y (°C)')
plt.title(f'Distribution of Final Averages\n({n_experiments} experiments, n=1000 each)')
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig('law_of_large_numbers_detailed.png', dpi=300, bbox_inches='tight')
plt.show()

# Statistical verification
print(f"\n4) Statistical Verification:")
print(f"Expected Value: ({mean_x:.2f}, {mean_y:.2f})")
print(f"Empirical Average (n=1000): ({np.mean(samples, axis=0)[0]:.4f}, {np.mean(samples, axis=0)[1]:.4f})")
print(f"Difference: ({abs(np.mean(samples, axis=0)[0] - mean_x):.4f}, {abs(np.mean(samples, axis=0)[1] - mean_y):.4f})")

# Confidence intervals for the mean
from scipy.stats import t
n = len(samples)
degrees_freedom = n - 1
confidence_level = 0.95
alpha = 1 - confidence_level

# For X component
x_mean = np.mean(samples[:, 0])
x_std = np.std(samples[:, 0], ddof=1)
x_margin_error = t.ppf(1 - alpha/2, degrees_freedom) * (x_std / np.sqrt(n))
x_ci_lower = x_mean - x_margin_error
x_ci_upper = x_mean + x_margin_error

# For Y component
y_mean = np.mean(samples[:, 1])
y_std = np.std(samples[:, 1], ddof=1)
y_margin_error = t.ppf(1 - alpha/2, degrees_freedom) * (y_std / np.sqrt(n))
y_ci_lower = y_mean - y_margin_error
y_ci_upper = y_mean + y_margin_error

print(f"\n5) 95% Confidence Intervals:")
print(f"X (Wind Speed): [{x_ci_lower:.4f}, {x_ci_upper:.4f}] km/h")
print(f"Y (Temperature): [{y_ci_lower:.4f}, {y_ci_upper:.4f}] °C")
print(f"Expected values within CI: X={x_ci_lower <= mean_x <= x_ci_upper}, Y={y_ci_lower <= mean_y <= y_ci_upper}")

print(f"\n=== Exercise 1.1.3 Complete ===")
print("The law of large numbers is clearly demonstrated:")
print("- Empirical averages converge to expected values as n increases")
print("- Distance to expected value decreases with more samples")
print("- Both components (wind speed and temperature) show convergence")