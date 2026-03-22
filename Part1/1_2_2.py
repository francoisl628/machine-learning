#!/usr/bin/env python3
"""
Exercise 1.2.2: Windfarm Electricity Production Regression

This script implements regression models to predict electricity production
from windfarm sensor data. The objective is to achieve R² score > 0.85.

Models implemented:
- Ridge Regression
- Lasso Regression  
- MLPRegressor (Neural Network)
- SVR (Support Vector Regression)
- AdaBoostRegressor

Author: ML Project
Date: 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
import joblib
import warnings
import os

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def load_or_generate_data():
    """Load data from files or generate synthetic windfarm data"""
    try:
        # Try to load existing data
        X_train = np.load('data/regression/X_train.npy')
        X_test = np.load('data/regression/X_test.npy')
        y_train = np.load('data/regression/y_train.npy')
        y_test = np.load('data/regression/y_test.npy')
        
        print("✓ Loaded existing data files", flush=True)
        print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features", flush=True)
        print(f"Test set: {X_test.shape[0]} samples", flush=True)
        
    except FileNotFoundError:
        print("⚠ Data files not found. Generating synthetic windfarm data...", flush=True)
        
        # Generate synthetic windfarm data
        n_samples = 1000
        n_features = 8
        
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
        np.save('data/regression/X_train.npy', X_train)
        np.save('data/regression/X_test.npy', X_test)
        np.save('data/regression/y_train.npy', y_train)
        np.save('data/regression/y_test.npy', y_test)
        
        print(f"✓ Generated synthetic data: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples", flush=True)
        print(f"✓ Features: wind_speed, temperature, humidity, pressure, wind_direction, air_density, turbulence, altitude", flush=True)
        print(f"✓ Target: electricity production (MW)", flush=True)
    
    return X_train, X_test, y_train, y_test

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple regression models with hyperparameter optimization"""
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Features standardized using StandardScaler", flush=True)
    
    # Define models and their hyperparameter grids
    models = {
        'Ridge': {
            'model': Ridge(),
            'params': {
                'alpha': [0.01, 0.1, 1, 10, 100],
                'fit_intercept': [True, False]
            }
        },
        'Lasso': {
            'model': Lasso(),
            'params': {
                'alpha': [0.001, 0.01, 0.1, 1, 10],
                'fit_intercept': [True, False],
                'max_iter': [1000, 2000]
            }
        },
        'MLPRegressor': {
            'model': MLPRegressor(random_state=42),
            'params': {
                'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate_init': [0.001, 0.01]
            }
        },
        'SVR': {
            'model': SVR(),
            'params': {
                'kernel': ['linear', 'rbf'],
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto']
            }
        },
        'AdaBoostRegressor': {
            'model': AdaBoostRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 1.0],
                'loss': ['linear', 'square', 'exponential']
            }
        }
    }
    
    results = []
    best_models = {}
    
    print(f"\nTraining {len(models)} regression models with hyperparameter optimization...", flush=True)
    print("=" * 60, flush=True)
    
    for name, model_info in models.items():
        print(f"\nTraining {name}...", flush=True)
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            model_info['model'], 
            model_info['params'], 
            cv=5, 
            scoring='r2',
            n_jobs=-1
        )
        
        # Fit the model
        grid_search.fit(X_train_scaled, y_train)
        
        # Get best model
        best_model = grid_search.best_estimator_
        best_models[name] = best_model
        
        # Make predictions
        y_train_pred = best_model.predict(X_train_scaled)
        y_test_pred = best_model.predict(X_test_scaled)
        
        # Calculate metrics
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Store results
        results.append({
            'Model': name,
            'Best_Params': grid_search.best_params_,
            'CV_Score': grid_search.best_score_,
            'Train_R2': train_r2,
            'Test_R2': test_r2,
            'Train_RMSE': train_rmse,
            'Test_RMSE': test_rmse,
            'Train_MAE': train_mae,
            'Test_MAE': test_mae
        })
        
        print(f"✓ {name} completed", flush=True)
        print(f"  Best CV R²: {grid_search.best_score_:.4f}", flush=True)
        print(f"  Test R²: {test_r2:.4f}", flush=True)
        print(f"  Best params: {grid_search.best_params_}", flush=True)
    
    print("\n" + "=" * 60, flush=True)
    print("All models trained successfully!", flush=True)
    
    return results, best_models, scaler

def visualize_results(results, best_models, X_train, X_test, y_train, y_test, scaler):
    """Visualize model comparison results"""
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Test_R2', ascending=False)
    
    print("\nModel Performance Comparison:", flush=True)
    print("=" * 80, flush=True)
    print(results_df[['Model', 'Test_R2', 'Test_RMSE', 'Test_MAE']].to_string(index=False), flush=True)
    
    # Check objective achievement
    best_model_name = results_df.iloc[0]['Model']
    best_r2 = results_df.iloc[0]['Test_R2']
    
    print(f"\n🏆 Best Model: {best_model_name}", flush=True)
    print(f"📊 Best Test R² Score: {best_r2:.4f}", flush=True)
    print(f"🎯 Objective (> 0.85): {'✓ ACHIEVED' if best_r2 > 0.85 else '✗ NOT ACHIEVED'}", flush=True)
    
    if best_r2 > 0.85:
        print(f"🎉 Objective exceeded by {best_r2 - 0.85:.4f} points!", flush=True)
    else:
        print(f"⚠️  Need improvement of {0.85 - best_r2:.4f} points", flush=True)
    
    # Visualize model comparison
    plt.figure(figsize=(15, 10))
    
    # R² Score comparison
    plt.subplot(2, 2, 1)
    plt.bar(results_df['Model'], results_df['Test_R2'], color='skyblue', alpha=0.7)
    plt.title('Test R² Score by Model')
    plt.ylabel('R² Score')
    plt.xticks(rotation=45)
    plt.axhline(y=0.85, color='red', linestyle='--', label='Target (0.85)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # RMSE comparison
    plt.subplot(2, 2, 2)
    plt.bar(results_df['Model'], results_df['Test_RMSE'], color='lightcoral', alpha=0.7)
    plt.title('Test RMSE by Model')
    plt.ylabel('RMSE')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # MAE comparison
    plt.subplot(2, 2, 3)
    plt.bar(results_df['Model'], results_df['Test_MAE'], color='lightgreen', alpha=0.7)
    plt.title('Test MAE by Model')
    plt.ylabel('MAE')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # CV Score vs Test R²
    plt.subplot(2, 2, 4)
    plt.scatter(results_df['CV_Score'], results_df['Test_R2'], s=100, alpha=0.7)
    for i, model in enumerate(results_df['Model']):
        plt.annotate(model, (results_df['CV_Score'].iloc[i], results_df['Test_R2'].iloc[i]), 
                   xytext=(5, 5), textcoords='offset points')
    plt.xlabel('CV Score')
    plt.ylabel('Test R²')
    plt.title('CV Score vs Test R²')
    plt.plot([0, 1], [0, 1], 'r--', alpha=0.5)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('regression_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Detailed analysis of best model
    best_model = best_models[best_model_name]
    
    print(f"\nDetailed Analysis of {best_model_name}:", flush=True)
    print("=" * 50, flush=True)
    print(f"Best Parameters: {best_model.get_params()}", flush=True)
    
    # Make predictions with best model
    X_test_scaled = scaler.transform(X_test)
    y_test_pred = best_model.predict(X_test_scaled)
    
    # Residual analysis
    residuals = y_test - y_test_pred
    
    print(f"\nResidual Analysis:", flush=True)
    print(f"Mean residual: {np.mean(residuals):.4f}", flush=True)
    print(f"Std of residuals: {np.std(residuals):.4f}", flush=True)
    print(f"Max absolute residual: {np.max(np.abs(residuals)):.4f}", flush=True)
    
    # Plot predictions vs actual values
    plt.figure(figsize=(12, 5))
    
    # Predictions vs Actual
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_test_pred, alpha=0.6, s=30)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Electricity Production (MW)')
    plt.ylabel('Predicted Electricity Production (MW)')
    plt.title(f'{best_model_name}: Predicted vs Actual (R² = {best_r2:.4f})')
    plt.grid(True, alpha=0.3)
    
    # Residuals plot
    plt.subplot(1, 2, 2)
    plt.scatter(y_test_pred, residuals, alpha=0.6, s=30)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Electricity Production (MW)')
    plt.ylabel('Residuals (MW)')
    plt.title(f'{best_model_name}: Residual Plot')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('best_model_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results_df, best_model_name, best_r2

def save_results(results_df, best_models, best_model_name, best_r2, scaler):
    """Save results, best model, and scaler"""
    
    # Save results
    results_df.to_csv('regression_results.csv', index=False)
    print("✓ Results saved to regression_results.csv", flush=True)
    
    # Save best model and scaler
    best_model = best_models[best_model_name]
    joblib.dump(best_model, 'best_regression_model.pkl')
    joblib.dump(scaler, 'regression_scaler.pkl')
    print(f"✓ Best model ({best_model_name}) saved to best_regression_model.pkl", flush=True)
    print("✓ Scaler saved to regression_scaler.pkl", flush=True)
    
    return best_model_name, best_r2

def main():
    """Main execution function"""
    
    print("Exercise 1.2.2: Windfarm Electricity Production Regression", flush=True)
    print("=" * 60, flush=True)
    print("Objective: Achieve R² score > 0.85 on test set", flush=True)
    print("Models: Ridge, Lasso, MLPRegressor, SVR, AdaBoostRegressor", flush=True)
    print("=" * 60, flush=True)
    
    # Load data
    X_train, X_test, y_train, y_test = load_or_generate_data()
    
    # Train models
    results, best_models, scaler = train_models(X_train, X_test, y_train, y_test)
    
    # Visualize results
    results_df, best_model_name, best_r2 = visualize_results(
        results, best_models, X_train, X_test, y_train, y_test, scaler
    )
    
    # Save results
    saved_model_name, saved_best_r2 = save_results(
        results_df, best_models, best_model_name, best_r2, scaler
    )
    
    # Final summary
    print(f"\n🎯 Final Objective Status: {'ACHIEVED' if saved_best_r2 > 0.85 else 'NOT ACHIEVED'}", flush=True)
    print(f"📊 Best R² Score: {saved_best_r2:.4f}", flush=True)
    print(f"🏆 Best Model: {saved_model_name}", flush=True)
    
    return results_df, best_models, scaler

if __name__ == "__main__":
    main()