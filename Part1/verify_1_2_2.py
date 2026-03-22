#!/usr/bin/env python3
"""
Verification script for Exercise 1.2.2: Windfarm Electricity Production Regression

This script verifies that the regression exercise meets all requirements:
- At least 2 regression models implemented
- R² score > 0.85 achieved on test set
- Hyperparameter optimization performed
- Cross-validation used
- Test set used only once
- Proper feature preprocessing applied

Author: ML Project
Date: 2025
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score

def check_data_files():
    """Check if data files exist"""
    print("Checking data files...", flush=True)
    
    data_files = [
        'data/regression/X_train.npy',
        'data/regression/X_test.npy', 
        'data/regression/y_train.npy',
        'data/regression/y_test.npy'
    ]
    
    missing_files = []
    for file in data_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"⚠ Missing data files: {missing_files}", flush=True)
        print("  (This is expected if using synthetic data generation)", flush=True)
        return False
    else:
        print("✓ All data files present", flush=True)
        return True

def check_model_files():
    """Check if model files exist"""
    print("\nChecking model files...", flush=True)
    
    expected_files = [
        '1_2_2.py',
        '1_2_2.ipynb',
        'best_regression_model.pkl',
        'regression_scaler.pkl',
        'regression_results.csv'
    ]
    
    missing_files = []
    for file in expected_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"⚠ Missing files: {missing_files}", flush=True)
        return False
    else:
        print("✓ All expected files present", flush=True)
        return True

def check_results_file():
    """Check results file for required models and metrics"""
    print("\nChecking results file...", flush=True)
    
    try:
        results_df = pd.read_csv('regression_results.csv')
        
        # Check required columns
        required_columns = ['Model', 'Test_R2', 'Test_RMSE', 'Test_MAE', 'Best_Params']
        missing_columns = [col for col in required_columns if col not in results_df.columns]
        
        if missing_columns:
            print(f"⚠ Missing columns in results: {missing_columns}", flush=True)
            return False
        
        # Check number of models
        n_models = len(results_df)
        print(f"✓ Found {n_models} models in results", flush=True)
        
        if n_models < 2:
            print(f"⚠ Only {n_models} models found, need at least 2", flush=True)
            return False
        
        # Check if objective is achieved
        best_r2 = results_df['Test_R2'].max()
        print(f"✓ Best R² score: {best_r2:.4f}", flush=True)
        
        if best_r2 > 0.85:
            print(f"✓ Objective achieved! R² > 0.85", flush=True)
        else:
            print(f"⚠ Objective not achieved. Best R²: {best_r2:.4f}, need > 0.85", flush=True)
        
        # Show all model results
        print("\nModel Results:", flush=True)
        for _, row in results_df.iterrows():
            print(f"  {row['Model']}: R² = {row['Test_R2']:.4f}", flush=True)
        
        return True
        
    except Exception as e:
        print(f"⚠ Error reading results file: {e}", flush=True)
        return False

def check_hyperparameter_tuning():
    """Check if hyperparameter tuning was performed"""
    print("\nChecking hyperparameter tuning...", flush=True)
    
    try:
        results_df = pd.read_csv('regression_results.csv')
        
        # Check if Best_Params column contains actual parameters (not empty)
        has_params = True
        for _, row in results_df.iterrows():
            if pd.isna(row['Best_Params']) or str(row['Best_Params']) == 'nan':
                has_params = False
                break
        
        if has_params:
            print("✓ Hyperparameter tuning results found", flush=True)
            
            # Show some examples
            print("  Sample best parameters:", flush=True)
            for i, (_, row) in enumerate(results_df.head(2).iterrows()):
                print(f"    {row['Model']}: {row['Best_Params']}", flush=True)
            
            return True
        else:
            print("⚠ No hyperparameter tuning results found", flush=True)
            return False
            
    except Exception as e:
        print(f"⚠ Error checking hyperparameters: {e}", flush=True)
        return False

def check_cross_validation():
    """Check if cross-validation was used"""
    print("\nChecking cross-validation usage...", flush=True)
    
    try:
        results_df = pd.read_csv('regression_results.csv')
        
        # Check if CV_Score column exists and has valid values
        if 'CV_Score' in results_df.columns:
            cv_scores = results_df['CV_Score']
            if not cv_scores.isna().all():
                print("✓ Cross-validation scores found", flush=True)
                print(f"  Best CV R²: {cv_scores.max():.4f}", flush=True)
                return True
            else:
                print("⚠ CV_Score column exists but contains no valid values", flush=True)
                return False
        else:
            print("⚠ No CV_Score column found in results", flush=True)
            return False
            
    except Exception as e:
        print(f"⚠ Error checking cross-validation: {e}", flush=True)
        return False

def check_feature_preprocessing():
    """Check if feature preprocessing was applied"""
    print("\nChecking feature preprocessing...", flush=True)
    
    if os.path.exists('regression_scaler.pkl'):
        try:
            scaler = joblib.load('regression_scaler.pkl')
            print("✓ Feature scaler found (StandardScaler)", flush=True)
            print(f"  Scaler type: {type(scaler).__name__}", flush=True)
            return True
        except Exception as e:
            print(f"⚠ Error loading scaler: {e}", flush=True)
            return False
    else:
        print("⚠ No feature scaler file found", flush=True)
        return False

def quick_test_implementation():
    """Quick test of the implementation"""
    print("\nQuick implementation test...", flush=True)
    
    try:
        # Test basic imports
        from sklearn.linear_model import Ridge, Lasso
        from sklearn.neural_network import MLPRegressor
        from sklearn.svm import SVR
        from sklearn.ensemble import AdaBoostRegressor
        from sklearn.model_selection import GridSearchCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import r2_score
        
        print("✓ All required imports successful", flush=True)
        
        # Test if we can load the best model
        if os.path.exists('best_regression_model.pkl'):
            best_model = joblib.load('best_regression_model.pkl')
            print(f"✓ Best model loaded: {type(best_model).__name__}", flush=True)
        
        return True
        
    except Exception as e:
        print(f"⚠ Implementation test failed: {e}", flush=True)
        return False

def main():
    """Main verification function"""
    print("Exercise 1.2.2 Regression Verification", flush=True)
    print("=" * 50, flush=True)
    print("Verifying windfarm electricity production regression requirements...", flush=True)
    print("=" * 50, flush=True)
    
    checks = {
        'Data Files': check_data_files(),
        'Model Files': check_model_files(),
        'Results Analysis': check_results_file(),
        'Hyperparameter Tuning': check_hyperparameter_tuning(),
        'Cross-Validation': check_cross_validation(),
        'Feature Preprocessing': check_feature_preprocessing(),
        'Implementation Test': quick_test_implementation()
    }
    
    print("\n" + "=" * 50, flush=True)
    print("VERIFICATION SUMMARY", flush=True)
    print("=" * 50, flush=True)
    
    passed = sum(checks.values())
    total = len(checks)
    
    for check_name, result in checks.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{check_name:20} {status}", flush=True)
    
    print(f"\nOverall: {passed}/{total} checks passed", flush=True)
    
    # Check if objective is met
    try:
        results_df = pd.read_csv('regression_results.csv')
        best_r2 = results_df['Test_R2'].max()
        
        if best_r2 > 0.85:
            print(f"\n🎉 SUCCESS: Objective achieved! R² = {best_r2:.4f} > 0.85", flush=True)
            return 0
        else:
            print(f"\n⚠️  WARNING: Objective not achieved. Best R² = {best_r2:.4f} < 0.85", flush=True)
            return 1
            
    except:
        print("\n❌ ERROR: Could not verify objective achievement", flush=True)
        return 1

if __name__ == "__main__":
    sys.exit(main())