#!/usr/bin/env python3
"""
Exercise 1.2.1: Basketball Game Winner Classification

This script implements classification models to predict basketball game winners
using half-time statistics. The objective is to achieve > 0.84 accuracy on the test set.

Models compared:
- Logistic Regression
- Support Vector Classifier (SVC)
- K-Nearest Neighbors (KNN)
- Multi-Layer Perceptron (MLP)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def load_or_create_data():
    """Load basketball dataset or create synthetic data for demonstration."""
    data_dir = 'data/classification'
    os.makedirs(data_dir, exist_ok=True)
    
    required_files = ['X_train.npy', 'X_test.npy', 'y_train.npy', 'y_test.npy']
    data_files_exist = all(os.path.exists(os.path.join(data_dir, f)) for f in required_files)
    
    if data_files_exist:
        print("Loading basketball dataset...")
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
        print("Dataset loaded successfully!")
    else:
        print("Data files not found. Creating synthetic basketball data for demonstration...")
        
        # Create synthetic basketball data
        n_features = 10
        n_train = 800
        n_test = 200
        
        # Generate synthetic features (half-time statistics)
        X_train = np.random.randn(n_train, n_features) * 10 + 50
        X_test = np.random.randn(n_test, n_features) * 10 + 50
        
        # Create target with some pattern related to features
        train_scores = X_train[:, :3].sum(axis=1) - X_train[:, 3:6].sum(axis=1)
        test_scores = X_test[:, :3].sum(axis=1) - X_test[:, 3:6].sum(axis=1)
        
        y_train = np.where(train_scores > 0, 1, -1)
        y_test = np.where(test_scores > 0, 1, -1)
        
        print("Synthetic dataset created!")
    
    return X_train, X_test, y_train, y_test

def preprocess_data(X_train, X_test):
    """Standardize features for better model performance."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def train_logistic_regression(X_train, y_train, cv):
    """Train Logistic Regression with hyperparameter tuning."""
    print("=== Training Logistic Regression ===")
    
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'solver': ['liblinear', 'lbfgs'],
        'max_iter': [1000]
    }
    
    model = LogisticRegression(random_state=42)
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_score_

def train_svc(X_train, y_train, cv):
    """Train Support Vector Classifier with hyperparameter tuning."""
    print("\n=== Training Support Vector Classifier ===")
    
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto', 0.001, 0.01]
    }
    
    model = SVC(random_state=42)
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_score_

def train_knn(X_train, y_train, cv):
    """Train K-Nearest Neighbors with hyperparameter tuning."""
    print("\n=== Training K-Nearest Neighbors ===")
    
    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11, 15],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
    
    model = KNeighborsClassifier()
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_score_

def train_mlp(X_train, y_train, cv):
    """Train Multi-Layer Perceptron with hyperparameter tuning."""
    print("\n=== Training Multi-Layer Perceptron ===")
    
    param_grid = {
        'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
        'activation': ['relu', 'tanh'],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate_init': [0.001, 0.01]
    }
    
    model = MLPClassifier(random_state=42, max_iter=1000)
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_score_

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model on test set and return metrics."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n=== {model_name} Test Results ===")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    return accuracy, y_pred

def plot_results(results_df):
    """Plot model comparison results."""
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Test Accuracy Comparison
    plt.subplot(1, 2, 1)
    plt.bar(results_df['Model'], results_df['Test Accuracy'], color='skyblue', alpha=0.7)
    plt.axhline(y=0.84, color='red', linestyle='--', label='Objective (0.84)')
    plt.ylabel('Test Accuracy')
    plt.title('Model Test Accuracy Comparison')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # Plot 2: CV vs Test Accuracy
    plt.subplot(1, 2, 2)
    plt.scatter(results_df['CV Score'], results_df['Test Accuracy'], 
                s=100, alpha=0.7, color='orange')
    for i, model in enumerate(results_df['Model']):
        plt.annotate(model, (results_df['CV Score'].iloc[i], results_df['Test Accuracy'].iloc[i]),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    plt.xlabel('CV Score')
    plt.ylabel('Test Accuracy')
    plt.title('CV Score vs Test Accuracy')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('classification_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to run the classification exercise."""
    print("=== Basketball Game Winner Classification ===")
    print("Objective: Achieve > 0.84 accuracy on test set\n")
    
    # Load data
    X_train, X_test, y_train, y_test = load_or_create_data()
    
    # Data exploration
    print("\n=== Dataset Statistics ===")
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"Training set class distribution:")
    for val, count in zip(unique, counts):
        print(f"  Class {val}: {count} samples ({count/len(y_train)*100:.1f}%)")
    
    unique, counts = np.unique(y_test, return_counts=True)
    print(f"Test set class distribution:")
    for val, count in zip(unique, counts):
        print(f"  Class {val}: {count} samples ({count/len(y_test)*100:.1f}%)")
    
    # Preprocess data
    X_train_scaled, X_test_scaled, scaler = preprocess_data(X_train, X_test)
    
    # Cross-validation setup
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Train models
    models = []
    cv_scores = []
    test_accuracies = []
    
    # Model 1: Logistic Regression
    lr_model, lr_cv_score = train_logistic_regression(X_train_scaled, y_train, cv)
    lr_accuracy, lr_pred = evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression")
    models.append(("Logistic Regression", lr_model))
    cv_scores.append(lr_cv_score)
    test_accuracies.append(lr_accuracy)
    
    # Model 2: SVC
    svc_model, svc_cv_score = train_svc(X_train_scaled, y_train, cv)
    svc_accuracy, svc_pred = evaluate_model(svc_model, X_test_scaled, y_test, "SVC")
    models.append(("SVC", svc_model))
    cv_scores.append(svc_cv_score)
    test_accuracies.append(svc_accuracy)
    
    # Model 3: KNN
    knn_model, knn_cv_score = train_knn(X_train_scaled, y_train, cv)
    knn_accuracy, knn_pred = evaluate_model(knn_model, X_test_scaled, y_test, "KNN")
    models.append(("KNN", knn_model))
    cv_scores.append(knn_cv_score)
    test_accuracies.append(knn_accuracy)
    
    # Model 4: MLP
    mlp_model, mlp_cv_score = train_mlp(X_train_scaled, y_train, cv)
    mlp_accuracy, mlp_pred = evaluate_model(mlp_model, X_test_scaled, y_test, "MLP")
    models.append(("MLP", mlp_model))
    cv_scores.append(mlp_cv_score)
    test_accuracies.append(mlp_accuracy)
    
    # Compile results
    results_df = pd.DataFrame({
        'Model': [name for name, _ in models],
        'CV Score': cv_scores,
        'Test Accuracy': test_accuracies
    })
    
    results_df = results_df.sort_values('Test Accuracy', ascending=False)
    
    print("\n=== FINAL RESULTS ===")
    print(results_df.to_string(index=False, float_format='%.4f'))
    
    # Check objective
    best_accuracy = results_df['Test Accuracy'].max()
    objective_met = best_accuracy > 0.84
    best_model_name = results_df.iloc[0]['Model']
    
    print(f"\nObjective (accuracy > 0.84): {'✓ MET' if objective_met else '✗ NOT MET'}")
    print(f"Best model: {best_model_name} with accuracy {best_accuracy:.4f}")
    
    # Plot results
    plot_results(results_df)
    
    # Save results
    results_df.to_csv('classification_results.csv', index=False)
    print("\nResults saved to classification_results.csv")
    
    # Save best model and scaler
    best_model = models[results_df.index[0]][1]
    joblib.dump(best_model, 'best_classification_model.pkl')
    joblib.dump(scaler, 'feature_scaler.pkl')
    print("Best model and scaler saved for deployment")
    
    # Final recommendations
    print("\n=== RECOMMENDATIONS ===")
    if objective_met:
        print(f"✓ The {best_model_name} model successfully meets the accuracy requirement")
        print("✓ Model can be deployed for basketball game winner prediction")
        print("✓ Consider ensemble methods for potential improvement")
    else:
        print("⚠ Consider trying ensemble methods (RandomForest, GradientBoosting)")
        print("⚠ Explore feature engineering or additional preprocessing")
        print("⚠ Investigate class imbalance if present")
        print("⚠ Try different cross-validation strategies")
    
    return results_df, best_model_name, best_accuracy, objective_met

if __name__ == "__main__":
    results_df, best_model, best_accuracy, objective_met = main()