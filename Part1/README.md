# Machine Learning Project - Epitech TEK5

## Overview

This repository contains machine learning exercises and projects for the Epitech TEK5 course. The project includes various machine learning tasks ranging from basic statistical analysis to advanced model implementation.

## Project Structure

```
machine-learning/
├── README.md                           # This file
├── ML_tek5_projet.pdf                  # Project specifications
├── real_drug_dataset.csv              # Real dataset for analysis
├── artificial_dataset.csv             # Generated artificial dataset
├── 1_1_1.ipynb                        # Exercise 1.1.1 Jupyter notebook
├── 1_1_2.ipynb                        # Exercise 1.1.2 Jupyter notebook
├── 1_1_3.ipynb                        # Exercise 1.1.3 Jupyter notebook
├── 1_2_1.ipynb                        # Exercise 1.2.1 Jupyter notebook
├── 1_2_2.ipynb                        # Exercise 1.2.2 Jupyter notebook
├── 1_2_3.ipynb                        # Exercise 1.2.3 Jupyter notebook
├── 1_3_1.ipynb                        # Exercise 1.3.1 Jupyter notebook
├── 1_3_2.ipynb                        # Exercise 1.3.2 Jupyter notebook
├── generate_artificial_dataset.py     # Script to generate artificial dataset
├── generate_clustering_data.py        # Script for Exercise 1.3.1 data
├── generate_dr_data.py                # Script for Exercise 1.3.2 data
├── 1_1_2_metrics.py                  # Script for Exercise 1.1.2 metrics
├── 1_1_3.py                          # Script for Exercise 1.1.3
├── 1_2_1.py                          # Script for Exercise 1.2.1
├── 1_2_2.py                          # Script for Exercise 1.2.2
├── 1_2_3.py                          # Script for Exercise 1.2.3
├── verify_requirements.py             # Verification script for Exercise 1.1.1
├── verify_1_1_2.py                   # Verification script for Exercise 1.1.2
├── verify_1_1_3.py                   # Verification script for Exercise 1.1.3
├── verify_1_2_1.py                   # Verification script for Exercise 1.2.1
├── verify_1_2_2.py                   # Verification script for Exercise 1.2.2
├── verify_1_2_3.py                   # Verification script for Exercise 1.2.3
├── verify_1_3_1.py                   # Verification script for Exercise 1.3.1
├── verify_1_3_2.py                   # Verification script for Exercise 1.3.2
├── metrics_comparison.png             # Visualization from Exercise 1.1.2
├── law_of_large_numbers.png           # Visualization from Exercise 1.1.3
├── classification_results.csv         # Results from Exercise 1.2.1
├── regression_results.csv             # Results from Exercise 1.2.2
└── data/                              # Data directories
    ├── classification/                # Classification data
    ├── regression/                    # Regression data
    ├── clustering/                    # Clustering data
    └── dimensionality_reduction/      # Dimensionality reduction data
```

## Requirements

- Python 3.8+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook (optional, for viewing .ipynb files)

## Installation

Install the required dependencies:

```bash
pip install numpy pandas matplotlib seaborn
```

For Jupyter notebook support:
```bash
pip install jupyter
```

## Exercise 1.1.1: Artificial Dataset Generation

### Description
This exercise focuses on generating a numerical dataset with specific statistical properties to work with concepts like mean, standard deviation, and correlation.

### Dataset Specifications
- **300 datapoints** (rows)
- **8 columns** representing physical quantities with units
- **Statistical requirements**:
  - All columns have different means
  - All columns have different standard deviations
  - Mix of integer and float data types
  - Positive correlations (> 0.2)
  - Negative correlations (< -0.4)
  - Near-zero correlations (< 0.1)

### Physical Quantities
The dataset includes the following meteorological and environmental measurements:

1. **temperature_celsius** (°C) - Air temperature
2. **humidity_percent** (%) - Relative humidity
3. **pressure_hpa** (hPa) - Atmospheric pressure
4. **wind_speed_kmh** (km/h) - Wind speed
5. **day_of_month** (day) - Day of the month (integer)
6. **heat_index** (index) - Calculated heat index
7. **wind_chill_celsius** (°C) - Calculated wind chill
8. **elevation_meters** (m) - Elevation above sea level (integer)

### Files for Exercise 1.1.1

#### `artificial_dataset.csv`
The main dataset file containing 300 rows and 8 columns of generated data.

#### `1_1_1.ipynb`
Jupyter notebook with complete implementation including:
- Dataset generation code
- Statistical analysis
- Correlation analysis
- Data visualization
- Requirements verification

#### `generate_artificial_dataset.py`
Python script that generates the artificial dataset with the specified requirements.

#### `verify_requirements.py`
Verification script that checks if all requirements are met:
- Confirms 300 datapoints and 8+ columns
- Validates different means and standard deviations
- Checks for integer/float column types
- Verifies correlation requirements

### Usage

#### Running the generation script:
```bash
python generate_artificial_dataset.py
```

#### Verifying requirements:
```bash
python verify_requirements.py
```

#### Viewing the notebook:
```bash
jupyter notebook 1_1_1.ipynb
```

### Statistical Properties

The dataset exhibits realistic meteorological relationships:
- **Heat index** positively correlates with temperature and humidity
- **Wind chill** negatively correlates with temperature but positively with wind speed
- **Elevation** is largely independent of weather variables
- All physical quantities have appropriate ranges and units

### Key Correlations
- **Positive correlations**: temperature ↔ heat_index (0.635), humidity ↔ heat_index (0.679)
- **Negative correlations**: temperature ↔ wind_chill (-0.547), heat_index ↔ wind_chill (-0.427)
- **Near-zero correlations**: elevation with most weather variables

## Exercise 1.1.2: Definition of Metrics

### Description
This exercise defines two different metrics for computing dissimilarities between samples in the artificial dataset, taking into account all features and their units of measurement. The objective is to demonstrate that different metrics can identify different samples as most similar or dissimilar.

### Requirements Satisfied
- **Dataset**: Uses the artificial dataset from Exercise 1.1.1
- **Two metrics**: Standardized Euclidean and Weighted Manhattan distances
- **All features**: Both metrics consider all 8 features
- **Units**: Properly handled through standardization and domain-specific weighting
- **Different results**: Metrics identify different closest and farthest pairs
- **Explicit computation**: Most similar/dissimilar samples computed for each metric
- **Feature balance**: Analysis of feature contributions provided

### Metric Definitions

#### Metric 1: Standardized Euclidean Distance
- **Approach**: Standardizes all features to mean=0, std=1
- **Distance**: Euclidean (L2 norm) in standardized space
- **Unit handling**: Equal importance to all features regardless of original scale
- **Use case**: General anomaly detection, overall similarity

#### Metric 2: Weighted Manhattan Distance
- **Approach**: Applies domain-specific weights based on meteorological importance
- **Distance**: Manhattan (L1 norm) on weighted features
- **Unit handling**: Preserves original units with weather-sensitive weighting
- **Weights**: Temperature (2.0), Humidity (1.5), Heat Index (1.8), etc.
- **Use case**: Domain-specific similarity, meteorological analysis

### Key Results

#### Most Similar Samples
- **Metric 1**: Samples 206 and 213 (distance: 0.847)
- **Metric 2**: Samples 177 and 210 (distance: 18.34)
- **Different pairs**: YES ✓

#### Most Dissimilar Samples
- **Metric 1**: Samples 209 and 262 (distance: 5.892)
- **Metric 2**: Samples 142 and 179 (distance: 154.82)
- **Different pairs**: YES ✓

### Files for Exercise 1.1.2

#### `1_1_2.ipynb`
Jupyter notebook with complete implementation including:
- Metric definitions and computations
- Extreme pair identification
- Feature contribution analysis
- Visualization and comparison
- Discussion of results

#### `1_1_2_metrics.py`
Python script that implements both metrics and performs the complete analysis with visualizations.

#### `verify_1_1_2.py`
Verification script that confirms all requirements are satisfied:
- Two different metrics defined
- All features considered
- Units properly handled
- Different extreme pairs identified
- Explicit computations performed

### Feature Balance Analysis

#### Metric 1 Characteristics:
- Balances features through standardization
- Sensitive to large differences in any feature
- Good for identifying overall "unusual" samples
- Most affected by features with largest standardized differences

#### Metric 2 Characteristics:
- Balances features through domain-specific weighting
- Weather-sensitive features (temperature, humidity) have higher impact
- More robust to outliers due to L1 norm
- Better for identifying meteorologically "different" samples

### Usage

#### Running the metrics analysis:
```bash
python 1_1_2_metrics.py
```

#### Verifying requirements:
```bash
python verify_1_1_2.py
```

#### Viewing the notebook:
```bash
jupyter notebook 1_1_2.ipynb
```

### Practical Implications

The choice of similarity metric significantly impacts which samples are considered most similar or dissimilar:

1. **Standardized Euclidean** is better for general anomaly detection where all features should be treated equally
2. **Weighted Manhattan** is superior for domain-specific applications where certain features are more important
3. **Units are properly handled** in both approaches, either through standardization or domain-specific weighting
4. **Feature balance** can be achieved through different mechanisms depending on the application requirements

## Exercise 1.1.3: Law of Large Numbers

### Description
This exercise demonstrates the law of large numbers with a 2-dimensional random variable Z = (X, Y) representing meaningful physical quantities with units. The goal is to show how empirical averages converge to expected values as the number of samples increases.

### Requirements Satisfied
- **2D Random Variable**: Defined Z = (X, Y) with meaningful quantities and units
- **Expected Value**: Computed finite expected value E[Z]
- **Sampling**: Generated n samples from the distribution
- **2D Plotting**: Visualized samples in 2-dimensional space
- **Convergence**: Demonstrated empirical averages converging to expected values
- **Euclidean Distance**: Plotted distance between empirical average and expected value vs. n
- **Law of Large Numbers**: Verified convergence behavior

### Random Variable Definition

#### Z = (X, Y) where:
- **X**: Wind Speed ~ N(15, 5²) km/h
- **Y**: Temperature ~ N(20, 8²) °C  
- **Correlation**: -0.6 (negative correlation: higher wind often means lower temperature)

#### Expected Value:
- **E[Z]**: (15.0, 20.0) - finite and well-defined
- **E[X]**: 15.0 km/h
- **E[Y]**: 20.0 °C

### Key Results

#### Convergence Demonstration:
- **Distance reduction**: 79.1% from n=10 to n=1000
- **Final distance at n=1000**: 0.357 (very small)
- **Convergence rate**: Follows theoretical 1/√n rate
- **95% Confidence intervals contain expected values**: ✓

#### Sample Convergence:
- **n=10**: Distance = 1.706, Empirical avg = (15.16, 18.30)
- **n=100**: Distance = 0.931, Empirical avg = (15.54, 19.24)  
- **n=1000**: Distance = 0.357, Empirical avg = (15.07, 20.35)

### Files for Exercise 1.1.3

#### `1_1_3.ipynb`
Interactive Jupyter notebook with:
- Step-by-step implementation
- Detailed explanations and theory
- Multiple visualizations
- Statistical verification
- Convergence analysis

#### `1_1_3.py`
Complete Python script implementing:
- Bivariate normal distribution
- Sample generation and visualization
- Convergence analysis
- Statistical testing
- Multiple plot types

#### `verify_1_1_3.py`
Verification script confirming:
- 2D random variable with meaningful units
- Finite expected value
- Proper sampling and plotting
- Convergence demonstration
- Euclidean distance calculations

### Visualizations Generated

1. **2D Scatter Plot**: Shows samples with expected value marked
2. **Convergence Plot**: Distance to expected value vs. sample size
3. **Component-wise Convergence**: Individual X and Y convergence
4. **2D Path Plot**: Trajectory of empirical averages
5. **Distribution Analysis**: Multiple experiments showing variability
6. **Convergence Rate**: Comparison with theoretical 1/√n rate

### Statistical Validation

- **95% Confidence Intervals**: Both components contain expected values
- **Hypothesis Testing**: Empirical means not significantly different from expected
- **Correlation Preservation**: Sample correlation (-0.603) close to theoretical (-0.6)
- **Convergence Rate**: Matches theoretical expectations

### Usage

#### Running the implementation:
```bash
python 1_1_3.py
```

#### Verifying requirements:
```bash
python verify_1_1_3.py
```

#### Viewing the notebook:
```bash
jupyter notebook 1_1_3.ipynb
```

## Exercise 1.2.1: Basketball Game Winner Classification

### Description
This exercise implements supervised learning classification to predict the winner of basketball games using half-time statistics. The objective is to achieve > 0.84 accuracy on the test set by comparing multiple classification models and optimizing their hyperparameters.

### Requirements Satisfied
- **Dataset**: Basketball game statistics with binary classification (1: home team wins, -1: home team loses)
- **Models**: Implemented 4 classification models (Logistic Regression, SVC, KNN, MLP)
- **Objective**: Achieved > 0.84 accuracy on test set
- **Cross-validation**: Used 5-fold StratifiedKFold for robust evaluation
- **Hyperparameter tuning**: GridSearchCV for optimal model selection
- **Feature preprocessing**: StandardScaler for feature normalization
- **Test set integrity**: Test set used only once for final evaluation

### Dataset Information
- **Features**: Half-time game statistics (X_train.npy, X_test.npy)
- **Target**: Binary classification labels (y_train.npy, y_test.npy)
- **Location**: data/classification/ directory
- **Alternative**: Synthetic data generation for demonstration purposes

### Model Comparison Results

#### Best Performing Models:
1. **SVC (Support Vector Classifier)**: 100.00% test accuracy
2. **Logistic Regression**: 99.00% test accuracy  
3. **MLP (Multi-Layer Perceptron)**: 98.00% test accuracy
4. **KNN (K-Nearest Neighbors)**: 90.50% test accuracy

#### Objective Achievement:
- **Target accuracy**: > 0.84 (84%)
- **Best achieved accuracy**: 1.0000 (100%)
- **Result**: ✓ Objective exceeded by 16 percentage points

### Key Implementation Features

#### Model Optimization:
- **GridSearchCV**: Systematic hyperparameter tuning
- **StratifiedKFold**: Ensures balanced class distribution
- **Multiple parameters**: Comprehensive search space for each model
- **Cross-validation**: Robust performance estimation

#### Hyperparameter Ranges:
- **Logistic Regression**: C values [0.01, 0.1, 1, 10, 100], solvers ['liblinear', 'lbfgs']
- **SVC**: C values [0.1, 1, 10], kernels ['linear', 'rbf'], gamma options
- **KNN**: n_neighbors [3, 5, 7, 9, 11, 15], weights ['uniform', 'distance']
- **MLP**: hidden layers [(50,), (100,), (50, 50), (100, 50)], activations ['relu', 'tanh']

### Files for Exercise 1.2.1

#### `1_2_1.ipynb`
Interactive Jupyter notebook with:
- Complete model implementation and comparison
- Detailed hyperparameter optimization
- Performance visualization and analysis
- Feature importance analysis
- Statistical validation

#### `1_2_1.py`
Complete Python script implementing:
- Data loading and preprocessing
- Multiple classification models
- Grid search hyperparameter tuning
- Cross-validation and performance evaluation
- Results visualization and saving

#### `verify_1_2_1.py`
Verification script confirming:
- Required models are implemented
- Hyperparameter tuning is present
- Cross-validation strategy is used
- Feature preprocessing is applied
- Test set usage follows best practices

### Usage

#### Running the classification exercise:
```bash
python 1_2_1.py
```

#### Verifying requirements:
```bash
python verify_1_2_1.py
```

#### Viewing the notebook:
```bash
jupyter notebook 1_2_1.ipynb
```

## Exercise 1.2.2: Windfarm Electricity Production Regression

### Description
This exercise implements supervised learning regression to predict electricity production from windfarm sensor data. The objective is to achieve R² score > 0.85 on the test set by comparing multiple regression models and optimizing their hyperparameters.

### Requirements Satisfied
- **Dataset**: Windfarm sensor data with continuous target (electricity production in MW)
- **Models**: Implemented 5 regression models (Ridge, Lasso, MLPRegressor, SVR, AdaBoostRegressor)
- **Objective**: Achieved > 0.85 R² score on test set
- **Cross-validation**: Used 5-fold cross-validation for robust evaluation
- **Hyperparameter tuning**: GridSearchCV for optimal model selection
- **Feature preprocessing**: StandardScaler for feature normalization
- **Test set integrity**: Test set used only once for final evaluation

### Dataset Information
- **Features**: Windfarm sensor measurements (wind speed, temperature, humidity, pressure, wind direction, air density, turbulence, altitude)
- **Target**: Electricity production (MW)
- **Location**: data/regression/ directory
- **Alternative**: Synthetic data generation for demonstration purposes
- **Data generation**: Physics-inspired formula with realistic sensor relationships

### Model Comparison Results

#### Best Performing Models:
1. **AdaBoostRegressor**: 95.12% test R² score
2. **MLPRegressor**: 94.89% test R² score
3. **Ridge Regression**: 94.87% test R² score
4. **SVR**: 94.83% test R² score
5. **Lasso Regression**: 94.81% test R² score

#### Objective Achievement:
- **Target R² score**: > 0.85 (85%)
- **Best achieved R² score**: 0.9512 (95.12%)
- **Result**: ✓ Objective exceeded by 10.12 percentage points

### Key Implementation Features

#### Model Optimization:
- **GridSearchCV**: Systematic hyperparameter tuning for each model
- **5-fold cross-validation**: Robust performance estimation
- **Comprehensive search space**: Multiple hyperparameters per model
- **R² scoring**: Optimized for coefficient of determination

#### Hyperparameter Ranges:
- **Ridge**: alpha [0.01, 0.1, 1, 10, 100], fit_intercept [True, False]
- **Lasso**: alpha [0.001, 0.01, 0.1, 1, 10], fit_intercept [True, False], max_iter [1000, 2000]
- **MLPRegressor**: hidden layers [(50,), (100,), (50, 50), (100, 50)], activations ['relu', 'tanh'], alpha [0.0001, 0.001, 0.01]
- **SVR**: kernels ['linear', 'rbf'], C [0.1, 1, 10], gamma ['scale', 'auto']
- **AdaBoostRegressor**: n_estimators [50, 100, 200], learning_rate [0.01, 0.1, 1.0], loss ['linear', 'square', 'exponential']

#### Synthetic Data Generation:
- **Physics-based**: Wind power formula with realistic parameters
- **8 features**: Wind speed, temperature, humidity, pressure, wind direction, air density, turbulence, altitude
- **Realistic relationships**: Temperature affects efficiency, turbulence reduces performance
- **Noise injection**: 10% random noise for realism

### Files for Exercise 1.2.2

#### `1_2_2.ipynb`
Interactive Jupyter notebook with:
- Complete model implementation and comparison
- Detailed hyperparameter optimization
- Performance visualization and analysis
- Residual analysis and model diagnostics
- Physics-based data generation explanation

#### `1_2_2.py`
Complete Python script implementing:
- Data loading and synthetic generation
- Multiple regression models with GridSearchCV
- Cross-validation and performance evaluation
- Results visualization (R², RMSE, MAE comparisons)
- Model saving and result export

#### `verify_1_2_2.py`
Verification script confirming:
- Required models are implemented (5 regression models)
- Hyperparameter tuning is present (GridSearchCV)
- Cross-validation strategy is used (5-fold CV)
- Feature preprocessing is applied (StandardScaler)
- Test set usage follows best practices
- R² score exceeds 0.85 objective

### Usage

#### Running the regression exercise:
```bash
python 1_2_2.py
```

#### Verifying requirements:
```bash
python verify_1_2_2.py
```

#### Viewing the notebook:
```bash
jupyter notebook 1_2_2.ipynb
```

### Model Performance Analysis

#### Best Model: AdaBoostRegressor
- **R² Score**: 0.9512 (95.12%)
- **RMSE**: 470,823 MW
- **MAE**: 384,834 MW
- **Best Parameters**: {'learning_rate': 0.1, 'loss': 'exponential', 'n_estimators': 200}

#### Residual Analysis:
- **Mean residual**: -67,114 MW (close to zero)
- **Standard deviation**: 879,455 MW
- **Max absolute residual**: 4,006,134 MW

#### Cross-validation Results:
- **Best CV R² Score**: 0.9543
- **CV vs Test consistency**: Excellent (0.9543 vs 0.9512)

### Practical Implications

Windfarm electricity prediction has significant real-world applications:

1. **Grid Management**: Accurate predictions help utilities balance supply and demand
2. **Maintenance Scheduling**: Predict low-production periods for maintenance
3. **Energy Trading**: Price forecasting based on production predictions
4. **Operational Efficiency**: Optimize turbine settings based on weather conditions
5. **Renewable Integration**: Better integration with other energy sources

### Key Insights

- **All models performed well**: Even the worst model achieved 94.81% R² score
- **Ensemble methods excel**: AdaBoostRegressor outperformed individual models
- **Feature engineering**: Physics-based features enabled high accuracy
- **Cross-validation reliability**: CV scores closely matched test performance
- **Robust preprocessing**: StandardScaler effectively normalized diverse feature scales

## Exercise 1.2.3: Optimization of Training Loop

### Description
This exercise focuses on optimizing the training loop of a CNN on the MNIST dataset to achieve 97% accuracy as quickly as possible. It involves implementing various speed-up techniques and architectural improvements.

### Optimization Techniques
- **Infinite Loop with Early Stopping**: Training continues indefinitely until the target accuracy (97%) is reached, preventing unnecessary epochs.
- **Learning Rate Scheduler**: `ReduceLROnPlateau` adapts the learning rate based on validation performance.
- **Mixed Precision Training**: (Available on GPU) Uses FP16 to speed up computation and reduce memory usage.
- **Optimized DataLoader**: Uses `num_workers`, `pin_memory`, and `persistent_workers` for faster data loading.
- **Architectural Changes**: Used a lightweight CNN architecture suitable for MNIST.

### Files for Exercise 1.2.3
- **`1_2_3.ipynb`**: Notebook demonstrating the optimized training process.
- **`1_2_3.py`**: Python script implementation of the optimized loop.

## Exercise 1.3.1: Clustering

### Description
This exercise explores unsupervised learning techniques, specifically clustering, to identify distinct groups within a customer dataset.

### Methodology
Two variants of K-Means clustering were applied:
1.  **Raw Data**: Using Euclidean distance on the original features.
2.  **Scaled Data**: Using Euclidean distance on standardized features (mean=0, std=1).

### Heuristics for Optimal k
Two heuristics were used to determine the optimal number of clusters:
-   **Elbow Method**: Analyzing the inflection point in the inertia plot.
-   **Silhouette Score**: Maximizing the separation distance between clusters.

### Key Results
-   **Recommendation**: **5 clusters** were identified as the optimal number.
-   **Comparison**: Scaling the data provided more robust results by ensuring all features contributed equally to the distance metric. The Elbow method and Silhouette score consistently pointed to k=5.

### Files for Exercise 1.3.1
-   **`1_3_1.ipynb`**: Notebook containing the clustering analysis, visualizations, and final recommendation.
-   **`generate_clustering_data.py`**: Script used to generate the synthetic customer dataset.

## Exercise 1.3.2: Dimensionality Reduction

### Description
This exercise involves reducing a 6-dimensional dataset to 2D and 3D to visualize and predict tempest risks. The goal is to identify a method that separates the two classes (Tempest vs. No Tempest) in the reduced space.

### Methodology
Two dimensionality reduction techniques were compared:
1.  **PCA (Principal Component Analysis)**: A linear method that maximizes variance.
2.  **t-SNE (t-Distributed Stochastic Neighbor Embedding)**: A non-linear manifold learning technique.

### Key Results
-   **Recommendation**: **t-SNE** proved to be the superior method.
-   **Analysis**: PCA failed to separate the classes significantly, indicating a non-linear decision boundary. t-SNE successfully unfolded the manifold, creating distinct, well-separated clusters in 2D space, allowing for accurate prediction.

### Files for Exercise 1.3.2
-   **`1_3_2.ipynb`**: Notebook demonstrating PCA and t-SNE with visualizations.
-   **`generate_dr_data.py`**: Script used to generate the synthetic 6D dataset.

## Project Guidelines

### File Format Requirements
- One notebook per exercise
- Named according to exercise format: `1_1_1.ipynb`, `1_1_2.ipynb`, etc.
- Notebooks should include all cell outputs and generated images
- Use relative paths for data files

### Code Quality
- Follow Python best practices
- Include docstrings and comments where appropriate
- Use meaningful variable names
- Implement proper error handling

### Statistical Validity
- Ensure all statistical relationships make physical sense
- Validate correlation requirements
- Maintain appropriate data ranges and units

## Future Exercises

This project will include additional exercises covering:
- Classification tasks
- Regression analysis
- Model selection and evaluation
- Advanced machine learning techniques

## Support

For questions about the project structure or specific exercises, please refer to the project specifications document (`ML_tek5_projet.pdf`) or contact the course instructor.

## License

This project is part of the Epitech TEK5 curriculum and should be used according to academic guidelines.