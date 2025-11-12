"""
Heart Disease Prediction - Model Training Script

This script implements a complete ML pipeline:
1. Load and preprocess data
2. Train multiple classification models
3. Evaluate and compare performance
4. Save the best model

Theory Overview:
- We use supervised learning (we have labeled data: disease/no disease)
- Classification problem (predicting categories, not continuous values)
- Binary classification (2 classes: 0 and 1)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# ML Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

# Import our utility functions
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (load_data, preprocess_data, plot_confusion_matrix, 
                   plot_roc_curve, plot_feature_importance, plot_correlation_heatmap,
                   compare_models, print_evaluation_metrics)

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
# Theory: Random seed ensures we get same results every time we run
# Important for debugging and comparing models fairly
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def create_directories():
    """
    Create necessary directories for saving outputs
    
    Theory: Good project organization
    - models/ : Save trained model files
    - visualizations/ : Save plots and charts
    """
    directories = ['models', 'visualizations', 'data']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created directory: {directory}/")


def load_and_explore_data():
    """
    Load dataset and perform initial exploration
    
    Theory: EDA (Exploratory Data Analysis) is crucial
    - Understand data structure
    - Check for missing values
    - Identify patterns and correlations
    - Detect outliers
    """
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING AND EXPLORATION")
    print("="*60)
    
    # Load data
    df = load_data('data/heart.csv')
    
    if df is None:
        print("\n⚠️  Dataset not found. Downloading from online source...")
        # Download dataset
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
        
        column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 
                        'ca', 'thal', 'target']
        
        try:
            df = pd.read_csv(url, names=column_names, na_values='?')
            # Convert target to binary (0 = no disease, 1-4 = disease)
            df['target'] = (df['target'] > 0).astype(int)
            # Drop rows with missing values
            df = df.dropna()
            # Save for future use
            df.to_csv('data/heart.csv', index=False)
            print("✓ Dataset downloaded and saved successfully!")
        except Exception as e:
            print(f"✗ Error downloading dataset: {e}")
            return None
    
    # Display basic information
    print(f"\n📊 Dataset Shape: {df.shape}")
    print(f"   - Rows (samples): {df.shape[0]}")
    print(f"   - Columns (features): {df.shape[1]}")
    
    print("\n📋 First few rows:")
    print(df.head())
    
    print("\n📈 Statistical Summary:")
    print(df.describe())
    
    print("\n🎯 Target Distribution:")
    print(df['target'].value_counts())
    print(f"   - Class Balance: {df['target'].value_counts(normalize=True).values}")
    
    # Check for missing values
    print("\n🔍 Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   ✓ No missing values found!")
    else:
        print(missing[missing > 0])
    
    # Plot correlation heatmap
    print("\n📊 Generating correlation heatmap...")
    plot_correlation_heatmap(df, save_path='visualizations/correlation_heatmap.png')
    
    return df


def prepare_data(df):
    """
    Prepare data for machine learning
    
    Theory: Data preparation steps:
    1. Separate features (X) from target (y)
    2. Split into train and test sets (80-20 split)
    3. Scale features (important for many algorithms)
    
    Train-Test Split:
    - Training set: Model learns patterns from this
    - Test set: Evaluate how well model generalizes to new data
    - Never train on test data! (data leakage = cheating)
    """
    print("\n" + "="*60)
    print("STEP 2: DATA PREPARATION")
    print("="*60)
    
    # Preprocess data
    X_scaled, y, scaler, feature_names = preprocess_data(df)
    
    # Train-test split
    # Why 80-20? Standard practice, provides enough data for both training and testing
    # stratify=y ensures both sets have same class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n✓ Data split completed:")
    print(f"   - Training samples: {X_train.shape[0]}")
    print(f"   - Testing samples: {X_test.shape[0]}")
    print(f"   - Features: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test, scaler, feature_names


def train_models(X_train, y_train):
    """
    Train multiple ML models
    
    Theory: Why multiple models?
    - Different algorithms have different strengths
    - No Free Lunch Theorem: No single best algorithm for all problems
    - Empirical comparison tells us which works best for our data
    
    Model Selection:
    1. Logistic Regression - Simple, interpretable baseline
    2. Random Forest - Robust, handles non-linearity, feature importance
    3. XGBoost - Often wins competitions, handles missing data
    4. SVM - Effective in high-dimensional spaces
    5. KNN - Simple, instance-based learning
    6. Neural Network - Can learn complex patterns
    """
    print("\n" + "="*60)
    print("STEP 3: MODEL TRAINING")
    print("="*60)
    
    # Define models
    # Each model has hyperparameters (settings) we choose
    models = {
        'Logistic Regression': LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,  # Maximum iterations for convergence
            C=1.0  # Regularization strength (smaller = more regularization)
        ),
        
        'Random Forest': RandomForestClassifier(
            n_estimators=100,  # Number of trees (more = better but slower)
            max_depth=10,  # Maximum tree depth (prevents overfitting)
            random_state=RANDOM_STATE,
            n_jobs=-1  # Use all CPU cores
        ),
        
        'XGBoost': XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,  # How much each tree contributes
            random_state=RANDOM_STATE,
            eval_metric='logloss'  # Evaluation metric during training
        ),
        
        'SVM': SVC(
            kernel='rbf',  # Radial Basis Function kernel for non-linear data
            C=1.0,  # Regularization parameter
            probability=True,  # Enable probability estimates (for ROC curve)
            random_state=RANDOM_STATE
        ),
        
        'KNN': KNeighborsClassifier(
            n_neighbors=5,  # Number of neighbors to consider
            weights='distance',  # Closer neighbors have more influence
            metric='euclidean'  # Distance metric
        ),
        
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(100, 50),  # Two hidden layers: 100 and 50 neurons
            activation='relu',  # Activation function (introduces non-linearity)
            max_iter=1000,
            random_state=RANDOM_STATE,
            early_stopping=True  # Stop if validation score doesn't improve
        )
    }
    
    trained_models = {}
    
    print("\n🚀 Training models...")
    for name, model in models.items():
        print(f"\n   Training {name}...")
        
        # Train the model
        # fit() is where learning happens
        model.fit(X_train, y_train)
        
        # Cross-validation for robust evaluation
        # Theory: K-Fold CV (K=5) splits data into 5 parts
        # Trains 5 times, each time using different part as validation
        # Average score is more reliable than single train-test split
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                     scoring='accuracy', n_jobs=-1)
        
        print(f"   ✓ {name} trained")
        print(f"      Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        trained_models[name] = model
    
    print("\n✓ All models trained successfully!")
    return trained_models


def evaluate_models(models, X_train, X_test, y_train, y_test, feature_names):
    """
    Evaluate all models and compare performance
    
    Theory: Evaluation metrics for classification:
    
    1. Accuracy: Overall correctness
       Formula: (TP + TN) / (TP + TN + FP + FN)
       Good: Easy to understand
       Bad: Misleading with imbalanced classes
    
    2. Precision: Of predicted positives, how many are actually positive?
       Formula: TP / (TP + FP)
       Important when: False positives are costly (e.g., spam detection)
    
    3. Recall (Sensitivity): Of actual positives, how many did we find?
       Formula: TP / (TP + FN)
       Important when: False negatives are costly (e.g., disease detection)
    
    4. F1-Score: Harmonic mean of precision and recall
       Formula: 2 * (Precision * Recall) / (Precision + Recall)
       Use when: Need balance between precision and recall
    
    5. AUC-ROC: Area under ROC curve
       Range: 0.5 (random) to 1.0 (perfect)
       Advantage: Threshold-independent metric
    """
    print("\n" + "="*60)
    print("STEP 4: MODEL EVALUATION")
    print("="*60)
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {name}")
        print(f"{'='*60}")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of positive class
        
        # Calculate and print metrics
        metrics = print_evaluation_metrics(y_test, y_pred, y_pred_proba, name)
        results[name] = metrics
        
        # Plot confusion matrix
        plot_confusion_matrix(y_test, y_pred, name, 
                             save_path=f'visualizations/confusion_matrix_{name.replace(" ", "_").lower()}.png')
        
        # Plot ROC curve
        plot_roc_curve(y_test, y_pred_proba, name,
                      save_path=f'visualizations/roc_curve_{name.replace(" ", "_").lower()}.png')
        
        # Plot feature importance (only for tree-based models)
        if hasattr(model, 'feature_importances_'):
            plot_feature_importance(model, feature_names, name,
                                   save_path=f'visualizations/feature_importance_{name.replace(" ", "_").lower()}.png')
    
    # Compare all models
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    
    # Create comparison dataframe
    df_results = pd.DataFrame(results).T
    print("\n", df_results.round(4))
    
    # Plot comparison
    compare_models(results, save_path='visualizations/model_comparison.png')
    
    # Find best model
    best_model_name = df_results['accuracy'].idxmax()
    best_accuracy = df_results['accuracy'].max()
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    return results, best_model_name


def tune_best_model(model, X_train, y_train, model_name):
    """
    Hyperparameter tuning for the best model
    
    Theory: Hyperparameter Tuning
    
    What are hyperparameters?
    - Settings we choose BEFORE training (not learned from data)
    - Examples: learning rate, tree depth, number of neighbors
    
    Why tune?
    - Default values might not be optimal for our data
    - Better hyperparameters = better performance
    
    GridSearchCV:
    - Systematically tries different combinations
    - Uses cross-validation to evaluate each combination
    - Finds the best combination automatically
    
    Example: If we try 3 values for each of 2 hyperparameters
    - Total combinations: 3 × 3 = 9
    - With 5-fold CV: 9 × 5 = 45 model trainings!
    """
    print("\n" + "="*60)
    print("STEP 5: HYPERPARAMETER TUNING")
    print("="*60)
    
    print(f"\n🔧 Tuning hyperparameters for {model_name}...")
    
    # Define parameter grids for different models
    param_grids = {
        'Random Forest': {
            'n_estimators': [50, 100, 200],  # Number of trees
            'max_depth': [5, 10, 15, None],  # Maximum depth
            'min_samples_split': [2, 5, 10],  # Minimum samples to split
            'min_samples_leaf': [1, 2, 4]  # Minimum samples in leaf
        },
        'XGBoost': {
            'n_estimators': [50, 100, 150],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 0.9, 1.0]  # Fraction of samples for each tree
        },
        'SVM': {
            'C': [0.1, 1, 10],  # Regularization parameter
            'gamma': ['scale', 'auto', 0.1, 1],  # Kernel coefficient
            'kernel': ['rbf', 'poly']  # Kernel type
        }
    }
    
    if model_name in param_grids:
        param_grid = param_grids[model_name]
        
        # GridSearchCV performs exhaustive search
        # cv=5: 5-fold cross-validation
        # n_jobs=-1: Use all CPU cores
        # verbose=1: Show progress
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        print(f"   Searching through {len(param_grid)} hyperparameters...")
        print(f"   This may take a few minutes...")
        
        # Fit will try all combinations
        grid_search.fit(X_train, y_train)
        
        print(f"\n✓ Tuning complete!")
        print(f"   Best parameters: {grid_search.best_params_}")
        print(f"   Best CV accuracy: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    else:
        print(f"   No tuning defined for {model_name}, using default model")
        return model


def save_model(model, scaler, model_name):
    """
    Save the trained model and scaler
    
    Theory: Model Persistence
    - Save trained model to disk (don't retrain every time)
    - Use joblib (efficient for scikit-learn models)
    - Save scaler too (must use same preprocessing for new data)
    
    Deployment:
    - Load saved model in production
    - Make predictions on new data
    - Much faster than retraining
    """
    print("\n" + "="*60)
    print("STEP 6: SAVING MODEL")
    print("="*60)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model
    model_filename = f'models/best_model_{model_name.replace(" ", "_").lower()}.pkl'
    joblib.dump(model, model_filename)
    print(f"\n✓ Model saved: {model_filename}")
    
    # Save scaler
    scaler_filename = 'models/scaler.pkl'
    joblib.dump(scaler, scaler_filename)
    print(f"✓ Scaler saved: {scaler_filename}")
    
    # Save metadata
    metadata = {
        'model_name': model_name,
        'timestamp': timestamp,
        'model_file': model_filename,
        'scaler_file': scaler_filename
    }
    
    metadata_filename = 'models/model_metadata.txt'
    with open(metadata_filename, 'w') as f:
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")
    
    print(f"✓ Metadata saved: {metadata_filename}")
    print(f"\n📦 All files saved successfully!")


def main():
    """
    Main training pipeline
    
    Complete ML workflow:
    1. Create directories
    2. Load and explore data
    3. Prepare data
    4. Train multiple models
    5. Evaluate and compare
    6. Tune best model
    7. Save for deployment
    """
    print("\n" + "="*60)
    print("HEART DISEASE PREDICTION - TRAINING PIPELINE")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create necessary directories
    create_directories()
    
    # Step 1: Load and explore data
    df = load_and_explore_data()
    if df is None:
        print("\n✗ Error: Could not load data. Exiting.")
        return
    
    # Step 2: Prepare data
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
    
    # Step 3: Train models
    models = train_models(X_train, y_train)
    
    # Step 4: Evaluate models
    results, best_model_name = evaluate_models(
        models, X_train, X_test, y_train, y_test, feature_names
    )
    
    # Step 5: Tune best model
    best_model = models[best_model_name]
    tuned_model = tune_best_model(best_model, X_train, y_train, best_model_name)
    
    # Re-evaluate tuned model
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION (After Tuning)")
    print("="*60)
    
    y_pred = tuned_model.predict(X_test)
    y_pred_proba = tuned_model.predict_proba(X_test)[:, 1]
    final_metrics = print_evaluation_metrics(y_test, y_pred, y_pred_proba, 
                                             f"{best_model_name} (Tuned)")
    
    # Step 6: Save model
    save_model(tuned_model, scaler, best_model_name)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n✓ Best model: {best_model_name}")
    print(f"✓ Final accuracy: {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
    print(f"\n📁 Check 'visualizations/' folder for plots")
    print(f"📁 Check 'models/' folder for saved model files")
    print("\n🎉 You can now use this model for predictions!")


if __name__ == "__main__":
    main()