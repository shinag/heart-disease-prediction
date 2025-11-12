"""
Heart Disease Prediction - Training Script (Minimal Version)
Run: python src/train.py
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (load_data, preprocess_data, plot_confusion_matrix, 
                   plot_roc_curve, plot_feature_importance, 
                   plot_correlation_heatmap, compare_models, 
                   print_evaluation_metrics)

import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def create_directories():
    """Create necessary directories"""
    for directory in ['models', 'visualizations', 'data']:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created directory: {directory}/")


def load_and_explore_data():
    """Load and explore dataset"""
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING")
    print("="*60)
    
    df = load_data('data/heart.csv')
    
    if df is None:
        print("\n⚠️  Downloading dataset...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
        column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 
                        'ca', 'thal', 'target']
        
        try:
            df = pd.read_csv(url, names=column_names, na_values='?')
            df['target'] = (df['target'] > 0).astype(int)
            df = df.dropna()
            df.to_csv('data/heart.csv', index=False)
            print("✓ Dataset downloaded and saved!")
        except Exception as e:
            print(f"✗ Error downloading: {e}")
            return None
    
    print(f"\n📊 Dataset Shape: {df.shape}")
    print(f"   Target Distribution: {df['target'].value_counts().to_dict()}")
    
    plot_correlation_heatmap(df, save_path='visualizations/correlation_heatmap.png')
    
    return df


def train_models(X_train, y_train):
    """Train multiple ML models"""
    print("\n" + "="*60)
    print("STEP 2: MODEL TRAINING")
    print("="*60)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, eval_metric='logloss'),
        'SVM': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), random_state=RANDOM_STATE, max_iter=1000)
    }
    
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        model.fit(X_train, y_train)
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"   ✓ CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        trained_models[name] = model
    
    print("\n✓ All models trained!")
    return trained_models


def evaluate_models(models, X_test, y_test, feature_names):
    """Evaluate all models"""
    print("\n" + "="*60)
    print("STEP 3: MODEL EVALUATION")
    print("="*60)
    
    results = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = print_evaluation_metrics(y_test, y_pred, y_pred_proba, name)
        results[name] = metrics
        
        # Save visualizations
        plot_confusion_matrix(y_test, y_pred, name, 
                             save_path=f'visualizations/cm_{name.replace(" ", "_").lower()}.png')
        plot_roc_curve(y_test, y_pred_proba, name,
                      save_path=f'visualizations/roc_{name.replace(" ", "_").lower()}.png')
        
        if hasattr(model, 'feature_importances_'):
            plot_feature_importance(model, feature_names, name,
                                   save_path=f'visualizations/fi_{name.replace(" ", "_").lower()}.png')
    
    # Compare models
    compare_models(results, save_path='visualizations/model_comparison.png')
    
    # Find best model
    df_results = pd.DataFrame(results).T
    best_model_name = df_results['accuracy'].idxmax()
    best_accuracy = df_results['accuracy'].max()
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    return results, best_model_name


def save_model(model, scaler, model_name):
    """Save the trained model and scaler"""
    print("\n" + "="*60)
    print("STEP 4: SAVING MODEL")
    print("="*60)
    
    model_filename = f'models/best_model_{model_name.replace(" ", "_").lower()}.pkl'
    joblib.dump(model, model_filename)
    print(f"\n✓ Model saved: {model_filename}")
    
    scaler_filename = 'models/scaler.pkl'
    joblib.dump(scaler, scaler_filename)
    print(f"✓ Scaler saved: {scaler_filename}")


def main():
    """Main training pipeline"""
    print("\n" + "="*60)
    print("HEART DISEASE PREDICTION - TRAINING PIPELINE")
    print("="*60)
    
    create_directories()
    
    # Load data
    df = load_and_explore_data()
    if df is None:
        return
    
    # Prepare data
    X_scaled, y, scaler, feature_names = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n✓ Training: {X_train.shape[0]} samples")
    print(f"✓ Testing: {X_test.shape[0]} samples")
    
    # Train models
    models = train_models(X_train, y_train)
    
    # Evaluate models
    results, best_model_name = evaluate_models(models, X_test, y_test, feature_names)
    
    # Save best model
    best_model = models[best_model_name]
    save_model(best_model, scaler, best_model_name)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"\n📁 Check 'visualizations/' for plots")
    print(f"📁 Check 'models/' for saved models")


if __name__ == "__main__":
    main()