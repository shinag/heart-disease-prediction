"""
Utility functions for Heart Disease Prediction Project

This module contains reusable helper functions for:
- Data loading and preprocessing
- Model evaluation metrics
- Visualization functions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)


def load_data(filepath='data/heart.csv'):
    """
    Load the heart disease dataset
    
    Theory: Data loading is the first step in any ML pipeline. We use pandas
    because it provides efficient data structures (DataFrame) for handling
    tabular data with mixed types (numerical and categorical).
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"✗ Error: File not found at {filepath}")
        return None


def preprocess_data(df, target_column='target'):
    """
    Preprocess the dataset for machine learning
    
    Theory: Preprocessing is crucial because:
    1. Features have different scales (age: 29-77, cholesterol: 126-564)
    2. Many ML algorithms (SVM, KNN, Neural Networks) are sensitive to scale
    3. StandardScaler transforms features to have mean=0, std=1
    
    Mathematical formula: z = (x - μ) / σ
    where μ is mean, σ is standard deviation
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_column (str): Name of target column
        
    Returns:
        tuple: (X_scaled, y, scaler, feature_names)
    """
    # Separate features and target
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    # Store feature names before scaling
    feature_names = X.columns.tolist()
    
    # Scale features
    # Why? Many algorithms assume features are on similar scales
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"✓ Data preprocessed: {X_scaled.shape[1]} features scaled")
    return X_scaled, y, scaler, feature_names


def plot_confusion_matrix(y_true, y_pred, model_name, save_path=None):
    """
    Plot confusion matrix for model predictions
    
    Theory: Confusion Matrix shows:
    - True Positives (TP): Correctly predicted disease
    - True Negatives (TN): Correctly predicted no disease
    - False Positives (FP): Predicted disease, but actually healthy (Type I error)
    - False Negatives (FN): Predicted healthy, but actually has disease (Type II error)
    
    In medical diagnosis, FN is more dangerous (missing a disease)
    
    Args:
        y_true: Actual labels
        y_pred: Predicted labels
        model_name (str): Name of the model
        save_path (str): Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
    
    plt.tight_layout()
    return plt


def plot_roc_curve(y_true, y_pred_proba, model_name, save_path=None):
    """
    Plot ROC curve (Receiver Operating Characteristic)
    
    Theory: ROC Curve shows the tradeoff between:
    - True Positive Rate (TPR) = Sensitivity = TP / (TP + FN)
      How many actual positives we catch
    - False Positive Rate (FPR) = 1 - Specificity = FP / (FP + TN)
      How many negatives we wrongly classify as positive
    
    AUC (Area Under Curve):
    - AUC = 1.0: Perfect classifier
    - AUC = 0.5: Random guessing (no better than coin flip)
    - AUC > 0.9: Excellent model
    - AUC 0.7-0.9: Good model
    
    Args:
        y_true: Actual labels
        y_pred_proba: Predicted probabilities
        model_name (str): Name of the model
        save_path (str): Path to save the plot
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'{model_name} (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier (AUC = 0.50)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ ROC curve saved to {save_path}")
    
    plt.tight_layout()
    return plt


def plot_feature_importance(model, feature_names, model_name, top_n=10, save_path=None):
    """
    Plot feature importance for tree-based models
    
    Theory: Feature importance tells us which features contribute most to predictions.
    
    For tree-based models (Random Forest, XGBoost):
    - Based on how much each feature decreases impurity (Gini/Entropy)
    - Higher value = more important for making predictions
    
    Why important:
    1. Model interpretability - understand what drives predictions
    2. Feature selection - can remove unimportant features
    3. Domain insights - validate if model learns meaningful patterns
    4. Medical context - identify key risk factors
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): Names of features
        model_name (str): Name of the model
        top_n (int): Number of top features to display
        save_path (str): Path to save the plot
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"✗ {model_name} does not support feature importance")
        return None
    
    # Get feature importances
    importances = model.feature_importances_
    
    # Create dataframe and sort
    feature_imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot top N features
    plt.figure(figsize=(10, 6))
    top_features = feature_imp_df.head(top_n)
    
    sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
    plt.title(f'Top {top_n} Feature Importance - {model_name}', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.grid(axis='x', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Feature importance plot saved to {save_path}")
    
    plt.tight_layout()
    return plt, feature_imp_df


def plot_correlation_heatmap(df, save_path=None):
    """
    Plot correlation heatmap of features
    
    Theory: Correlation measures linear relationship between variables.
    - Correlation coefficient ranges from -1 to +1
    - +1: Perfect positive correlation (both increase together)
    - -1: Perfect negative correlation (one increases, other decreases)
    -  0: No linear relationship
    
    Why important:
    1. Identify multicollinearity (highly correlated features)
    2. Understand feature relationships
    3. Feature engineering insights
    4. Some models (Linear Regression) suffer from multicollinearity
    
    Args:
        df (pd.DataFrame): Input dataframe
        save_path (str): Path to save the plot
    """
    plt.figure(figsize=(12, 10))
    
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Correlation heatmap saved to {save_path}")
    
    plt.tight_layout()
    return plt


def compare_models(results_dict, save_path=None):
    """
    Compare performance metrics across multiple models
    
    Theory: Model comparison helps us select the best algorithm.
    We compare multiple metrics because:
    - Accuracy alone can be misleading (especially with imbalanced data)
    - Precision: Of predicted positives, how many are actually positive?
    - Recall: Of actual positives, how many did we catch?
    - F1-Score: Harmonic mean of precision and recall (balanced metric)
    
    Args:
        results_dict (dict): Dictionary with model names as keys and metrics as values
        save_path (str): Path to save the plot
    """
    # Convert to DataFrame for easy plotting
    df_results = pd.DataFrame(results_dict).T
    
    # Create subplots for each metric
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        
        if metric in df_results.columns:
            df_results[metric].sort_values().plot(kind='barh', ax=ax, color='skyblue')
            ax.set_xlabel('Score', fontsize=11)
            ax.set_ylabel('Model', fontsize=11)
            ax.set_title(metric_name, fontsize=12, fontweight='bold')
            ax.set_xlim([0, 1])
            ax.grid(axis='x', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Model comparison plot saved to {save_path}")
    
    plt.tight_layout()
    return plt


def print_evaluation_metrics(y_true, y_pred, y_pred_proba, model_name):
    """
    Print comprehensive evaluation metrics
    
    Theory: Multiple metrics provide different perspectives:
    
    1. Accuracy = (TP + TN) / Total
       Overall correctness, but misleading with imbalanced data
    
    2. Precision = TP / (TP + FP)
       "When I predict disease, how often am I right?"
       Important when false positives are costly
    
    3. Recall = TP / (TP + FN)
       "Of all actual disease cases, how many did I catch?"
       Critical in medical diagnosis (don't miss diseases!)
    
    4. F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
       Harmonic mean, balances precision and recall
    
    5. AUC-ROC
       Overall model quality across all thresholds
    
    Args:
        y_true: Actual labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        model_name (str): Name of the model
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    print(f"\n{'='*60}")
    print(f"📊 Evaluation Metrics for {model_name}")
    print(f"{'='*60}")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc_score = roc_auc_score(y_true, y_pred_proba)
    
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"AUC-ROC:   {auc_score:.4f}")
    print(f"{'='*60}\n")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc_score
    }
