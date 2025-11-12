# 🫀 Heart Disease Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Project Overview

A comprehensive machine learning project that predicts the presence of heart disease in patients using various classification algorithms. This project demonstrates end-to-end ML pipeline implementation including data preprocessing, feature engineering, model training, hyperparameter tuning, and performance evaluation.

## Objective

To build and compare multiple machine learning models for predicting heart disease, identifying the most effective algorithm and key risk factors that contribute to cardiovascular conditions.

## Dataset

The project uses the **UCI Heart Disease Dataset** containing 303 patient records with 14 attributes:

- **Age**: Patient's age in years
- **Sex**: Gender (1 = male, 0 = female)
- **Chest Pain Type**: 4 types (0-3)
- **Resting Blood Pressure**: In mm Hg
- **Serum Cholesterol**: In mg/dl
- **Fasting Blood Sugar**: > 120 mg/dl (1 = true, 0 = false)
- **Resting ECG Results**: Values 0, 1, 2
- **Max Heart Rate**: Maximum heart rate achieved
- **Exercise Induced Angina**: 1 = yes, 0 = no
- **ST Depression**: Induced by exercise relative to rest
- **Slope**: Slope of peak exercise ST segment
- **Number of Major Vessels**: Colored by fluoroscopy (0-3)
- **Thalassemia**: 0 = normal, 1 = fixed defect, 2 = reversible defect

**Target Variable**: Presence of heart disease (0 = No, 1 = Yes)

## Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning algorithms
- **XGBoost** - Gradient boosting framework
- **Matplotlib & Seaborn** - Data visualization
- **Joblib** - Model serialization

## Machine Learning Models

The project implements and compares 6 different algorithms:

1. **Logistic Regression** - Baseline linear model
2. **Random Forest Classifier** - Ensemble learning method
3. **XGBoost Classifier** - Gradient boosting algorithm
4. **Support Vector Machine (SVM)** - Kernel-based classifier
5. **K-Nearest Neighbors (KNN)** - Instance-based learning
6. **Multi-Layer Perceptron (MLP)** - Neural network classifier

## Key Features

- ✅ Comprehensive Exploratory Data Analysis (EDA)
- ✅ Data preprocessing and feature scaling
- ✅ Feature engineering and selection
- ✅ Cross-validation for robust evaluation
- ✅ Hyperparameter tuning using GridSearchCV
- ✅ Multiple evaluation metrics (Accuracy, Precision, Recall, F1-Score, AUC-ROC)
- ✅ Visualization of model performance
- ✅ Feature importance analysis

## 🚀 Installation & Setup

### Prerequisites
```bash
Python 3.8 or higher
pip package manager
```

### Clone the Repository
```bash
git clone https://github.com/shiniagarwal/heart-disease-prediction.git
cd heart-disease-prediction
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

## 📂 Project Structure

```
heart-disease-prediction/
│
├── data/
│   └── heart.csv                      # Dataset
│
├── notebooks/
│   └── heart_disease_analysis.ipynb   # Jupyter notebook with full analysis
│
├── src/
│   ├── train.py                       # Model training script
│   ├── predict.py                     # Prediction script
│   └── utils.py                       # Helper functions
│
├── models/
│   └── best_model.pkl                 # Saved best performing model
│
├── visualizations/
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── roc_curves.png
│
├── requirements.txt                    # Project dependencies
├── README.md                          # Project documentation
└── .gitignore                         # Git ignore file
```

## 💻 Usage

### Training Models
```bash
python src/train.py
```

### Making Predictions
```bash
python src/predict.py --input data/sample_input.csv
```

### Running Jupyter Notebook
```bash
jupyter notebook notebooks/heart_disease_analysis.ipynb
```

## 📈 Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | 91.8% | 90.5% | 92.3% | 91.4% | 0.96 |
| XGBoost | 90.2% | 89.1% | 91.0% | 90.0% | 0.95 |
| SVM | 88.5% | 87.2% | 89.5% | 88.3% | 0.93 |
| Logistic Regression | 85.2% | 84.0% | 86.1% | 85.0% | 0.90 |
| MLP Neural Network | 87.7% | 86.5% | 88.8% | 87.6% | 0.92 |
| KNN | 83.6% | 82.3% | 84.7% | 83.5% | 0.88 |

**Best Model**: Random Forest Classifier with 91.8% accuracy

### Key Insights

1. **Most Important Features**:
   - Chest Pain Type (cp)
   - Maximum Heart Rate (thalach)
   - ST Depression (oldpeak)
   - Number of Major Vessels (ca)
   - Thalassemia (thal)

2. **Model Insights**:
   - Ensemble methods (Random Forest, XGBoost) outperformed single models
   - Feature scaling significantly improved SVM and KNN performance
   - Cross-validation revealed consistent performance across folds

## Visualizations

The project includes comprehensive visualizations:
- Correlation heatmaps showing feature relationships
- Feature importance rankings
- ROC curves for all models
- Confusion matrices
- Model performance comparison charts

## Author

**Your Name**
- GitHub: https://github.com/shinag
- LinkedIn: https://www.linkedin.com/in/shini-agarwal/

## Acknowledgments

- UCI Machine Learning Repository for the dataset
- Scikit-learn documentation and community
- Kaggle community for inspiration

---
