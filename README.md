# Credit Card Fraud Detection

## Project Overview
This project develops and evaluates machine learning models to identify potentially fraudulent credit card transactions using the Kaggle Credit Card Fraud Detection dataset.

The project focuses on class imbalance, data preprocessing, model comparison, evaluation metrics, feature importance, and transaction risk scoring.

## Dataset
- Source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Original records: 284,807
- Features: 30 input features
- Target: `Class`
  - 0: Legitimate transaction
  - 1: Fraudulent transaction

The dataset contains anonymised PCA-transformed features (V1–V28), along with Time and Amount.

## Project Workflow
1. Exploratory Data Analysis (EDA)
2. Class imbalance investigation
3. Duplicate removal and preprocessing
4. Stratified train-test split
5. Feature scaling
6. SMOTE oversampling on training data
7. Logistic Regression model
8. Random Forest model
9. Model evaluation and comparison
10. Precision-Recall curve analysis
11. Feature importance analysis
12. Transaction risk scoring

## Models and Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 97.37% | 99.89% |
| Precision | 5.30% | 65.45% |
| Recall | 87.37% | 75.79% |
| F1-score | 0.10 | 0.70 |
| Average Precision | 0.6769 | 0.7708 |

Random Forest achieved better precision, F1-score, and Average Precision, while Logistic Regression achieved higher recall.

## Feature Importance
The five most important Random Forest features were:
- V14
- V17
- V3
- V10
- V4

These are anonymised PCA-transformed features, so their original real-world meanings are unavailable.

## Transaction Risk Scoring
The Random Forest model generates fraud probabilities and groups transactions into four illustrative risk categories:
- Low
- Medium
- High
- Very High

The risk categories are used for educational analysis, not operational fraud decisions.

## Project Structure
```text
fraud-detection/
├── data/
├── notebooks/
│   └── 01_Fraud_Detection_EDA.ipynb
├── src/
├── tests/
├── results/
│   └── model_comparison.csv
├── reports/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
└── app.py
```

## Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Google Colab
- Jupyter Notebook

## How to Run
1. Download the dataset from Kaggle.
2. Place `creditcard.csv` in the `data/` directory.
3. Open the notebook in Google Colab or Jupyter Notebook.
4. Install the required dependencies.
5. Execute the notebook cells in order.

## Limitations
- The dataset contains anonymised PCA-transformed features.
- The severe class imbalance makes accuracy alone an unreliable evaluation metric.
- Risk categories use illustrative probability thresholds.
- Model predictions should not be treated as confirmed fraud decisions.

## Disclaimer
This project is developed for educational and portfolio purposes only. It is not intended for real-world financial or fraud-detection decisions.

## Author
Machine Learning Project – Credit Card Fraud Detection