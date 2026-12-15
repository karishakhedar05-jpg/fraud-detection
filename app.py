
from src.preprocessing import load_and_preprocess_data
from src.model_training import train_models
from src.evaluation import evaluate_model
from src.risk_scoring import assign_risk_levels

import pandas as pd
import os


def main():
    # 1. Load and preprocess the dataset
    print("Loading and preprocessing dataset...")

    X_train, X_test, y_train, y_test, scaler = (
        load_and_preprocess_data("data/creditcard.csv")
    )

    print("Preprocessing completed.")

    # 2. Train both models
    print("\nTraining models...")

    lr_model, rf_model = train_models(X_train, y_train)

    print("Model training completed.")

    # 3. Evaluate Logistic Regression
    print("\nLOGISTIC REGRESSION RESULTS")

    lr_results = evaluate_model(lr_model, X_test, y_test)

    # 4. Evaluate Random Forest
    print("\nRANDOM FOREST RESULTS")

    rf_results = evaluate_model(rf_model, X_test, y_test)

    # 5. Save model comparison
    comparison = pd.DataFrame([
        {"Model": "Logistic Regression", **lr_results},
        {"Model": "Random Forest", **rf_results}
    ])

    os.makedirs("results", exist_ok=True)
    comparison.to_csv("results/model_comparison.csv", index=False)

    print("\nModel comparison saved.")

    # 6. Generate risk scores using Random Forest
    print("\nGenerating transaction risk scores...")

    risk_results = assign_risk_levels(rf_model, X_test)
    risk_results["Actual_Class"] = y_test.values

    risk_results.to_csv("results/risk_scores.csv", index=False)

    print("\nRisk score distribution:")
    print(risk_results["Risk_Level"].value_counts())

    print("\nProject workflow completed successfully.")


if __name__ == "__main__":
    main()
