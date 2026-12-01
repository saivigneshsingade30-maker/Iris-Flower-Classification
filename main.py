"""
Iris Flower Classification using Machine Learning
Train a Logistic Regression model to classify Iris flowers into:
Setosa, Versicolor, or Virginica.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # 1. Load the built-in Iris dataset (no manual download required)
    iris = load_iris()
    X = iris.data
    y = iris.target

    # 2. Split data: 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 3. Create a machine learning pipeline
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    # 4. Train the model
    model.fit(X_train, y_train)

    # 5. Evaluate the model on unseen test data
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n========== IRIS FLOWER CLASSIFICATION ==========")
    print(f"Model accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=iris.target_names,
            zero_division=0,
        )
    )

    # 6. Save a confusion matrix image
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=iris.target_names,
        cmap="Blues",
    )
    plt.title("Iris Classification - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # 7. Save the trained model and class names
    joblib.dump(
        {
            "model": model,
            "target_names": iris.target_names.tolist(),
            "feature_names": iris.feature_names,
        },
        "iris_model.joblib",
    )

    # 8. Try a prediction with sample flower measurements
    # Order: sepal length, sepal width, petal length, petal width (cm)
    sample = [[5.1, 3.5, 1.4, 0.2]]
    predicted_class = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]

    print("Sample flower measurements:", sample[0])
    print("Predicted flower:", iris.target_names[predicted_class])
    print("Prediction probabilities:")
    for name, probability in zip(iris.target_names, probabilities):
        print(f"  {name}: {probability:.2%}")

    print("\nSaved model: iris_model.joblib")
    print("Saved chart: outputs/confusion_matrix.png")
    print("================================================\n")


if __name__ == "__main__":
    main()
