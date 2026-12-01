# Iris Flower Classification using Machine Learning

A beginner-friendly machine learning project that predicts the species of an Iris flower from four measurements using **Python** and **Scikit-learn**.

## Project objective

Train a classification model to identify one of three Iris species:

- Setosa
- Versicolor
- Virginica

## Technologies used

- Python
- Scikit-learn
- NumPy
- Matplotlib
- Joblib

## Dataset

This project uses Scikit-learn's built-in Iris dataset. It contains 150 flower samples, four numerical features, and three species classes. No separate dataset download is needed.

### Input features

1. Sepal length (cm)
2. Sepal width (cm)
3. Petal length (cm)
4. Petal width (cm)

## Machine learning workflow

1. Load the Iris dataset.
2. Split the data into 80% training and 20% testing sets.
3. Standardize features using `StandardScaler`.
4. Train a Logistic Regression classifier.
5. Evaluate the model using accuracy, a classification report, and a confusion matrix.
6. Save the trained model with Joblib.
7. Predict the species for a sample flower.

## Project structure

```text
iris_flower_classification/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── outputs/
    └── confusion_matrix.png   # created after running main.py
```

## How to run

### 1. Install Python

Install Python 3.10 or later.

### 2. Download or clone this repository

```bash
git clone https://github.com/YOUR-USERNAME/iris-flower-classification.git
cd iris-flower-classification
```

Replace `YOUR-USERNAME` with your GitHub username.

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the project

```bash
python main.py
```

The program prints the model accuracy, classification report, and a sample prediction. It also creates:

- `iris_model.joblib` — the trained model and metadata
- `outputs/confusion_matrix.png` — a confusion matrix image

These generated files are excluded from Git by `.gitignore`.

## Run in Google Colab

1. Open Google Colab.
2. Create a new notebook.
3. Upload `main.py` from this project, or paste its contents into a code cell.
4. Install the dependencies by running:

```python
!pip install -r requirements.txt
```

If you have not uploaded `requirements.txt`, use:

```python
!pip install scikit-learn matplotlib joblib
```

5. Run the Python file:

```python
!python main.py
```

## Example sample input

```python
[[5.1, 3.5, 1.4, 0.2]]
```

The model predicts the flower species and prints the probabilities for all three classes. The exact output can vary slightly with library versions.

## Evaluation

The script reports:

- Accuracy
- Precision, recall, and F1-score for each class
- Confusion matrix

The test set is kept separate from training so evaluation is performed on data the model did not train on.

## Future improvements

- Build a Streamlit web interface.
- Allow users to enter flower measurements.
- Compare Logistic Regression with Decision Tree and Random Forest models.
- Add cross-validation and hyperparameter tuning.

## Author

**Your Name**

## License

This project is available under the MIT License.
