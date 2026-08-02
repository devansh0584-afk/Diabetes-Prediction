import os
import urllib.request
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

def main():
    print("--- Diabetes Prediction Project ---")
    
    # 1. Dataset Handling
    csv_file = "diabetes.csv"
    if not os.path.exists(csv_file):
        print("Downloading diabetes dataset...")
        url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
        urllib.request.urlretrieve(url, csv_file)
        print("Dataset downloaded successfully.")
    else:
        print("Using existing local dataset: diabetes.csv")

    # 2. Load Dataset
    diabetes_dataset = pd.read_csv(csv_file)
    print(f"\nDataset Shape: {diabetes_dataset.shape[0]} rows, {diabetes_dataset.shape[1]} columns")
    print("\nFirst 5 rows:")
    print(diabetes_dataset.head())

    print("\nOutcome distribution:")
    print(diabetes_dataset['Outcome'].value_counts())
    print("(0 -> Non-Diabetic, 1 -> Diabetic)\n")

    # 3. Features & Target
    X = diabetes_dataset.drop(columns='Outcome')
    Y = diabetes_dataset['Outcome']

    # 4. Data Standardization
    scaler = StandardScaler()
    scaler.fit(X.values)
    standardized_data = scaler.transform(X.values)

    X = standardized_data
    Y = diabetes_dataset['Outcome']

    # 5. Train-Test Split
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, stratify=Y, random_state=2
    )
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    # 6. Model Training (Support Vector Classifier)
    classifier = svm.SVC(kernel='linear')
    classifier.fit(X_train, Y_train)

    # 7. Model Evaluation
    X_train_prediction = classifier.predict(X_train)
    training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
    print(f"\nTraining Data Accuracy : {training_data_accuracy:.4f}")

    X_test_prediction = classifier.predict(X_test)
    test_data_accuracy = accuracy_score(X_test_prediction, Y_test)
    print(f"Test Data Accuracy     : {test_data_accuracy:.4f}")

    # 8. Predictive System Demonstration
    input_data = (5, 166, 72, 19, 175, 25.8, 0.587, 51)
    input_data_as_numpy_array = np.asarray(input_data)
    input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
    std_data = scaler.transform(input_data_reshaped)

    prediction = classifier.predict(std_data)
    
    print("\n--- Sample Prediction ---")
    print(f"Input features: {input_data}")
    if prediction[0] == 0:
        print("Result: The person is NOT diabetic.")
    else:
        print("Result: The person IS diabetic.")

if __name__ == "__main__":
    main()
