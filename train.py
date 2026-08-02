import os
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main():
    print("--- Training Diabetes Prediction Model ---")
    
    # 1. Load dataset
    csv_file = "diabetes.csv"
    if os.path.exists(csv_file):
        print(f"Loading existing local dataset '{csv_file}'...")
        df = pd.read_csv(csv_file)
    else:
        print("Fetching Pima Indians Diabetes Dataset...")
        url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
        column_names = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
        ]
        try:
            df = pd.read_csv(url, names=column_names)
            df.to_csv(csv_file, index=False)
            print(f"Dataset loaded and saved to '{csv_file}'.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            return

    # 2. Data Cleaning & Feature Engineering
    # Replace zeros with NaN in columns where 0 is invalid
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df_clean = df.copy()
    for col in zero_cols:
        df_clean[col] = df_clean[col].replace(0, np.nan)

    # Calculate medians for missing values
    medians = df_clean[zero_cols].median().to_dict()
    for col in zero_cols:
        df_clean[col] = df_clean[col].fillna(medians[col])

    # Save medians for prediction preprocessing
    with open('medians.pkl', 'wb') as f:
        pickle.dump(medians, f)
    print("Medians saved to 'medians.pkl'")

    # 3. Separate features and target
    X = df_clean.drop(columns=['Outcome'])
    Y = df_clean['Outcome']

    # 4. Standardize Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Save scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Scaler saved to 'scaler.pkl'")

    # 5. Train / Test Split
    X_train, X_test, Y_train, Y_test = train_test_split(
        X_scaled, Y, test_size=0.2, stratify=Y, random_state=42
    )

    # 6. Train Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, Y_train)

    # Save Model
    with open('diabetes_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model saved to 'diabetes_model.pkl'")

    # 7. Evaluate Model
    Y_pred = model.predict(X_test)
    acc = accuracy_score(Y_test, Y_pred)
    print(f"\nModel Training Complete!")
    print(f"Test Accuracy Score: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(Y_test, Y_pred))

if __name__ == "__main__":
    main()
