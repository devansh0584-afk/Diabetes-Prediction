import sys
import pickle
import numpy as np
import pandas as pd

def load_artifacts():
    try:
        with open('diabetes_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('medians.pkl', 'rb') as f:
            medians = pickle.load(f)
        return model, scaler, medians
    except FileNotFoundError as e:
        print(f"Error: Missing model artifact ({e.filename}). Please run 'python train.py' first.")
        sys.exit(1)

def get_interactive_input(medians):
    print("Please enter the patient's details below:\n")
    
    def prompt_float(prompt_text, col_name=None):
        while True:
            val_str = input(prompt_text).strip()
            if not val_str and col_name and col_name in medians:
                return medians[col_name]
            try:
                val = float(val_str)
                if val == 0 and col_name and col_name in medians:
                    return medians[col_name]
                return val
            except ValueError:
                print("Invalid entry. Please enter a valid number.")

    pregnancies = prompt_float("Pregnancies (number of times pregnant, e.g. 2): ")
    glucose = prompt_float("Glucose (Plasma glucose concentration, e.g. 120): ", 'Glucose')
    blood_pressure = prompt_float("Blood Pressure (Diastolic blood pressure in mm Hg, e.g. 70): ", 'BloodPressure')
    skin_thickness = prompt_float("Skin Thickness (Triceps skin fold thickness in mm, e.g. 20): ", 'SkinThickness')
    insulin = prompt_float("Insulin (2-Hour serum insulin in mu U/ml, e.g. 80): ", 'Insulin')
    bmi = prompt_float("BMI (Body mass index, e.g. 25.0): ", 'BMI')
    dpf = prompt_float("Diabetes Pedigree Function (e.g. 0.5): ")
    age = prompt_float("Age (years, e.g. 33): ")

    return [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]

def main():
    print("\n--- Diabetes Prediction Tool ---")
    print("To run in automated demo mode, use: python predict.py --demo\n")

    model, scaler, medians = load_artifacts()

    if len(sys.argv) > 1 and sys.argv[1] == '--demo':
        print("Running in automated demo mode with sample patient data...")
        # Sample data: [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age]
        sample_patient = [6, 148, 72, 35, 155, 33.6, 0.627, 50]
        feature_values = sample_patient
    else:
        feature_values = get_interactive_input(medians)

    # Convert to 2D NumPy array
    input_data = np.asarray(feature_values).reshape(1, -1)
    
    feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    input_df = pd.DataFrame(input_data, columns=feature_names)
    
    # Scale input data
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)
    probabilities = model.predict_proba(input_scaled)[0]

    print("\n---------------------------------")
    print("        PREDICTION RESULT        ")
    print("---------------------------------")
    if prediction[0] == 1:
        print(f"Result    : POSITIVE (Patient IS Diabetic)")
        print(f"Confidence: {probabilities[1] * 100:.2f}%")
    else:
        print(f"Result    : NEGATIVE (Patient is NOT Diabetic)")
        print(f"Confidence: {probabilities[0] * 100:.2f}%")
    print("---------------------------------\n")

if __name__ == "__main__":
    main()
