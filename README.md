# 🩺 Diabetes Prediction System using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning solution designed to assess patient diabetes risk using clinical features from the **PIMA Indians Diabetes Dataset**. The system handles zero-value imputation, feature scaling, model training with **Random Forest** and **Support Vector Classifiers (SVM)**, and provides an interactive CLI tool for instant patient evaluation.

---

## 📊 Dataset Overview

The **PIMA Indians Diabetes Dataset** consists of 768 female patient records with 8 diagnostic risk factors:

| Feature Name | Description | Units / Scale |
| :--- | :--- | :--- |
| `Pregnancies` | Number of times pregnant | Count |
| `Glucose` | Plasma glucose concentration (2 hours in an oral glucose tolerance test) | mg/dL |
| `BloodPressure` | Diastolic blood pressure | mm Hg |
| `SkinThickness` | Triceps skin fold thickness | mm |
| `Insulin` | 2-Hour serum insulin | mu U/ml |
| `BMI` | Body mass index | weight in kg/(height in m)^2 |
| `DiabetesPedigreeFunction` | Diabetes hereditary pedigree function | Score (0.078 - 2.42) |
| `Age` | Age in years | Years |
| `Outcome` *(Target)* | Class variable (0: Non-Diabetic, 1: Diabetic) | Binary |

---

## ⚙️ Model Performance

| Metric | Score |
| :--- | :--- |
| **Algorithm** | Random Forest Classifier (100 estimators) |
| **Training Accuracy** | **~78.6%** |
| **Test Accuracy** | **~77.9%** |
| **Preprocessing** | Median Imputation + `StandardScaler` Normalization |

---

## 📂 Project Structure

```
.
├── train.py                          # Training pipeline & artifact generator
├── predict.py                        # Interactive CLI prediction tool
├── main.py                           # Single-file standalone pipeline
├── Project_3_Diabetes_Prediction.ipynb # Data exploration & EDA notebook
├── diabetes.csv                      # PIMA Indians Diabetes Dataset
├── diabetes_model.pkl                # Trained model binary
├── scaler.pkl                        # Fitted StandardScaler object
├── medians.pkl                       # Feature median values for missing data
└── README.md                         # Documentation
```

---

## 🚀 Quick Start Guide

### 1. Installation

Clone this repository and install required packages:

```bash
git clone https://github.com/<your-username>/diabetes-prediction-ml.git
cd diabetes-prediction-ml
pip install pandas numpy scikit-learn
```

### 2. Train the Model

Run the training pipeline to fetch data, handle missing values, and generate model artifacts:

```bash
python train.py
```

### 3. Run Predictions

#### 🔹 Interactive Command Line Mode
```bash
python predict.py
```

#### 🔹 Automated Demo Mode
```bash
python predict.py --demo
```

**Sample Demo Output:**
```text
---------------------------------
        PREDICTION RESULT        
---------------------------------
Result    : POSITIVE (Patient IS Diabetic)
Confidence: 90.00%
---------------------------------
```

---

## 🤝 Contributing & License

Feel free to fork this project, open issues, or submit pull requests. Distributed under the MIT License.
