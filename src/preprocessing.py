"""
Student Dropout Predictor
Data Preprocessing Module

Author: Your Name
"""

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ======================================================
# Load Dataset
# ======================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "student_dropout_dataset.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("DATASET LOADED")
print("=" * 50)

print(df.head())
print()

# ======================================================
# Dataset Information
# ======================================================

print(df.info())

print("\nShape:", df.shape)

# ======================================================
# Missing Values
# ======================================================

print("\nMissing Values")

print(df.isnull().sum())

# ======================================================
# Fill Missing Values (if any)
# ======================================================

numeric_columns = df.select_dtypes(include=np.number).columns

categorical_columns = df.select_dtypes(include="object").columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Cleaning")

print(df.isnull().sum())

# ======================================================
# Remove Duplicates
# ======================================================

duplicates = df.duplicated().sum()

print("\nDuplicates:", duplicates)

df = df.drop_duplicates()

print("New Shape:", df.shape)

# ======================================================
# Outlier Detection using IQR
# ======================================================

print("\nRemoving Outliers...")

numerical_features = [

    "Attendance_Percentage",
    "Mathematics_Grade",
    "English_Grade",
    "Science_Grade",
    "Average_Grade",
    "Behaviour_Score",
    "Distance_to_School",
    "Absence_Days"

]

for col in numerical_features:

    Q1 = df[col].quantile(0.25)

    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR

    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("Shape After Outlier Removal:", df.shape)

# ======================================================
# Encode Target Variable
# ======================================================

label_encoder = LabelEncoder()

df["Dropout_Risk"] = label_encoder.fit_transform(df["Dropout_Risk"])

joblib.dump(
    label_encoder,
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

print("\nTarget Classes:")

print(label_encoder.classes_)

# ======================================================
# One-Hot Encoding
# ======================================================

X = df.drop(

    columns=[
        "Student_ID",
        "Dropout_Risk"
    ]

)

X = pd.get_dummies(

    X,

    drop_first=True

)

y = df["Dropout_Risk"]

feature_columns = X.columns.tolist()

joblib.dump(

    feature_columns,

    os.path.join(MODEL_DIR, "feature_columns.pkl")

)

# ======================================================
# Train/Test Split
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTraining Size:", X_train.shape)

print("Testing Size :", X_test.shape)

# ======================================================
# Feature Scaling
# ======================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

joblib.dump(

    scaler,

    os.path.join(MODEL_DIR, "scaler.pkl")

)

print("\nScaler Saved.")

# ======================================================
# Save Processed Dataset
# ======================================================

processed_path = os.path.join(

    BASE_DIR,

    "data",

    "processed",

    "processed_student_dropout.csv"

)

os.makedirs(

    os.path.dirname(processed_path),

    exist_ok=True

)

processed = X.copy()

processed["Dropout_Risk"] = y

processed.to_csv(

    processed_path,

    index=False

)

print("\nProcessed Dataset Saved")

print(processed_path)

# ======================================================
# Summary
# ======================================================

print("\nPROCESSING COMPLETED SUCCESSFULLY")