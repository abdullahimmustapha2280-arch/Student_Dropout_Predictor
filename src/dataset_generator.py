"""
Student Dropout Risk Predictor
Synthetic Dataset Generator

Author: Your Name
"""

import pandas as pd
import numpy as np

# -------------------------
# Reproducibility
# -------------------------

np.random.seed(42)

N = 5000

# -------------------------
# Student Information
# -------------------------

student_ids = [f"STD{100000+i}" for i in range(N)]

age = np.random.randint(11, 19, N)

gender = np.random.choice(
    ["Male", "Female"],
    N,
    p=[0.52,0.48]
)

class_level = np.random.choice(
    [
        "JSS1",
        "JSS2",
        "JSS3",
        "SS1",
        "SS2",
        "SS3"
    ],
    N
)

# -------------------------
# Attendance
# -------------------------

attendance = np.clip(
    np.random.normal(78,15,N),
    30,
    100
).round(1)

absence_days = np.clip(
    220*(100-attendance)/100 + np.random.normal(0,3,N),
    0,
    80
).astype(int)

# -------------------------
# Academic Grades
# -------------------------

math = np.clip(
    attendance*0.65 +
    np.random.normal(10,12,N),
    20,
    100
)

english = np.clip(
    attendance*0.63 +
    np.random.normal(12,11,N),
    20,
    100
)

science = np.clip(
    attendance*0.68 +
    np.random.normal(8,10,N),
    20,
    100
)

average = (
    math +
    english +
    science
)/3

# -------------------------
# Behaviour
# -------------------------

behaviour = np.clip(
    np.random.normal(70,15,N),
    20,
    100
).round()

# -------------------------
# Parent Involvement
# -------------------------

parent = np.random.choice(
    ["Low","Medium","High"],
    N,
    p=[0.3,0.4,0.3]
)

# -------------------------
# Distance
# -------------------------

distance = np.clip(
    np.random.normal(5,3,N),
    0.5,
    20
).round(1)

# -------------------------
# Income
# -------------------------

income = np.random.choice(
    ["Low","Middle","High"],
    N,
    p=[0.45,0.40,0.15]
)

# -------------------------
# Previous Failures
# -------------------------

failures = np.random.choice(
    [0,1,2,3],
    N,
    p=[0.55,0.25,0.15,0.05]
)

# -------------------------
# Health
# -------------------------

health = np.random.choice(
    ["Poor","Fair","Good"],
    N,
    p=[0.15,0.35,0.50]
)

# -------------------------
# Extra Curricular
# -------------------------

extra = np.random.choice(
    ["Yes","No"],
    N,
    p=[0.60,0.40]
)

# ----------------------------------------------------
# Risk Score
# ----------------------------------------------------

risk_score = np.zeros(N)

risk_score += (100-attendance)*0.40
risk_score += (100-average)*0.30
risk_score += failures*8

risk_score += np.where(parent=="Low",10,0)
risk_score += np.where(parent=="Medium",4,0)

risk_score += np.where(income=="Low",6,0)

risk_score += np.where(health=="Poor",5,0)

risk_score += np.where(extra=="No",3,0)

risk_score += np.random.normal(0,4,N)

# ----------------------------------------------------
# Convert score to classes
# ----------------------------------------------------

risk = []

for score in risk_score:

    if score < 28:
        risk.append("Low")

    elif score < 52:
        risk.append("Medium")

    else:
        risk.append("High")

# ----------------------------------------------------
# DataFrame
# ----------------------------------------------------

df = pd.DataFrame({

    "Student_ID":student_ids,

    "Age":age,

    "Gender":gender,

    "Class_Level":class_level,

    "Attendance_Percentage":attendance,

    "Mathematics_Grade":math.round(1),

    "English_Grade":english.round(1),

    "Science_Grade":science.round(1),

    "Average_Grade":average.round(1),

    "Behaviour_Score":behaviour,

    "Parent_Involvement":parent,

    "Distance_to_School":distance,

    "Household_Income_Level":income,

    "Previous_Failures":failures,

    "Absence_Days":absence_days,

    "Health_Status":health,

    "Extracurricular_Participation":extra,

    "Dropout_Risk":risk

})

# ----------------------------------------------------
# Save Dataset
# ----------------------------------------------------

df.to_csv(
    "../data/raw/student_dropout_dataset.csv",
    index=False
)

print(df.head())

print("\nDataset Shape:",df.shape)

print("\nSaved Successfully.")