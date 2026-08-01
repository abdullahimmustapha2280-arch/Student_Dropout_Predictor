"""
Student Dropout Predictor
Model Training Script
"""
#Import Libraries
import os
import joblib
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.svm import SVC

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score

#Load Dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "processed_student_dropout.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

df = pd.read_csv(DATA_PATH)

print(df.head())

#Separate Features and Target

X = df.drop("Dropout_Risk", axis=1)

y = df["Dropout_Risk"]

#Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

#Scale Features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

joblib.dump(

    scaler,

    os.path.join(MODEL_DIR,"scaler.pkl")

)

#Define Models
models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(random_state=42),

    "Support Vector Machine":
        SVC(probability=True, random_state=42),

    "KNN":
        KNeighborsClassifier(),

    "Gradient Boosting":
        GradientBoostingClassifier(random_state=42)

}

#Train All Models
results = {}

trained_models = {}

for name, model in models.items():

    print("="*60)

    print(name)

    model.fit(X_train,y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test,prediction)

    cv = cross_val_score(

        model,

        X_train,

        y_train,

        cv=5,

        scoring="accuracy"

    )

    results[name] = {

        "Accuracy":accuracy,

        "CV Mean":cv.mean()

    }

    trained_models[name]=model

    print("Accuracy:",round(accuracy,4))

    print("Cross Validation:",round(cv.mean(),4))

#Compare Models
results_df = pd.DataFrame(results).T

results_df = results_df.sort_values(

    by="Accuracy",

    ascending=False

)

print(results_df)

#Plot Model Comparison
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

results_df["Accuracy"].plot(

    kind="bar",

    color="steelblue"

)

plt.ylabel("Accuracy")

plt.title("Machine Learning Model Comparison")

plt.xticks(rotation=30)

plt.show()

#Select the Best Model
best_model_name = results_df.index[0]

best_model = trained_models[best_model_name]

print("Best Model:",best_model_name)
