import os
import joblib
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (

    OneHotEncoder,
    StandardScaler

)

from sklearn.impute import SimpleImputer

from sklearn.model_selection import (

    train_test_split,
    GridSearchCV

)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

#Load Dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA = os.path.join(

    BASE_DIR,

    "data",

    "raw",

    "student_dropout_dataset.csv"

)

df = pd.read_csv(DATA)

#Drop Student_ID
df = df.drop("Student_ID", axis=1)

#Separate Features
X = df.drop("Dropout_Risk", axis=1)

y = df["Dropout_Risk"]

#Detect Column Types
categorical_features = X.select_dtypes(

    include="object"

).columns.tolist()

numerical_features = X.select_dtypes(

    exclude="object"

).columns.tolist()

print(categorical_features)

print(numerical_features)

#Numeriacical Pipelining
numeric_pipeline = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(strategy="median")

        ),

        (

            "scaler",

            StandardScaler()

        )

    ]

)

#Categorical Pipeline
categorical_pipeline = Pipeline(

    steps=[

        (

            "imputer",

            SimpleImputer(

                strategy="most_frequent"

            )

        ),

        (

            "encoder",

            OneHotEncoder(

                handle_unknown="ignore"

            )

        )

    ]

)

#Combine Pipelines

preprocessor = ColumnTransformer(

    transformers=[

        (

            "num",

            numeric_pipeline,

            numerical_features

        ),

        (

            "cat",

            categorical_pipeline,

            categorical_features

        )

    ]

)

#Build the Full ML Pipeline
pipeline = Pipeline(

    steps=[

        (

            "preprocessor",

            preprocessor

        ),

        (

            "classifier",

            RandomForestClassifier(

                random_state=42

            )

        )

    ]

)

#Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

#Hyperparameter Tuning
parameters = {

    "classifier__n_estimators":[

        100,
        200

    ],

    "classifier__max_depth":[

        10,
        20,
        None

    ],

    "classifier__min_samples_split":[

        2,
        5

    ]

}

#Grid Search
grid = GridSearchCV(

    pipeline,

    parameters,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid.fit(

    X_train,

    y_train

)
#Best Model
best_pipeline = grid.best_estimator_

print(grid.best_params_)

print(grid.best_score_)

#Evaluate
prediction = best_pipeline.predict(X_test)

accuracy = accuracy_score(

    y_test,

    prediction

)

print()

print("Accuracy:", accuracy)

#Save the Pipeline
MODEL_DIR = os.path.join(

    BASE_DIR,

    "models"

)

os.makedirs(

    MODEL_DIR,

    exist_ok=True

)

joblib.dump(

    best_pipeline,

    os.path.join(

        MODEL_DIR,

        "student_dropout_pipeline.pkl"

    )

)

print()

print("Pipeline Saved Successfully.")



