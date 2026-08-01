# 🎓 Student Dropout Risk Predictor Based on Attendance and Academic Performance in Secondary Schools

## 📖 Project Overview

The **Student Dropout Risk Predictor** is an Artificial Intelligence (AI) and Machine Learning (ML) system designed to identify secondary school students who are at risk of dropping out. The system analyzes student attendance records, academic performance, behavioural characteristics, parental involvement, and other socio-economic factors to classify students into one of three risk categories:

* 🟢 **Low Risk**
* 🟠 **Medium Risk**
* 🔴 **High Risk**

The primary objective of this project is to provide an **Early Warning System (EWS)** that enables school administrators, teachers, counselors, and parents to identify vulnerable students early and implement appropriate intervention strategies before dropout occurs.

---

# 🎯 Objectives

The objectives of this project are to:

* Develop a machine learning model capable of predicting student dropout risk.
* Generate a realistic synthetic dataset representing secondary school students.
* Perform comprehensive exploratory data analysis (EDA).
* Compare multiple machine learning classification algorithms.
* Optimize the best-performing model using hyperparameter tuning.
* Deploy the trained model using a Streamlit web application.
* Provide explainable AI (XAI) to improve transparency.
* Support data-driven educational decision-making.

---

# 🚀 Key Features

* Synthetic dataset containing over **5,000 student records**
* Automated data preprocessing pipeline
* Missing value handling
* Duplicate removal
* Outlier detection
* One-Hot Encoding
* Feature Scaling
* Exploratory Data Analysis (EDA)
* Multiple Machine Learning Algorithms
* Hyperparameter Optimization using GridSearchCV
* Feature Importance Analysis
* Explainable AI (SHAP-ready)
* Interactive Streamlit Dashboard
* Prediction Probability
* Teacher Intervention Recommendations
* Export Predictions to Excel
* REST API (Flask)
* Model Persistence using Joblib

---

# 🧠 Machine Learning Algorithms Implemented

The following supervised learning algorithms were implemented and compared:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)
* Gradient Boosting Classifier

The best-performing model was selected based on evaluation metrics and optimized using **GridSearchCV**.

---

# 📊 Dataset Description

The project uses a realistic synthetic dataset containing **5,000 students**.

Each student record contains the following attributes:

| Feature                       | Description                 |
| ----------------------------- | --------------------------- |
| Student_ID                    | Unique student identifier   |
| Age                           | Student age                 |
| Gender                        | Male/Female                 |
| Class_Level                   | JSS1–SS3                    |
| Attendance_Percentage         | Attendance percentage       |
| Mathematics_Grade             | Mathematics score           |
| English_Grade                 | English score               |
| Science_Grade                 | Science score               |
| Average_Grade                 | Mean academic score         |
| Behaviour_Score               | Student behaviour rating    |
| Parent_Involvement            | Low / Medium / High         |
| Distance_to_School            | Distance in kilometres      |
| Household_Income_Level        | Low / Middle / High         |
| Previous_Failures             | Number of previous failures |
| Absence_Days                  | Total days absent           |
| Health_Status                 | Poor / Fair / Good          |
| Extracurricular_Participation | Yes / No                    |
| Dropout_Risk                  | Low / Medium / High         |

---

# 🛠 Technologies Used

### Programming Language

* Python 3.11+

### Libraries

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* Streamlit
* Plotly
* Joblib
* Flask
* SHAP (optional)

### Development Environment

* PyCharm
* Jupyter Notebook

---

# 📂 Project Structure

```text
Student_Dropout_Predictor/

│
├── app.py
├── predict.py
├── api.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── screenshots/
│
├── exports/
│
└── src/
    ├── dataset_generator.py
    ├── preprocessing.py
    ├── train_pipeline.py
    ├── evaluation.py
    ├── recommendations.py
    ├── explainability.py
```

---

# ⚙ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/student-dropout-predictor.git
```

Navigate into the project directory:

```bash
cd Student_Dropout_Predictor
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶ Running the Project

## Generate Dataset

```bash
python src/dataset_generator.py
```

---

## Data Preprocessing

```bash
python src/preprocessing.py
```

---

## Train the Model

```bash
python src/train_pipeline.py
```

---

## Evaluate the Model

```bash
python src/evaluation.py
```

---

## Launch the Streamlit Application

```bash
streamlit run app.py
```

---

# 📈 Model Evaluation

The trained model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC Curve
* ROC-AUC
* Confusion Matrix
* Classification Report
* Cross Validation

---

# 📊 Exploratory Data Analysis

The notebook includes:

* Attendance Distribution
* Grade Distribution
* Correlation Heatmap
* Dropout Risk Distribution
* Attendance vs Average Grade
* Boxplots
* Histograms
* Pairplots
* Feature Importance

---

# 🤖 Example Prediction

### Student Information

Attendance Percentage:

```
58%
```

Average Grade:

```
45
```

Previous Failures:

```
3
```

Parent Involvement:

```
Low
```

Prediction:

```
🔴 High Risk
```

Probability:

```
94%
```

Recommended Intervention:

* Immediate counselling
* Parent meeting
* Weekly attendance monitoring
* Academic mentoring

---

# 💡 Practical Applications

This system can be used by:

* Secondary Schools
* School Administrators
* Teachers
* Guidance and Counselling Units
* Ministries of Education
* Educational Researchers
* NGOs supporting education

---

# 🔮 Future Improvements

Potential enhancements include:

* Real-time attendance synchronization
* Student login portal
* Teacher login portal
* Parent notification system
* SMS and Email alerts
* Mobile application
* Cloud deployment
* Deep Learning models
* Multi-school analytics dashboard
* Time-series attendance prediction
* Integration with School Management Systems

---

# 📚 Project Significance

This project demonstrates how Artificial Intelligence and Machine Learning can support educational institutions by providing early identification of students at risk of dropping out. Early intervention can improve retention rates, academic performance, and overall student success.

---

# 👨‍💻 Author

**Abdullahi Muhammad Mustapha**

FE/25/9768302871


Artificial Intelligence | Machine Learning | Data Science | Python Developer

---


# 🙏 Acknowledgements

Special appreciation to:

* Entire 3MTT Community, Nigerian government and  3MTT mentors
* The Python open-source community
* The Scikit-learn development team
* The Streamlit community
* The Data Science and Machine Learning communities

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub and sharing it with others interested in AI for Education.
