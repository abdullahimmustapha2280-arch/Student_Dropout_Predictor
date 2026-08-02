#import the required libraries

import streamlit as st
import pandas as pd
import joblib
import os
import plotly.graph_objects as go

#Configure the Page
st.set_page_config(
    page_title="Student Dropout Risk Predictor",
    page_icon="🎓",
    layout="wide"
)

#load the pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "student_dropout_pipeline.pkl"
)

model = joblib.load(MODEL_PATH)

#Application Title
st.title("🎓 Student Dropout Risk Predictor")

st.markdown(
"""
Artificial Intelligence system for identifying
students at risk of dropping out based on

- Attendance
- Academic Performance
- Behaviour
- Parent Involvement
"""
)

#Create Three Columns
col1, col2, col3 = st.columns(3)

#Student Information
with col1:

    st.subheader("Student Information")

    age = st.slider(
        "Age",
        11,
        19,
        15
    )

    gender = st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    class_level = st.selectbox(
        "Class",
        [
            "JSS1",
            "JSS2",
            "JSS3",
            "SS1",
            "SS2",
            "SS3"
        ]
    )

#Academic Information
with col2:

    st.subheader("Academic Information")

    attendance = st.slider(
        "Attendance %",
        30.0,
        100.0,
        80.0
    )

    maths = st.slider(
        "Mathematics",
        20,
        100,
        70
    )

    english = st.slider(
        "English",
        20,
        100,
        70
    )

    science = st.slider(
        "Science",
        20,
        100,
        70
    )

    average = (
        maths +
        english +
        science
    ) / 3

#Additional Information
with col3:

    st.subheader("Additional Information")

    behaviour = st.slider(
        "Behaviour Score",
        20,
        100,
        70
    )

    parent = st.selectbox(
        "Parent Involvement",
        [
            "Low",
            "Medium",
            "High"
        ]
    )

    distance = st.slider(
        "Distance to School",
        0.5,
        20.0,
        5.0
    )

    income = st.selectbox(
        "Income",
        [
            "Low",
            "Middle",
            "High"
        ]
    )

    failures = st.slider(
        "Previous Failures",
        0,
        3,
        0
    )

    health = st.selectbox(
        "Health",
        [
            "Poor",
            "Fair",
            "Good"
        ]
    )

    extra = st.selectbox(
        "Extracurricular",
        [
            "Yes",
            "No"
        ]
    )

#Predict Button
if st.button("Predict Dropout Risk"):
    absence_days = int(
        (100 - attendance) * 220 / 100
    )

    student = pd.DataFrame({

        "Age": [age],

        "Gender": [gender],

        "Class_Level": [class_level],

        "Attendance_Percentage": [attendance],

        "Mathematics_Grade": [maths],

        "English_Grade": [english],

        "Science_Grade": [science],

        "Average_Grade": [average],

        "Behaviour_Score": [behaviour],

        "Parent_Involvement": [parent],

        "Distance_to_School": [distance],

        "Household_Income_Level": [income],

        "Previous_Failures": [failures],

        "Absence_Days": [absence_days],

        "Health_Status": [health],

        "Extracurricular_Participation": [extra]

    })

#Prediction
    prediction = model.predict(student)[0]

    probability = model.predict_proba(student).max()

#Risk Card
    if prediction == "Low":

        st.success(
            f"🟢 LOW RISK\n\nProbability: {probability:.2%}"
        )

    elif prediction == "Medium":

        st.warning(
            f"🟠 MEDIUM RISK\n\nProbability: {probability:.2%}"
        )

    else:

        st.error(
            f"🔴 HIGH RISK\n\nProbability: {probability:.2%}"
        )
    #Gauge Chart
    fig = go.Figure(go.Indicator(

        mode="gauge+number",

        value=probability*100,

        title={'text':"Risk Confidence"},

        gauge={

            'axis':{'range':[0,100]},

            'steps':[

                {'range':[0,40]},

                {'range':[40,70]},

                {'range':[70,100]}

            ]

        }

    ))

    st.plotly_chart(fig)

    #Teacher Recommendations
    st.subheader("Recommended Intervention")

    if prediction=="High":

        st.write("• Immediate counselling")

        st.write("• Parent conference")

        st.write("• Weekly attendance monitoring")

        st.write("• Academic mentoring")

    elif prediction=="Medium":

        st.write("• Monthly progress review")

        st.write("• Encourage extracurricular activities")

        st.write("• Parent engagement")

    else:

        st.write("• Continue monitoring")

        st.write("• Recognize good performance")

        st.write("• Encourage leadership activities")
    #1
    st.subheader("Why this prediction?")

    st.write("""
    The prediction was mainly influenced by:
    
    • Attendance Percentage
    
    • Average Grade
    
    • Previous Failures
    
    • Parent Involvement
    
    • Behaviour Score
    """)

    #2
    from src.recommendations import intervention

    for item in intervention(prediction):
        st.write("✅", item)


    #3
    #st.download_button(
     #   "Download Prediction Data",
      #  data=open(
       #    "exports/student_prediction.xlsx",
        #   "rb"
        #),
        #file_name="student_prediction.xlsx"
    #)

    #4
    st.metric("Total Students", 5000)
    st.metric("High Risk Students", 642)
    st.metric("Average Attendance", "79.3%")
    st.metric("Average Grade", "68.4")

    #5
    #ranking = df.sort_values(
       # "Risk_Probability",
        #ascending=False
    #)

    #st.dataframe(ranking.head(20))

    #6
#import plotly.express as px

#fig = px.line(
 #   attendance_history,
  #      x="Month",
   #     y="Attendance"
    #)

    #st.plotly_chart(fig)
