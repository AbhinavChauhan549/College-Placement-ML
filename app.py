import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Load and preprocess dataset
df = pd.read_csv("CollegePlacement.csv")

# Encode categorical
le = LabelEncoder()
df['Internship_Experience'] = le.fit_transform(df['Internship_Experience'])
df['Placement'] = le.fit_transform(df['Placement'])

# Select features and target
X = df.drop(["Placement", "College_ID", "CGPA", "Communication_Skills"], axis=1)
y = df["Placement"]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model (KNN)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_scaled, y)

# Streamlit UI
st.title("🎓 College Placement Prediction")
st.write("Predict whether a student will get placed based on their profile using **KNN Model**")

# User input form
IQ = st.number_input("IQ", min_value=0.0, max_value=200.0)
Prev_Sem_Result = st.number_input("Previous Semester Result", min_value=0.0, max_value=10.0)
Academic_Performance = st.number_input("Academic Performance Score", min_value=0.0, max_value=100.0)
Internship_Experience = st.selectbox("Internship Experience", ["No", "Yes"])
Extra_Curricular_Score = st.number_input("Extra Curricular Score", min_value=0.0, max_value=10.0)
Projects_Completed = st.number_input("Projects Completed", min_value=0, max_value=20)

# Prepare input
input_df = pd.DataFrame({
    "IQ": [IQ],
    "Prev_Sem_Result": [Prev_Sem_Result],
    "Academic_Performance": [Academic_Performance],
    "Internship_Experience": [1 if Internship_Experience == "Yes" else 0],
    "Extra_Curricular_Score": [Extra_Curricular_Score],
    "Projects_Completed": [Projects_Completed]
})

# Scale input
input_scaled = scaler.transform(input_df)

# Predict
if st.button("Predict Placement"):
    pred = model.predict(input_scaled)[0]
    result = "✅ Placed" if pred == 1 else "❌ Not Placed"
    st.success(f"Prediction: {result}")
