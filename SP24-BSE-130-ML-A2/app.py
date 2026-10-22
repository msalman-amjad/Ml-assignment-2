import pickle
import pandas as pd
import streamlit as st

st.title("Prediction Systems")
choice = st.sidebar.radio("Choose a system", ["Titanic survival", "Heart disease risk"])

if choice == "Titanic survival":
    with open("titanic_model.pkl", "rb") as f:
        pack = pickle.load(f)

    st.header("Would this passenger survive?")
    p_class = st.selectbox("Passenger class", list(pack["le_class"].classes_))
    p_gender = st.selectbox("Gender", list(pack["le_gender"].classes_))
    p_sib = st.selectbox("Siblings / spouses aboard", list(pack["le_sibling"].classes_))
    p_port = st.selectbox("Port of embarkation", list(pack["le_port"].classes_))

    if st.button("Predict"):
        data = pd.DataFrame([[
            pack["le_class"].transform([p_class])[0],
            pack["le_gender"].transform([p_gender])[0],
            pack["le_sibling"].transform([p_sib])[0],
            pack["le_port"].transform([p_port])[0],
        ]], columns=["PClass", "Gender", "Sibling", "Embarked"])
        label = pack["le_survived"].inverse_transform(pack["model"].predict(data))[0]
        st.write("Prediction:", "Survived" if label == "Yes" else "Did not survive")

else:
    with open("heart_model.pkl", "rb") as f:
        pack = pickle.load(f)

    st.header("Heart disease risk")
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    exang = st.selectbox("Exercise induced angina", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    ca = st.selectbox("Major vessels coloured (0-3)", [int(v) for v in pack["le_ca"].classes_])

    if st.button("Predict"):
        data = pd.DataFrame([[
            chol,
            pack["le_exang"].transform([exang])[0],
            oldpeak,
            pack["le_ca"].transform([ca])[0],
        ]], columns=["chol", "exang", "oldpeak", "ca"])
        result = pack["model"].predict(data)[0]
        st.write("Prediction:", "Heart disease likely" if result == 1 else "Heart disease unlikely")
    st.caption("Student project, not medical advice.")
