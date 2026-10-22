import os
import pickle
import pandas as pd
# pyrefly: ignore[missing-import]
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="ML Assignment 2")
st.title("Machine Learning Assignment 2")

tab_one, tab_two = st.tabs(["Titanic survival", "Heart disease"])

with tab_one:
    with open(os.path.join(BASE_DIR, "titanic_model.pkl"), "rb") as f:
        saved = pickle.load(f)
    enc = saved["encoders"]

    pclass = st.selectbox("Passenger class", list(enc["PClass"].classes_), key="a1")
    gender = st.radio("Gender", list(enc["Gender"].classes_), horizontal=True, key="a2")
    sibling = st.selectbox("Siblings / spouses aboard", list(enc["Sibling"].classes_), key="a3")
    port = st.selectbox("Port of embarkation", list(enc["Embarked"].classes_), key="a4")

    if st.button("Predict survival", key="a5"):
        row = pd.DataFrame({
            "PClass": enc["PClass"].transform([pclass]),
            "Gender": enc["Gender"].transform([gender]),
            "Sibling": enc["Sibling"].transform([sibling]),
            "Embarked": enc["Embarked"].transform([port]),
        })
        out = saved["model"].predict(row)
        if enc["Survived"].inverse_transform(out)[0] == "Yes":
            st.success("This passenger would have survived.")
        else:
            st.error("This passenger would not have survived.")

with tab_two:
    with open(os.path.join(BASE_DIR, "heart_model.pkl"), "rb") as f:
        saved_h = pickle.load(f)
    cp_names = {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"}

    age = st.slider("Age", 20, 90, 50, key="b1")
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True, key="b2")
    cp = st.selectbox("Chest pain type", list(cp_names.keys()), format_func=lambda k: cp_names[k], key="b3")
    thalach = st.slider("Maximum heart rate achieved", 70, 210, 150, key="b4")

    if st.button("Check heart disease risk", key="b5"):
        row = pd.DataFrame({
            "age": [age],
            "sex": [1 if sex == "Male" else 0],
            "cp": saved_h["cp_encoder"].transform([cp]),
            "thalach": [thalach],
        })
        out = saved_h["model"].predict(row)
        if out[0] == 1:
            st.error("Heart disease is likely.")
        else:
            st.success("Heart disease is unlikely.")
    st.caption("Student project, not medical advice.")
