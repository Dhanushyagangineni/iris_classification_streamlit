# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 22:10:14 2026

@author: dhanu
"""

import streamlit as st
import joblib

logistic_model=joblib.load("logistic_model.pkl")
naive_bayes_model=joblib.load("Naivebayes_model.pkl")
knn_model=joblib.load("knn_model.pkl")
scaler=joblib.load("knn_scaler.pkl")

st.title("IRIS FLOWER PREDICTION")
st.subheader("Iris Flower Classification 🌸")
st.write("Enter the flower measurements below to predict the species")

model_name=st.selectbox(
    "choose your ml algorithm",
    ["Logistic Regression","Naive Bayes","KNN"]
    )
st.subheader("Flower Measurements")
sepal_length=st.number_input("enter sepal length")
st.write("sepal length:",sepal_length)
sepal_width=st.number_input("Enter sepal width")
st.write("sepal width:",sepal_width)
petal_length=st.number_input("Enter Petal length")
st.write("petal_length:",petal_length)
petal_width=st.number_input("Enter petal width")
st.write("petal width:",petal_width)

sepal_details=sepal_length * sepal_width
petal_details=petal_length *petal_width

input_data=[[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width,
    sepal_details,
    petal_details
    ]]
if st.button("Predict"):
    if model_name=="Logistic Regression":
        prediction=logistic_model.predict(input_data)
    elif model_name=="Naive Bayes":
        prediction=naive_bayes_model.predict(input_data)
    elif model_name=="KNN":
        input_scaled=scaler.transform(input_data)
        prediction=knn_model.predict(input_scaled)
    flower_names = {
            0: "Setosa",
            1: "Versicolor",
            2: "Virginica"
    }
    st.success(f" 🌸 predicted species: {flower_names[int(prediction[0])]}")


    
    
    
    


