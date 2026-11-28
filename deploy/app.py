import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

st.set_page_config(page_title="T2D Risk Screening (XAI)", page_icon="🩺", layout="wide")

@st.cache_resource
def load():
    booster = xgb.Booster()
    booster.load_model("xgb_model.json")
    meta = json.load(open("meta.json"))
    explainer = shap.TreeExplainer(booster)
    return booster, meta, explainer

booster, meta, explainer = load()
THRESH, FEATS = meta["threshold"], meta["features"]

AGE = {1:"18-24",2:"25-29",3:"30-34",4:"35-39",5:"40-44",6:"45-49",7:"50-54",
       8:"55-59",9:"60-64",10:"65-69",11:"70-74",12:"75-79",13:"80+"}
EDU = {1:"Never attended / kindergarten",2:"Grades 1-8",3:"Grades 9-11",
       4:"High-school graduate",5:"Some college",6:"College graduate"}
INC = {1:"< $10k",2:"$10-15k",3:"$15-20k",4:"$20-25k",5:"$25-35k",6:"$35-50k",7:"$50-75k",8:"$75k+"}
GEN = {1:"Excellent",2:"Very good",3:"Good",4:"Fair",5:"Poor"}

st.title("Type 2 Diabetes Risk Screening with Explainable AI")
st.warning("Educational demo trained on 2015 CDC BRFSS survey data. It is NOT a medical diagnosis. "
           "Consult a doctor for any health decision.")

def yn(label, key):
    return 1.0 if st.selectbox(label, ["No", "Yes"], key=key) == "Yes" else 0.0

with st.form("f"):
    c1, c2, c3 = st.columns(3)
    with c1:
        HighBP = yn("High blood pressure (told by a professional)", "bp")
        HighChol = yn("High cholesterol", "chol")
        CholCheck = yn("Cholesterol checked in last 5 years", "cc")
        BMI = st.number_input("BMI", 12.0, 98.0, 27.0, 0.5)
        Smoker = yn("Smoked 100+ cigarettes in lifetime", "sm")
        Stroke = yn("Ever had a stroke", "st")
        HeartDiseaseorAttack = yn("Heart disease or heart attack", "hd")
    with c2:
        PhysActivity = yn("Physical activity in last 30 days", "pa")
        Fruits = yn("Eats fruit daily", "fr")
        Veggies = yn("Eats vegetables daily", "ve")
        HvyAlcoholConsump = yn("Heavy alcohol consumption", "al")
        AnyHealthcare = yn("Has health coverage", "hc")
        NoDocbcCost = yn("Skipped doctor because of cost", "nd")
        DiffWalk = yn("Difficulty walking / climbing stairs", "dw")
    with c3:
        GenHlth = float(st.selectbox("General health", list(GEN), format_func=GEN.get, index=2))
        MentHlth = float(st.slider("Days of poor mental health (last 30)", 0, 30, 0))
        PhysHlth = float(st.slider("Days of poor physical health (last 30)", 0, 30, 0))
        Sex = 1.0 if st.selectbox("Sex", ["Female", "Male"]) == "Male" else 0.0
        Age = float(st.selectbox("Age group", list(AGE), format_func=AGE.get, index=7))
        Education = float(st.selectbox("Education", list(EDU), format_func=EDU.get, index=3))
        Income = float(st.selectbox("Income", list(INC), format_func=INC.get, index=4))
    go = st.form_submit_button("Predict")

if go:
    vals = dict(HighBP=HighBP, HighChol=HighChol, CholCheck=CholCheck, BMI=BMI, Smoker=Smoker,
                Stroke=Stroke, HeartDiseaseorAttack=HeartDiseaseorAttack, PhysActivity=PhysActivity,
                Fruits=Fruits, Veggies=Veggies, HvyAlcoholConsump=HvyAlcoholConsump,
                AnyHealthcare=AnyHealthcare, NoDocbcCost=NoDocbcCost, GenHlth=GenHlth,
                MentHlth=MentHlth, PhysHlth=PhysHlth, DiffWalk=DiffWalk, Sex=Sex, Age=Age,
                Education=Education, Income=Income)
    X = pd.DataFrame([vals])[FEATS]          # same column order as training
    prob = float(booster.predict(xgb.DMatrix(X))[0])
    flag = prob >= THRESH
    a, b = st.columns(2)
    a.metric("Model score", f"{prob:.3f}")
    b.metric("Decision at threshold %.3f" % THRESH, "Higher risk - consider screening" if flag else "Lower risk")
    st.caption("The score is a model ranking score, not a calibrated probability of having diabetes "
               "(the model was trained with class weighting).")
    sv = explainer(X)
    st.subheader("Why this result? (SHAP explanation)")
    fig = plt.figure()
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("Red bars push the score up, blue bars push it down. Units are log-odds.")
