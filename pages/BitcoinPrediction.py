import streamlit as st
import cv2 
import joblib


st.sidebar.markdown("# Bitcoin Prediction ❄️")

def get_fvalue(val):
    feature_dict = {"No":1,"Yes":2}
    for key,value in feature_dict.items():
        if val == key:
            return value

def get_value(val,my_dict):
    for key,value in my_dict.items():
        if val == key:
            return value

app_mode = st.sidebar.selectbox('Select Page',['Bitcoin Prediction']) 
if app_mode=='Bitcoin Prediction': 
    st.title("Bitcoin Prediction") 
    from pages.BitcoinPredictionRNN1.main import *