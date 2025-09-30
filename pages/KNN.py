import tkinter as tk
import numpy as np
import joblib
import tensorflow as tf
from PIL import ImageTk, Image
import cv2
from PIL import Image
import streamlit as st
import os


st.sidebar.markdown("# KNN ❄️")

def get_fvalue(val):
    feature_dict = {"No":1,"Yes":2}
    for key,value in feature_dict.items():
        if val == key:
            return value

def get_value(val,my_dict):
    for key,value in my_dict.items():
        if val == key:
            return value

app_mode = st.sidebar.selectbox('Select Page',['KNN01','KNN01a','KNN_MNIST']) 

if app_mode=='KNN01':
    st.title("KNN01") 
    from pages.KNN1.KNN01 import *
    fig, ax = plt.subplots()
    plt.plot(nhom0[:,0],nhom0[:,1],'go')
    plt.plot(nhom1[:,0],nhom1[:,1], 'ro')
    plt.plot(nhom2[:,0],nhom2[:,1], 'bo')
    plt.legend([0,1,2])
    st.pyplot(fig)

    res = train_test_split(data, labels, 
                        train_size=0.8,
                        test_size=0.2,
                        random_state=1)

    train_data, test_data, train_labels, test_labels = res 
    knn = KNeighborsClassifier()
    knn.fit(train_data, train_labels)
    predicted = knn.predict(test_data)
    accuracy = accuracy_score(predicted, test_labels)
    st.write('Độ chính xác: %.0f%%' % (accuracy*100))

elif app_mode == 'KNN01a':
    st.title('KNN01a')
    from pages.KNN1.KNN01a import *
    fig, ax = plt.subplots()
    plt.plot(nhom0[:,0],nhom0[:,1],'go')
    plt.plot(nhom1[:,0],nhom1[:,1], 'ro')
    plt.plot(nhom2[:,0],nhom2[:,1], 'bo')
    plt.legend([0,1,2])
    st.pyplot(fig)
    res = train_test_split(data, labels, 
                        train_size=0.8,
                        test_size=0.2,
                        random_state=1)

    train_data, test_data, train_labels, test_labels = res 
    knn = KNeighborsClassifier()
    knn.fit(train_data, train_labels)
    predicted = knn.predict(test_data)
    accuracy = accuracy_score(predicted, test_labels)
    st.write('Độ chính xác: %.0f%%' % (accuracy*100))
    joblib.dump(knn, "knn.pkl")

elif app_mode == 'KNN_MNIST':
    st.title('Nhận dạng chữ số viết tay')

    knn = joblib.load('knn_digit.pkl')
    index = None
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    def create_digit_click():

        global index
        index = np.random.randint(0,9999, 100)
        digit = np.zeros((28*10, 28*10), np.uint8)
        k =  0
        for x in range(0, 10):
            for y in range(0, 10):
                digit[x*28:(x+1)*28, y*28:(y+1)*28] = X_test[index[k]]
                k = k+1
        cv2.imwrite('digit.jpg', digit)
        image = Image.open('digit.jpg')
        img = image.resize((280,280), Image.ANTIALIAS)
        return img
        

    def recognize_click():

        global index
        digit_data = np.zeros((100, 28, 28), np.uint8)
        for i in range(0, 100):
            digit_data[i] = X_test[index[i]]
        RESHAPED = 784 # 28*28
        digit_data = digit_data.reshape(100, RESHAPED)
        predicted = knn.predict(digit_data)
        k = 0
        ket_qua = ''
        for x in range(0, 10):
            for y in range(0, 10):
                ket_qua = ket_qua + '%3d' % predicted[k]
                k = k+1
            ket_qua = ket_qua  + '  \n'
        ket_qua = ket_qua[:-1]
        return ket_qua
    
    
    placeholder_image = st.container()
    
    create_btn = st.button('Create Digit')
    recognize_btn =  st.button('Recognize')    
    if create_btn:
        hinhanh = create_digit_click()
        placeholder_image.image(hinhanh, caption='Chữ số viết tay')  
        ketqua = recognize_click()
        f = open('result.txt', 'w')
        f.write(ketqua)
        f.close()
    if recognize_btn:
        image = Image.open('digit.jpg')
        img = image.resize((280,280), Image.ANTIALIAS)
        placeholder_image.image(img, caption='Chữ số viết tay')  
        f = open('result.txt', 'r')
        result = f.read()
        st.write(result)
        f.close()

    
        
            

    

    