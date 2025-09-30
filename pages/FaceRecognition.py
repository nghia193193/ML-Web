import streamlit as st
import cv2 
import joblib


st.sidebar.markdown("# Face Recognition ❄️")

detector = cv2.FaceDetectorYN.create(
    "pages/NhanDangKhuonMat1/face_detection_yunet_2022mar.onnx",    
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)
detector.setInputSize((320, 320))   


recognizer = cv2.FaceRecognizerSF.create(
            "pages/NhanDangKhuonMat1/face_recognition_sface_2021dec.onnx","")    

svc = joblib.load('pages/NhanDangKhuonMat1/svc.pkl') 
mydict = ['BanNinh','BanThanh','ThayDuc']

ftypes = ['jpg','tif','bmp', 'gif', 'png']
image_path = 'pages/NhanDangKhuonMat1/test/' 
upload_image = st.file_uploader("Choose image",type=ftypes)
if upload_image is not None:
    st.image(upload_image)
    image_path += upload_image.name
    global imgin
    imgin = cv2.imread(image_path,cv2.IMREAD_COLOR)


recognize_btn =  st.button('Recognize')    

if recognize_btn:
    
    faces = detector.detect(imgin)
    face_align = recognizer.alignCrop(imgin, faces[1][0])
    face_feature = recognizer.feature(face_align)
    test_prediction = svc.predict(face_feature)

    result = mydict[test_prediction[0]]
    st.header(result)



    

