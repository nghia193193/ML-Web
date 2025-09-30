import streamlit as st

st.sidebar.markdown("# Hồi quy ❄️")

def get_fvalue(val):
    feature_dict = {"No":1,"Yes":2}
    for key,value in feature_dict.items():
        if val == key:
            return value

def get_value(val,my_dict):
    for key,value in my_dict.items():
        if val == key:
            return value

app_mode = st.sidebar.selectbox('Select Page',['Hồi quy tuyến tính','Hồi quy đa thức 01','Hồi quy đa thức 02']) 

if app_mode=='Hồi quy tuyến tính':
    st.title("Dự đoán cân nặng theo chiều cao") 
    from pages.Hoiquy1.Bai02_hoiquytuyentinh import *
    fig, ax = plt.subplots()
    # fit the model by Linear Regression
    regr = linear_model.LinearRegression()
    regr.fit(X, y) # in scikit-learn, each sample is one row
    # Compare two results
    st.write("scikit-learn’s solution : w_1 = ", regr.coef_[0], "w_0 = ", regr.intercept_)
    y_mu = regr.predict(X)
    loss = mean_squared_error(y, y_mu)
    st.write(loss)
    X = X[:,0] # (slicing) cắt mảng 2 chiều ---> x[row_id, column_id]. x[:,0] tra ve 1 mang 1 chieu ma lay tat ca cac hang co chi so 0 cua X 
    plt.plot(X, y, 'ro', color = 'red')
    a = regr.coef_[0]
    b = regr.intercept_
    x1 = X[0]
    y1 = a*x1 + b
    x2 = X[12]
    y2 = a*x2 + b
    plt.plot([x1, x2], [y1, y2])
    st.pyplot(fig)

    x_0 = st.text_input('Nhập chiều cao(cm):')
    if st.button('Dự đoán'):
        y_dd = a*float(x_0) + b
        y_0 = st.write('Cân nặng dự đoán: %.4f kg' % y_dd)

elif app_mode == 'Hồi quy đa thức 01':
    st.title('Hồi quy đa thức 01')    
    from pages.Hoiquy1.Bai01 import *
    fig, ax = plt.subplots()
    # Khởi tạo bộ tạo số ngẫu nhiên
    np.random.seed(100)

    X_true = np.linspace(0,5,51)
    y_true = 3*(X_true-2)*(X_true-3)*(X_true-4)
    X = np.random.rand(N,1)*5
    y = 3*(X-2)*(X-3)*(X-4) + 10*np.random.randn(N,1)

    X_test = (np.random.rand(N_test, 1) - 1/8)*10
    y_test = 3*(X_test-2)*(X_test-3)*(X_test-4) + 10*np.random.randn(N_test,1)
    plt.plot(X,y,'ro',markersize = 3)
    plt.plot(X_true,y_true,'y')

    poly_features = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly_features.fit_transform(X)
    lin_reg = LinearRegression()
    lin_reg.fit(X_poly, y)

    st.write(lin_reg.intercept_, lin_reg.coef_)
    w0 = lin_reg.intercept_[0]
    w1 = lin_reg.coef_[0,0]
    w2 = lin_reg.coef_[0,1]

    y_predict = w0 + w1*X_true + w2*X_true**2
    plt.plot(X_true, y_predict, 'b')

    # Tính sai số trên tập test
    X_test_poly = poly_features.fit_transform(X_test)
    y_test_predict = lin_reg.predict(X_test_poly)
    mse_test = mean_squared_error(y_test, y_test_predict)
    rmse_test = np.sqrt(mse_test)
    st.write('Sai số bình phương trung bình - test:')
    st.write('%.4f' % rmse_test)
    st.write('y_true - yellow')
    st.write('y_predict - blue')
    st.pyplot(fig)

elif app_mode == 'Hồi quy đa thức 02':
    st.title('Hồi quy đa thức 02')    
    from pages.Hoiquy1.Bai02 import *
    fig, ax = plt.subplots()
    # Khởi tạo bộ tạo số ngẫu nhiên
    np.random.seed(100)

    X_true = np.linspace(0,5,51)
    y_true = 3*(X_true-2)*(X_true-3)*(X_true-4)
    X = np.random.rand(N,1)*5
    y = 3*(X-2)*(X-3)*(X-4) + 10*np.random.randn(N,1)

    X_test = (np.random.rand(N_test, 1) - 1/8)*10
    y_test = 3*(X_test-2)*(X_test-3)*(X_test-4) + 10*np.random.randn(N_test,1)
    plt.plot(X,y,'ro',markersize = 3)
    plt.plot(X_true,y_true,'y')

    poly_features = PolynomialFeatures(degree=4, include_bias=False)
    X_poly = poly_features.fit_transform(X)
    lin_reg = LinearRegression()
    lin_reg.fit(X_poly, y)

    st.write(lin_reg.intercept_, lin_reg.coef_)
    w0 = lin_reg.intercept_[0]
    w1 = lin_reg.coef_[0,0]
    w2 = lin_reg.coef_[0,1]
    w3 = lin_reg.coef_[0,2]
    w4 = lin_reg.coef_[0,3]

    y_predict = w0 + w1*X_true + w2*X_true**2 + w3*X_true**3 + w4*X_true**4
    plt.plot(X_true, y_predict, 'b')

    # Tính sai số trên tập test
    X_test_poly = poly_features.fit_transform(X_test)
    y_test_predict = lin_reg.predict(X_test_poly)
    mse_test = mean_squared_error(y_test, y_test_predict)
    rmse_test = np.sqrt(mse_test)
    st.write('Sai số bình phương trung bình - test:')
    st.write('%.4f' % rmse_test)
    st.write('y_true - yellow')
    st.write('y_predict - blue')
    st.pyplot(fig)