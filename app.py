import streamlit as st
import pandas as pd
import joblib

# load saved model
model = joblib.load("titanic_model.pkl")

st.title("Titanic Survival Prediction")

# take user input
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1,2,3])
sex = st.radio("Sex", ["male","female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
fare = st.number_input("Fare Paid", 0, 500, 50)
embarked = st.selectbox("Port of Embarkation", ["C","Q","S"])

# make dataframe from user input
user_data = pd.DataFrame({
    "Pclass":[pclass],
    "Sex":[sex],
    "Age":[age],
    "SibSp":[sibsp],
    "Parch":[parch],
    "Fare":[fare],
    "Embarked":[embarked]
})

st.write("Your Input:")
st.write(user_data)

# button for prediction
if st.button("Predict Survival"):
    result = model.predict(user_data)[0]
    if result == 1:
        st.success("Passenger would SURVIVE")
    else:
        st.error("Passenger would NOT survive")
