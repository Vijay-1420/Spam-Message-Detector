
import streamlit as st
import pickle

# Load saved model and vectorizer
model = pickle.load(open('spam_model.pkl', 'rb'))
cv = pickle.load(open('vectorizer.pkl', 'rb'))

# Website title
st.title("Spam Message Detector")

# Input box
input_sms = st.text_area("Enter the message")

# Prediction button
if st.button("Predict"):

    transformed_sms = cv.transform([input_sms])

    prediction = model.predict(transformed_sms)

    if prediction[0] == 1:
        st.header("Spam Message")
    else:
        st.header("Not Spam")
