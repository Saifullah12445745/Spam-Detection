import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("spam_svm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("📩 Spam Detection App")
st.write("Enter a message to check whether it is Spam or Ham.")

msg = st.text_area("Enter Message:")

if st.button("Predict"):
    msg_tfidf = vectorizer.transform([msg])
    prediction = model.predict(msg_tfidf)

    if prediction[0] == 1:
        st.error("🚫 SPAM Message Detected!")
    else:
        st.success("✅ This is a HAM (Not Spam) Message")