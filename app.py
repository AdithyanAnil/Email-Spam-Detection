
import streamlit as st
import pickle
import re
import nltk
import json

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧"
)

with st.sidebar:
    st.title("📊 Model Performance")

    with open( "metrics.json", "r") as f:
        metrics = json.load(f)

    st.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%")
    st.metric("Precision", f"{metrics['Precision'] * 100:.2f}%")
    st.metric("Recall", f"{metrics['Recall'] * 100:.2f}%")
    st.metric("F1 Score", f"{metrics['F1 Score'] * 100:.2f}%")

    st.divider()

    st.write("**Algorithm:** Multinomial Naive Bayes")
    st.write("**Feature Extraction:** TF-IDF")

st.title("📧 Email Spam Detection System")


email = st.text_area(
    "Enter your email message:",
    height=200,
    placeholder="Enter email content here..."
)

if st.button("Check Email"):

    if email.strip():

        processed_email = preprocess(email)

        prediction = model.predict([processed_email])[0]
        probability = model.predict_proba([processed_email])[0]

        if prediction == 1:
            st.error("⚠️ Spam Email Detected.")
        else:
            st.success("✅ This is Not Spam")

        st.write(
            "Spam Probability:",
            f"{probability[1] * 100:.2f}%"
        )

        st.progress(float(probability[1]))

    else:
        st.warning("Please enter an email message.")
