
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


df = pd.read_csv("spamham.csv", encoding="latin1")

X = df["email"]
y = df["type"]


vectorizer = TfidfVectorizer(stop_words="english")
X_vectorized = vectorizer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)


model = MultinomialNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


st.title("Spam Email Classifier")

st.metric("Model Accuracy", f"{accuracy*100:.2f}%")

st.write("Enter an email message to classify it as Spam or Ham.")

email_text = st.text_area("Email Text")

if st.button("Predict"):

    if email_text.strip() == "":
        st.warning("Please enter an email message.")
    else:
        email_vector = vectorizer.transform([email_text])

        prediction = model.predict(email_vector)[0]

        if prediction.lower() == "spam":
            st.error(" Spam Email")
        else:
            st.success("Ham (Not Spam)")