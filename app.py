import streamlit as st
import pickle
import re
from collections import Counter

# Load trained model
with open("models/subject_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="AI Subject Identifier",
    page_icon="📚",
    layout="centered"
)

# Application title
st.title("📚 AI-Based Automatic Subject Identifier")

st.write(
    "Enter a paragraph and our Machine Learning model "
    "will identify its subject automatically."
)

st.divider()

# Text input
user_text = st.text_area(
    "Enter Your Paragraph",
    placeholder="Example: Python is a programming language...",
    height=180
)

# Prediction button
if st.button("Identify Subject", use_container_width=True):

    if len(user_text.strip()) < 10:
        st.warning("Please enter a meaningful paragraph.")

    else:
        # Preprocessing
        cleaned_text = re.sub(
            r"[^a-zA-Z\s]",
            " ",
            user_text.lower()
        )

        # Convert text into numerical features
        text_vector = vectorizer.transform([cleaned_text])

        # Prediction
        prediction = model.predict(text_vector)[0]

        # Confidence score
        probabilities = model.predict_proba(text_vector)[0]
        confidence = max(probabilities) * 100

        # Display result
        st.success("Subject Identified Successfully!")

        st.subheader("Prediction Result")

        st.markdown(f"### 📖 Subject: {prediction}")

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        # Important keywords
        words = cleaned_text.split()

        common_words = Counter(words).most_common(5)

        st.subheader("Important Words")

        st.write(", ".join(word for word, count in common_words))

        st.info(
            "Note: Confidence is the model's estimated probability, "
            "not a guarantee that the prediction is correct."
        )

# Footer
st.divider()

st.caption(
    "Developed using Python, NLP, TF-IDF and Machine Learning."
)