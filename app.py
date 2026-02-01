import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from sentiment_model import train_model

st.set_page_config(page_title="Movie Sentiment Analysis", layout="wide")

st.title("🎬 Movie Review Sentiment Analysis Dashboard")
st.write("Enter **one movie review per line**")

# Download dataset ONCE in cloud
@st.cache_resource
def setup():
    nltk.download("movie_reviews")
    return train_model()

model, vectorizer = setup()

reviews_text = st.text_area(
    "Example:\nAmazing movie\nWorst movie ever\nLoved the acting",
    height=200
)

if st.button("Analyze Reviews"):
    reviews = [r.strip() for r in reviews_text.split("\n") if r.strip()]

    if not reviews:
        st.warning("Please enter at least one review.")
    else:
        X = vectorizer.transform(reviews)
        predictions = model.predict(X)

        df = pd.DataFrame({
            "Review": reviews,
            "Sentiment": ["Positive 😊" if p == "pos" else "Negative 😠" for p in predictions]
        })

        st.subheader("📄 Review-wise Sentiment")
        st.dataframe(df, use_container_width=True)

        counts = df["Sentiment"].value_counts()

        st.subheader("📊 Sentiment Distribution")

        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax)
        ax.set_ylabel("Number of Reviews")
        st.pyplot(fig)

        fig2, ax2 = plt.subplots()
        counts.plot(kind="pie", autopct="%1.1f%%", ax=ax2)
        ax2.set_ylabel("")
        st.pyplot(fig2)

        st.subheader("📌 Overall Sentiment")
        if counts.get("Positive 😊", 0) > counts.get("Negative 😠", 0):
            st.success("Overall Sentiment: POSITIVE 🎉")
        else:
            st.error("Overall Sentiment: NEGATIVE ⚠️")
