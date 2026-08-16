import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud


# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Product Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================

st.title("🛍️ Product Review Sentiment Analyzer")

st.write(
    "An NLP-based application for analyzing product reviews "
    "using sentiment analysis."
)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("data/processed_reviews.csv")
# Load trained ML model
model = joblib.load("models/best_sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📌 Navigation")

option = st.sidebar.selectbox(
    "Choose an option",
    [
        "Dashboard",
        "Analyze Review"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if option == "Dashboard":

    st.header("📊 Sentiment Dashboard")

    # Summary numbers
    total_reviews = len(df)
    positive_reviews = len(df[df["sentiment"] == "Positive"])
    negative_reviews = len(df[df["sentiment"] == "Negative"])
    neutral_reviews = len(df[df["sentiment"] == "Neutral"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", total_reviews)
    col2.metric("Positive 😊", positive_reviews)
    col3.metric("Negative 😞", negative_reviews)
    col4.metric("Neutral 😐", neutral_reviews)


    # --------------------------------------
    # SENTIMENT CHART
    # --------------------------------------

    st.subheader("Sentiment Distribution")

    sentiment_counts = df["sentiment"].value_counts()

    fig, ax = plt.subplots()

    sentiment_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Product Review Sentiment Distribution")

    st.pyplot(fig)


    # --------------------------------------
    # RATING DISTRIBUTION
    # --------------------------------------

    st.subheader("⭐ Rating Distribution")

    rating_counts = df["rating"].value_counts().sort_index()

    fig2, ax2 = plt.subplots()

    rating_counts.plot(
        kind="bar",
        ax=ax2
    )

    ax2.set_xlabel("Rating")
    ax2.set_ylabel("Number of Reviews")
    ax2.set_title("Product Rating Distribution")

    st.pyplot(fig2)


    # --------------------------------------
    # WORD CLOUD
    # --------------------------------------

    st.subheader("☁️ Most Common Words")

    all_reviews = " ".join(
        df["clean_review"].astype(str)
    )

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="white"
    ).generate(all_reviews)

    fig3, ax3 = plt.subplots(figsize=(12, 6))

    ax3.imshow(
        wordcloud,
        interpolation="bilinear"
    )

    ax3.axis("off")

    st.pyplot(fig3)


# ==========================================
# ANALYZE INDIVIDUAL REVIEW
# ==========================================

elif option == "Analyze Review":

    st.header("🔍 Analyze a Product Review")

    review = st.text_area(
        "Enter your product review:",
        placeholder="Example: The product quality is excellent!"
    )

    if st.button("Analyze Review"):

        if review.strip() == "":
            st.warning("Please enter a review.")

        else:

            # ==============================
            # ML MODEL PREDICTION
            # ==============================

            review_clean = review.lower()

            review_clean = re.sub(
                r"http\S+|www\S+",
                "",
                review_clean
            )

            review_clean = re.sub(
                r"[^a-zA-Z\s]",
                "",
                review_clean
            )

            # Convert review to TF-IDF
            review_vector = vectorizer.transform(
                [review_clean]
            )

            # Predict sentiment
            ml_prediction = model.predict(
                review_vector
            )[0]


            # ==============================
            # VADER SENTIMENT
            # ==============================

            analyzer = SentimentIntensityAnalyzer()

            score = analyzer.polarity_scores(
                review
            )

            compound = score["compound"]


            if compound >= 0.05:
                vader_sentiment = "Positive 😊"

            elif compound <= -0.05:
                vader_sentiment = "Negative 😞"

            else:
                vader_sentiment = "Neutral 😐"


            # ==============================
            # DISPLAY RESULTS
            # ==============================

            st.subheader("🤖 ML Model Prediction")

            if ml_prediction == "Positive":
                st.success(
                    "ML Prediction: Positive 😊"
                )
            else:
                st.error(
                    "ML Prediction: Negative 😞"
                )


            st.subheader("📊 VADER Analysis")

            st.info(
                f"VADER Sentiment: {vader_sentiment}"
            )

            st.write(
                f"VADER Score: **{compound:.4f}**"
            )


            # Detailed VADER scores

            st.subheader("Sentiment Scores")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Positive",
                f"{score['pos']:.2f}"
            )

            col2.metric(
                "Neutral",
                f"{score['neu']:.2f}"
            )

            col3.metric(
                "Negative",
                f"{score['neg']:.2f}"
            )