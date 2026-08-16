import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud


# ==========================================
# 1. DOWNLOAD STOPWORDS
# ==========================================

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


# ==========================================
# 2. TEXT CLEANING FUNCTION
# ==========================================

def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove punctuation and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# ==========================================
# 3. SENTIMENT ANALYZER
# ==========================================

analyzer = SentimentIntensityAnalyzer()


def get_sentiment(text):

    score = analyzer.polarity_scores(text)

    compound = score["compound"]

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return sentiment, compound


# ==========================================
# 4. LOAD DATASET
# ==========================================

df = pd.read_csv("data/reviews.csv")

print("\nOriginal Dataset:")
print(df.head())


# ==========================================
# 5. CLEAN REVIEWS
# ==========================================

df["clean_review"] = df["review"].apply(clean_text)


# ==========================================
# 6. SENTIMENT ANALYSIS
# ==========================================

results = df["review"].apply(get_sentiment)

df["sentiment"] = results.apply(lambda x: x[0])

df["sentiment_score"] = results.apply(lambda x: x[1])


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\nSentiment Results:")

print(
    df[
        [
            "review",
            "rating",
            "sentiment",
            "sentiment_score"
        ]
    ]
)


# ==========================================
# 8. SENTIMENT DISTRIBUTION
# ==========================================

print("\nSentiment Distribution:")

print(df["sentiment"].value_counts())


# ==========================================
# 9. SAVE PROCESSED DATA
# ==========================================

df.to_csv(
    "data/processed_reviews.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")


# ==========================================
# 10. SENTIMENT BAR CHART
# ==========================================

sentiment_counts = df["sentiment"].value_counts()

plt.figure(figsize=(7, 5))

sentiment_counts.plot(kind="bar")

plt.title(
    "Product Review Sentiment Distribution"
)

plt.xlabel("Sentiment")

plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.show()


# ==========================================
# 11. WORD CLOUD
# ==========================================

all_reviews = " ".join(
    df["clean_review"]
)

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(all_reviews)


plt.figure(figsize=(12, 6))

plt.imshow(
    wordcloud,
    interpolation="bilinear"
)

plt.axis("off")

plt.title(
    "Most Common Words in Product Reviews"
)

plt.show()