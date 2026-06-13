import joblib

# Load trained model
model = joblib.load(
    "models/sentiment_model.pkl"
)

# Load TF-IDF vectorizer
vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

def predict_sentiment(text):

    # Convert text to TF-IDF features
    text_vector = vectorizer.transform(
        [text]
    )

    # Predict sentiment
    prediction = model.predict(
        text_vector
    )[0]

    # Get probabilities
    probability = model.predict_proba(
        text_vector
    )[0]

    # Return:
    # prediction
    # negative probability
    # positive probability
    return (
        prediction,
        probability[0],
        probability[1]
    )