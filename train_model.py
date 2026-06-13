import pandas as pd
from services.preprocessor import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import joblib
columns = [
    "target","id","date","flag","user","text"
]

df = pd.read_csv(
    "data/training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    names=columns
)

# print(df.head())
# print(df.shape)
df = df[
    ["target", "text"]
]
df["target"] = df["target"].replace(
    4,
    1
)

# print(df.head())
# print(
#     df["target"].value_counts()
# )
# df.shape
df["text"] = df["text"].apply(
    clean_text
)

# print(df["text"].head())
vectorizer = TfidfVectorizer(
    max_features=5000
)
X = vectorizer.fit_transform(
    df["text"]
)
y = df["target"]
# print(X.shape)
# print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# print(X_train.shape)
# print(X_test.shape)
model = LogisticRegression(
    max_iter=1000
)
max_iter=1000
model.fit(
    X_train,
    y_train
)
y_pred = model.predict(
    X_test
)
accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    "Accuracy:",
    accuracy
)
cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)
print(
    classification_report(
        y_test,
        y_pred
    )
)
joblib.dump(
    model,
    "models/sentiment_model.pkl"
)
joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)
from services.predictor import predict_sentiment

print(
    predict_sentiment(
        "I love AI"
    )
)