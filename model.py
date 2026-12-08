
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

from preprocessing import preprocess

df = pd.read_csv("dataset/email_spam.csv")
df = df[["text", "spam"]].dropna(subset=["text", "spam"])
df = df[df["spam"].astype(str).isin(["0", "1"])].copy()
df["spam"] = df["spam"].astype(int)

X = df["text"].apply(preprocess)
y = df["spam"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions, zero_division=0),
    "F1 Score": f1_score(y_test, predictions, zero_division=0)
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f)

with open("spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")
