from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# Small illustrative dataset
emails = [
    "win a prize now",
    "claim your free prize",
    "you won a free gift",
    "limited offer win cash",
    "meeting scheduled for tomorrow",
    "please review the project report",
    "let us discuss the meeting",
    "project deadline is next week",
    "team meeting at ten",
    "please send the report"
]

labels = [
    "spam", "spam", "spam", "spam",
    "ham", "ham", "ham", "ham", "ham", "ham"
]

X_train, X_test, y_train, y_test = train_test_split(
    emails,
    labels,
    test_size=0.3,
    random_state=42,
    stratify=labels
)

# Convert text to word counts, then train Naive Bayes
model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB(alpha=1.0))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

new_emails = [
    "win a free prize",
    "please discuss the project"
]

print(model.predict(new_emails))
print(model.predict_proba(new_emails))