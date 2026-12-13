
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the dataset
data = pd.read_csv("dataset.csv")

X = data["description"]
y = data["category"]

# 2. Prepare textual data
vectorizer = CountVectorizer(stop_words="english")
X_vectorized = vectorizer.fit_transform(X)

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2,
    random_state=42, stratify=y
)

# 4. Train the AI model
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Test the model
predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# 6. Predict a new security incident
print("\n--- Security Incident Classifier ---")

incident = input("Enter incident description: ")

incident_vector = vectorizer.transform([incident])
prediction = model.predict(incident_vector)[0]

print("\nPredicted Category:", prediction)

# 7. Explain the prediction
feature_names = vectorizer.get_feature_names_out()
words = incident_vector.nonzero()[1]

class_index = list(model.classes_).index(prediction)

word_scores = [
    (feature_names[i], model.feature_log_prob_[class_index][i])
    for i in words
]

word_scores.sort(key=lambda x: x[1], reverse=True)

print("\nImportant words contributing to the prediction:")

for word, score in word_scores[:5]:
    print("-", word)
