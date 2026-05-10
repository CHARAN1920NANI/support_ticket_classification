import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Sample support ticket data
data = {
    "ticket": [
        "Internet is not working",
        "Payment failed during transaction",
        "Unable to login to account",
        "Website is very slow",
        "Need password reset",
        "App crashing frequently",
        "Refund not received",
        "Email notifications not working"
    ],

    "category": [
        "Technical",
        "Billing",
        "Technical",
        "Technical",
        "Account",
        "Technical",
        "Billing",
        "Technical"
    ]
}

# Convert data into dataframe
df = pd.DataFrame(data)

# Features and labels
X = df["ticket"]
y = df["category"]

# Convert text into numbers
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Sample prediction
sample_ticket = ["Payment issue and refund pending"]

sample_vector = vectorizer.transform(sample_ticket)

prediction = model.predict(sample_vector)

print("Predicted Category:", prediction[0])

# Plot category counts
df["category"].value_counts().plot(kind="bar")

plt.title("Support Ticket Categories")
plt.xlabel("Category")
plt.ylabel("Count")

# Save output image
plt.savefig("images/sample_output.png")

plt.show()