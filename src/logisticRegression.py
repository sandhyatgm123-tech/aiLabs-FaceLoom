import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

CSV_PATH = "../data/week3experiment1/week-3-experiment.csv"
MODEL_NAME = "all-MiniLM-L6-v2"

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv(CSV_PATH, on_bad_lines='skip')

labels = df["label"].tolist()
texts = df["text"].tolist()

# ----------------------------
# Embed text
# ----------------------------
model = SentenceTransformer(MODEL_NAME)

vectors = model.encode(texts)   # Batch embedding (fast & preferred)
X = np.array(vectors)
y = np.array(labels)

print("Embeddings shape:", X.shape)

# ----------------------------
# Train / Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# Train Logistic Regression
# ----------------------------
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# ----------------------------
# Evaluate
# ----------------------------
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))