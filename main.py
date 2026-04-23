import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# STEP 1: LOAD DATASET
# =========================
data = pd.read_csv("final_2000_dataset.csv")

print("Dataset Loaded Successfully\n")
print("Total Rows:", len(data))

# =========================
# STEP 2: REMOVE DUPLICATES
# =========================
data = data.drop_duplicates(subset='prompt_text')

print("After removing duplicates:", len(data))

# =========================
# STEP 3: CLASS DISTRIBUTION VISUALIZATION
# =========================
sns.countplot(x=data['label'])
plt.title("Class Distribution (0 = Safe, 1 = Malicious)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# =========================
# STEP 4: FEATURES & LABELS
# =========================
X = data['prompt_text']
y = data['label']

# =========================
# STEP 5: TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# =========================
# STEP 6: TF-IDF VECTORIZATION
# =========================
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =========================
# STEP 7: TRAIN MODELS
# =========================

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)
lr_pred = lr_model.predict(X_test_tfidf)

# Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
nb_pred = nb_model.predict(X_test_tfidf)

# SVM
svm_model = LinearSVC()
svm_model.fit(X_train_tfidf, y_train)
svm_pred = svm_model.predict(X_test_tfidf)

# =========================
# STEP 8: EVALUATION
# =========================
print("\n===== MODEL PERFORMANCE =====\n")

lr_acc = accuracy_score(y_test, lr_pred)
nb_acc = accuracy_score(y_test, nb_pred)
svm_acc = accuracy_score(y_test, svm_pred)

print("Logistic Regression Accuracy:", lr_acc)
print("Naive Bayes Accuracy:", nb_acc)
print("SVM Accuracy:", svm_acc)

print("\n===== CLASSIFICATION REPORT (Logistic Regression) =====\n")
print(classification_report(y_test, lr_pred))

# =========================
# STEP 9: ACCURACY COMPARISON GRAPH
# =========================
models = ['Logistic Regression', 'Naive Bayes', 'SVM']
accuracies = [lr_acc, nb_acc, svm_acc]

plt.figure()
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

# =========================
# STEP 10: CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, lr_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================
# STEP 11: FINAL MODEL
# =========================
model = lr_model

# =========================
# STEP 12: LIVE DEMO
# =========================
print("\n===== PROMPT TESTING SYSTEM =====")
print("Type 'exit' to stop\n")

while True:
    user_input = input("Enter a prompt: ")

    if user_input.lower() == "exit":
        print("Exiting...")
        break

    vec = vectorizer.transform([user_input])
    pred = model.predict(vec)

    if pred[0] == 1:
        print("Malicious Prompt Detected\n")
    else:
        print("Safe Prompt\n")