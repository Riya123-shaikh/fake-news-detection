import pandas as pd
import re
import nltk
import pickle
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ===============================
# 📦 Step 1: Download NLTK resources
# ===============================
nltk.download('stopwords')
nltk.download('wordnet')

# ===============================
# 📂 Step 2: Load datasets
# ===============================
true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

# Add labels
true_df['label'] = 1   # Real News
fake_df['label'] = 0   # Fake News

# Combine & shuffle
df = pd.concat([true_df, fake_df], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)

# ===============================
# 🧹 Step 3: Preprocessing function
# ===============================
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    # Remove non-alphabetic characters and lowercase
    text = re.sub(r'[^a-zA-Z]', ' ', str(text)).lower()
    words = text.split()
    # Apply stemming, lemmatization, and remove stopwords
    words = [stemmer.stem(lemmatizer.lemmatize(word)) for word in words if word not in stop_words]
    return ' '.join(words)

# Apply cleaning
df['clean_text'] = df['text'].apply(preprocess_text)

# ===============================
# ✂️ Step 4: Split data
# ===============================
X = df['clean_text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===============================
# 🔡 Step 5: TF-IDF Vectorization
# ===============================
vectorizer = TfidfVectorizer(max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ===============================
# 🤖 Step 6: Model training
# ===============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# ===============================
# 📊 Step 7: Evaluation
# ===============================
y_pred = model.predict(X_test_tfidf)
print("\n✅ Model Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ===============================
# 💾 Step 8: Save model & vectorizer
# ===============================
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))

print("\n✅ Model and Vectorizer saved successfully!")
