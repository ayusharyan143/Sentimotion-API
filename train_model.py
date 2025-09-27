import pandas as pd
import nltk
import re
import os
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

os.makedirs('models', exist_ok=True)

# Download NLTK data (only need to do this once)
nltk.download('stopwords')

def preprocess_text(text):
    """Cleans and preprocesses the input text."""
    # Remove URLs, mentions, and hashtags
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#','', text)
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# 1. Load Data
# The dataset has no header. Columns are: 0 - target, 1 - ids, 2 - date, 3 - flag, 4 - user, 5 - text
# We'll use a sample to speed up training.
print("Loading and sampling data...")
df = pd.read_csv(r"C:\Users\ayush\Desktop\Sentimotion API\Dataset\training.1600000.processed.noemoticon.csv", encoding='latin-1', header=None)
df = df[[5, 0]]
df.columns = ['text', 'sentiment']
df = df.sample(n=50000, random_state=42) # Using a 50k sample

# Map sentiment to 0 (negative) and 1 (positive)
df['sentiment'] = df['sentiment'].replace({0: 0, 4: 1})

# 2. Preprocess Text
print("Preprocessing text data...")
df['cleaned_text'] = df['text'].apply(preprocess_text)

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], df['sentiment'], test_size=0.2, random_state=42
)

# 4. Vectorize Text
print("Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train Model
print("Training the model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# 6. Evaluate Model
print("Evaluating the model...")
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# 7. Save the Model and Vectorizer
print("Saving model and vectorizer...")
joblib.dump(model, 'models/sentiment_model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')

print("Training complete and artifacts saved.")