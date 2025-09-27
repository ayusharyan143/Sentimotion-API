import joblib
import re
from nltk.corpus import stopwords
import nltk

# Ensure stopwords are downloaded
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

class Model:
    def __init__(self, model_path='models/sentiment_model.pkl', vectorizer_path='models/vectorizer.pkl'):
        """Loads the trained model and vectorizer."""
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.stop_words = set(stopwords.words('english'))

    def _preprocess_text(self, text):
        """Cleans and preprocesses a single piece of text."""
        text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
        text = re.sub(r'\@\w+|\#','', text)
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        tokens = text.split()
        tokens = [word for word in tokens if word not in self.stop_words]
        return " ".join(tokens)

    def predict(self, text):
        """Makes a sentiment prediction."""
        cleaned_text = self._preprocess_text(text)
        vectorized_text = self.vectorizer.transform([cleaned_text])
        prediction = self.model.predict(vectorized_text)
        # Assuming 0 is Negative, 1 is Positive
        sentiment = "Positive" if prediction[0] == 1 else "Negative"
        return sentiment

# Instantiate the model
model = Model()

def get_model():
    return model