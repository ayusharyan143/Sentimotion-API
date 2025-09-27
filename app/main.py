from fastapi import FastAPI
from pydantic import BaseModel
from .model import get_model

app = FastAPI(title="Sentimotion API", description="An API for sentiment analysis of text.")
model = get_model()

class SentimentRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    sentiment: str

@app.get("/", tags=["General"])
def read_root():
    """A health check endpoint to confirm the API is running."""
    return {"message": "Welcome to the Sentimotion API!"}

@app.post("/predict", tags=["Prediction"], response_model=SentimentResponse)
def predict_sentiment(request: SentimentRequest):
    """Predicts the sentiment of a given text."""
    sentiment = model.predict(request.text)
    return {"sentiment": sentiment}