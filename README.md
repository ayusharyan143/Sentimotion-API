# Sentimotion API


A complete, end-to-end sentiment analysis service built with FastAPI, containerized with Docker, and deployed automatically with a CI/CD pipeline.

This project takes a raw dataset, trains a machine learning model for sentiment analysis, and serves it through a production-ready REST API. The entire process, from pushing a code change to deploying the live application, is fully automated.

---

## Key Features

* **Machine Learning Model**: A `LogisticRegression` model trained on a sample of the Sentiment140 dataset to classify text as "Positive" or "Negative".
* **REST API**: A robust and documented API built with **FastAPI** to serve model predictions.
* **Containerization**: The entire application is containerized using **Docker**, ensuring consistency across all environments.
* **CI/CD Automation**: An automated pipeline using **GitHub Actions** that builds, tests, and deploys the application on every push to the `main` branch.
* **Cloud Deployment**: Deployed as a live web service on **Render**.

---

## Tech Stack

* **Backend**: Python, FastAPI
* **ML/Data Science**: Scikit-learn, Pandas, NLTK
* **Containerization**: Docker
* **CI/CD**: GitHub Actions
* **Cloud Platform**: Render

---

## ScreenShots

<img width="1915" height="752" alt="image" src="https://github.com/user-attachments/assets/28983118-4dba-431d-a6ef-56dd96f99b49" />

<img width="1838" height="622" alt="image" src="https://github.com/user-attachments/assets/4af44844-8e69-4730-ae7a-56d5191cccaf" />

<img width="1807" height="751" alt="image" src="https://github.com/user-attachments/assets/6e4226f0-b647-42aa-bd7c-80ba9a3334d7" />

<img width="1789" height="803" alt="image" src="https://github.com/user-attachments/assets/d2c6dac3-4957-481a-b59d-29159c0d5392" />

<img width="1836" height="711" alt="image" src="https://github.com/user-attachments/assets/4c331638-8939-4ae1-b049-0a295f742e71" />



## Project Architecture

#### Application Flow
A user sends a request to the API, which is processed by the model to return a sentiment prediction.

```bash
User Request (JSON) -> FastAPI Endpoint -> ML Model -> Prediction (JSON) -> User Response
```

#### CI/CD Workflow
Every `git push` to the `main` branch triggers the automated deployment pipeline.

```bash
Git Push -> GitHub Actions -> Build Docker Image -> Push to Docker Hub -> Trigger Render Deploy Hook
```
---

## Getting Started Locally

Follow these instructions to get the project running on your local machine.

### Prerequisites
* Python 3.9+
* Docker and Docker Desktop installed and running.
* A Kaggle account to download the dataset.

### Installation & Setup
1.  **Clone the repository:**
    ```bash
    git clone https://github.com/ayusharyan143/Sentimotion-API.git
    cd Sentimotion-API
    ```

2.  **Create a virtual environment and install dependencies:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```

3.  **Download the Dataset:**
    * Download the [Sentiment140 dataset](https://www.kaggle.com/datasets/kazanova/sentiment140) from Kaggle.
    * Unzip the file and place `training.1600000.processed.noemoticon.csv` in the root directory of the project.

---

## Usage

### 1. Train the Model
Run the training script to process the data and save the model artifacts (`sentiment_model.pkl` and `vectorizer.pkl`) into the `/models` directory.
python train_model.py

### 2. Run the API Locally with Uvicorn
Start the FastAPI application using the Uvicorn server.
```bash
  uvicorn app.main:app --reload
```

### 3. Build and Run with Docker
#### Build the image
```bash
docker build -t sentimotion-api .
```

#### Run the container
```bash
docker run -p 8080:80 -it sentimotion-api
```

## API Endpoints

Method | Endpoint   | Description
-------|------------|------------------------------
GET    | /          | Health check endpoint to confirm API is running
POST   | /predict   | Predicts the sentiment of a given text string

### Request Body:
```bash
{
  "text": "I had a wonderful time at the event today!"
}
```

### Successful Response (200 OK):
```bash
{
  "sentiment": "Positive"
}
```

### License
This project is licensed under the MIT License.

