import pandas as pd
from transformers import pipeline
from fer import FER  # Import FER for emotion detection
import cv2
import numpy as np


def load_data():
    global movies_df, emotion_model, emotion_detector, emotion_genres
    movies_df = pd.read_csv("data/movies.csv")  # Ensure this path is correct
    emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")
    emotion_detector = FER()  # Initialize FER

# Emotion-genre mapping
emotion_genres = {
    'happy': ['comedy', 'family', 'fantasy'],
    'joy': ['comedy', 'family', 'fantasy'],
    'sad': ['drama', 'romance'],
    'angry': ['action', 'thriller'],
    'fear': ['horror', 'mystery'],
    'surprise': ['science fiction', 'adventure'],
    'disgust': ['crime', 'drama'],
    'neutral': ['documentary', 'drama']
}

# Function to detect emotion from text input
def detect_emotion(text):
    """Detects emotion from a text input using NLP model."""
    result = emotion_model(text)
    detected_emotion = result[0]['label'].lower()
    
    return detected_emotion if detected_emotion in emotion_genres else "neutral"

# Function to detect emotion from facial expressions using FER
def detect_emotion_camera():
    """Detects emotion using FER from webcam input."""
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print("❌ Camera Error: Frame not captured")
        return "neutral"

    # Convert to grayscale (FER works better in grayscale)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect emotions
    emotions = emotion_detector.detect_emotions(gray_frame)

    if emotions:
        detected_emotion = max(emotions[0]["emotions"], key=emotions[0]["emotions"].get)
        print(f"🎭 Detected Emotion: {detected_emotion}")
        return detected_emotion if detected_emotion in emotion_genres else "neutral"
    
    print("⚠️ No face detected. Returning neutral emotion.")
    return "neutral"

# Function to get recommendations based on a given movie name
def get_recommendations(movie_name, limit=30):
    """Returns content-based recommendations based on movie name."""
    movie_name = movie_name.lower().strip()
    
    if movie_name not in movies_df['title'].str.lower().values:
        return ["Movie not found"]
    
    # Implement actual recommendation logic
    recommended_movies = movies_df.sample(limit)['title'].tolist()
    return recommended_movies

# Function to get recommendations based on emotion
def get_emotion_based_recommendations(emotion, limit=25):
    """Returns movie recommendations based on detected emotion."""
    genres = emotion_genres.get(emotion, [])
    if not genres:
        return ["No recommendations available for this emotion."]

    genres_lower = [g.lower() for g in genres]
    filtered_movies = movies_df[movies_df['genres'].str.lower().str.contains('|'.join(genres_lower), na=False)]
    
    if filtered_movies.empty:
        return ["No recommendations"]
    
    return filtered_movies['title'].sample(n=min(limit, len(filtered_movies))).tolist()

# Load data on startup
load_data()

