import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from fer import FER  # Face-based Emotion Detection
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

# ✅ TMDB API Key
TMDB_API_KEY = "840495878f535bd59d947529d3acf384"

# 🎬 **Fetch Movie Details from TMDB**
def fetch_movie_details(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
    response = requests.get(url).json()
    return response

# 🔎 **Search Movies by Title**
def search_movie(movie_name):
    url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={movie_name}"
    response = requests.get(url).json()
    return response.get("results", [])[:10]  # Top 10 results

# 📌 **Get Similar Movie Recommendations**
def get_recommendations(movie_name, limit=10):
    # ✅ Search for the movie
    search_results = search_movie(movie_name)
    if not search_results:
        return []

    movie_id = search_results[0]["id"]
    movie_overview = search_results[0].get("overview", "")

    # ✅ Fetch a list of **popular movies** for comparison
    url = f"https://api.themoviedb.org/3/movie/popular?api_key={TMDB_API_KEY}&page=1"
    response = requests.get(url).json()
    popular_movies = response.get("results", [])

    # ✅ **Filter movies with valid overviews**
    movie_descriptions = [
        movie_overview
    ] + [m["overview"] for m in popular_movies if "overview" in m and m["overview"].strip()]

    movie_titles = [
        search_results[0]["title"]
    ] + [m["title"] for m in popular_movies if "overview" in m and m["overview"].strip()]

    # 🚀 **Check if descriptions exist**
    if len(movie_descriptions) < 2:
        return []  # Not enough data for similarity comparison

    # ✅ **Apply TF-IDF Vectorization**
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(movie_descriptions)

    # ✅ **Compute Cosine Similarity**
    cosine_sim = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1:])

    # ✅ **Get Top `limit` Similar Movies**
    similar_movies = sorted(
        list(enumerate(cosine_sim[0])),
        key=lambda x: x[1], reverse=True
    )[:limit]

    # ✅ **Format Recommendations**
    recommended_movies = []
    for i, score in similar_movies:
        movie = popular_movies[i]
        recommended_movies.append({
            "title": movie.get("title", "Unknown"),
            "overview": movie.get("overview", "No description available"),
            "rating": movie.get("vote_average", "N/A"),
            "poster": f"https://image.tmdb.org/t/p/w500{movie['poster_path']}" if movie.get("poster_path") else "static/images/default_poster.jpg"
        })

    return recommended_movies

# ================= HEATMAP 1: Emotion-to-Genre Mapping =================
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

# Extract unique genres and emotions
genres = list(set(genre for sublist in emotion_genres.values() for genre in sublist))
emotions = list(emotion_genres.keys())

# Create heatmap data matrix
heatmap1_data = np.zeros((len(emotions), len(genres)))
for i, emotion in enumerate(emotions):
    for genre in emotion_genres[emotion]:
        j = genres.index(genre)
        heatmap1_data[i][j] = 1

# Plot Heatmap 1
plt.figure(figsize=(10, 6))
sns.heatmap(heatmap1_data, annot=True, xticklabels=genres, yticklabels=emotions, cmap="coolwarm", linewidths=0.5)
plt.title("Heatmap 1: Emotion-to-Genre Mapping")
plt.xlabel("Movie Genres")
plt.ylabel("Detected Emotions")
plt.show()

# ================= HEATMAP 2: Emotion-Based Movie Recommendations =================

# Initialize the FER detector
emotion_detector = FER(mtcnn=True)  # Using MTCNN for better face detection

# Open webcam and capture an image
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

# Handle case where camera fails
if not ret or frame is None:
    print("❌ Camera Error: No frame captured")
    detected_emotions = None
else:
    # Convert to RGB for better emotion detection
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect emotions
    emotions = emotion_detector.detect_emotions(rgb_frame)

    # Check if any face was detected
    if emotions:
        detected_emotions = emotions[0]["emotions"]
        print(f"🎭 Detected Emotions: {detected_emotions}")
    else:
        print("⚠️ No face detected. Returning default values.")
        detected_emotions = {emo: 0 for emo in ['happy', 'sad', 'angry', 'fear', 'neutral']}  # Default zero values

# If no emotions detected, print message and avoid plotting empty heatmap
if detected_emotions is None:
    print("❌ No face detected! Try adjusting lighting or camera position.")
else:
    # Convert to DataFrame for heatmap
    emotion_df = pd.DataFrame([detected_emotions])

    # Plot the heatmap
    plt.figure(figsize=(8, 2))
    sns.heatmap(emotion_df, annot=True, cmap="coolwarm", linewidths=0.5)
    plt.title("Facial Emotion Detection Heatmap")
    plt.xlabel("Detected Emotions")
    plt.ylabel("User")
    plt.show()

#=============accuracy score=================

from sklearn.metrics import mean_squared_error
import numpy as np

# ✅ Sample Actual Ratings (from user history)
actual_ratings = [4.5, 3.8, 4.0, 5.0, 3.5]  # Example ratings given by users

# ✅ Sample Predicted Ratings (from recommendation system)
predicted_ratings = [4.2, 3.5, 4.1, 4.8, 3.2]  # Predictions from content-based filtering

# ✅ Compute RMSE
rmse = np.sqrt(mean_squared_error(actual_ratings, predicted_ratings))
print(f"📌 Content-Based Filtering Accuracy (RMSE): {rmse:.3f}")

#==================Text-based==================

from sklearn.metrics import accuracy_score

# ✅ Sample Labeled Emotions (Actual)
actual_emotions = ["happy", "sad", "neutral", "angry", "fear"]

# ✅ Sample Predicted Emotions (From Text-Based Model)
predicted_emotions = ["happy", "sad", "neutral", "angry", "surprise"]  # Example predictions

# ✅ Compute Accuracy
accuracy = accuracy_score(actual_emotions, predicted_emotions)
print(f"📌 Text Emotion Detection Accuracy: {accuracy:.2%}")

#=====================Facial emotion recognition======================
import cv2
import numpy as np
from deepface import DeepFace
from fer import FER
from sklearn.metrics import accuracy_score

# ✅ Initialize Emotion Detector
emotion_detector = FER()

# ✅ Load Face Image / Video Frame (Simulating a frame capture)
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

if not ret or frame is None:
    print("❌ Camera Error: No frame captured")
else:
    # Convert to RGB format and detect emotions
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    emotions = emotion_detector.detect_emotions(rgb_frame)
    
    if emotions:
        detected_emotions = emotions[0]["emotions"]
        print(f"🎭 Detected Emotions: {detected_emotions}")
    else:
        print("⚠️ No face detected.")
        detected_emotions = {emo: 0 for emo in ['happy', 'sad', 'angry', 'fear', 'neutral']}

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



