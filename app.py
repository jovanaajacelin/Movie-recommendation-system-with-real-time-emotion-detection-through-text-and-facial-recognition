from flask import Flask, request, jsonify, render_template, Response
import requests
import cv2
from transformers import pipeline
from deepface import DeepFace
import base64
import io
from PIL import Image
import numpy as np
import random  
from fer import FER
import threading

app = Flask(__name__)

# TMDB API Key
TMDB_API_KEY = "840495878f535bd59d947529d3acf384"

# Genre Mapping
GENRE_MAP = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History", 27: "Horror",
    10402: "Music", 9648: "Mystery", 10749: "Romance", 878: "Science Fiction",
    10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western",
    99: "Documentary"  
}

# Initialize Emotion Detection Model (Text-Based)
emotion_classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base")

# Initialize Camera
camera = cv2.VideoCapture(0)

# Cache for movie details to avoid redundant API calls
movie_cache = {}

# Helper: Fetch movie details (with caching)
def get_movie_details(movie_id):
    if movie_id in movie_cache:
        return movie_cache[movie_id]

    try:
        details_url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
        details_response = requests.get(details_url)
        details_data = details_response.json()

        credits_url = f"https://api.themoviedb.org/3/movie/{movie_id}/credits?api_key={TMDB_API_KEY}"
        credits_response = requests.get(credits_url)
        credits_data = credits_response.json()

        videos_url = f"https://api.themoviedb.org/3/movie/{movie_id}/videos?api_key={TMDB_API_KEY}"
        videos_response = requests.get(videos_url)
        videos_data = videos_response.json()

        # Extract Director
        director = "Unknown"
        if "crew" in credits_data:
            for crew_member in credits_data["crew"]:
                if crew_member["job"] == "Director":
                    director = crew_member["name"]
                    break

        # Extract Cast
        cast = []
        if "cast" in credits_data:
            cast = [actor["name"] for actor in credits_data["cast"][:5]]

        # Extract Movie Duration
        duration = details_data.get("runtime", "N/A")

        # Extract Trailer (YouTube Link)
        trailer = None
        if "results" in videos_data:
            for video in videos_data["results"]:
                if video["type"] == "Trailer" and video["site"] == "YouTube":
                    trailer = f"https://www.youtube.com/watch?v={video['key']}"
                    break

        # Cache the result
        movie_cache[movie_id] = (director, cast, duration, trailer)

        return director, cast, duration, trailer
    except Exception as e:
        print(f"Error fetching movie details: {e}")
        return "Unknown", [], "N/A", None

# Helper: Get recommendations
def get_recommendations(movie_name, limit=25):
    search_url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={movie_name}"
    search_response = requests.get(search_url)
    search_data = search_response.json()

    if search_data.get("results"):
        movie_id = search_data["results"][0]["id"]
        similar_url = f"https://api.themoviedb.org/3/movie/{movie_id}/similar?api_key={TMDB_API_KEY}&page=1"
        similar_response = requests.get(similar_url)
        similar_data = similar_response.json()

        recommendations = []
        for movie in similar_data.get("results", []):
            genre_names = [GENRE_MAP.get(genre_id, "Unknown") for genre_id in movie.get("genre_ids", [])]
            director, cast, duration, trailer = get_movie_details(movie["id"])

            recommendations.append({
                "title": movie.get("title", "N/A"),
                "description": movie.get("overview", "No description available"),
                "poster": f"https://image.tmdb.org/t/p/w500{movie.get('poster_path', '')}",
                "genre": ", ".join(genre_names),
                "director": director,
                "cast": cast,
                "duration": f"{duration} minutes" if duration != "N/A" else "N/A",
                "trailer": trailer
            })

        random.shuffle(recommendations)
        return recommendations[:limit]

    return None

# Emotion-to-Genre Mapping
emotion_to_genre_map = {
    'happy': ['Comedy', 'Family', 'Fantasy'],
    'joy': ['Comedy', 'Family', 'Fantasy'],
    'sad': ['Drama', 'Romance'],
    'angry': ['Action', 'Thriller'],
    'fear': ['Horror', 'Mystery'],
    'surprise': ['Science Fiction', 'Adventure'],
    'disgust': ['Crime', 'Drama'],
    'neutral': ['Documentary', 'Drama']
}

# Helper: Get emotion-based recommendations
def get_emotion_based_recommendations(emotion, limit=25):
    genres = emotion_to_genre_map.get(emotion, ["Drama", "Romance"])
    recommendations = []

    for genre in genres:
        genre_id = [gid for gid, name in GENRE_MAP.items() if name == genre]
        if not genre_id:
            continue

        genre_url = f"https://api.themoviedb.org/3/discover/movie?api_key={TMDB_API_KEY}&with_genres={genre_id[0]}&page=1"
        genre_response = requests.get(genre_url)
        genre_data = genre_response.json()

        if genre_data.get("results"):
            for movie in genre_data["results"]:
                genre_names = [GENRE_MAP.get(genre_id, "Unknown") for genre_id in movie.get("genre_ids", [])]
                director, cast, duration, trailer = get_movie_details(movie["id"])

                recommendations.append({
                    "title": movie.get("title", "N/A"),
                    "description": movie.get("overview", "No description available"),
                    "poster": f"https://image.tmdb.org/t/p/w500{movie.get('poster_path', '')}",
                    "genre": ", ".join(genre_names),
                    "director": director,
                    "cast": cast,
                    "duration": f"{duration} minutes" if duration != "N/A" else "N/A",
                    "trailer": trailer
                })

    random.shuffle(recommendations)
    return recommendations[:limit]

# Initialize FER model
detector = FER(mtcnn=True)

def detect_emotion_in_frame(frame):
    try:
        emotions = detector.detect_emotions(frame)
        if emotions:
            dominant_emotion = max(emotions[0]["emotions"], key=emotions[0]["emotions"].get)
            return dominant_emotion
        return "neutral"
    except Exception as e:
        print(f"Emotion detection error: {e}")
        return "neutral"

# Routes
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    movie_name = data.get("movie_name")
    if not movie_name:
        return jsonify({"error": "No movie name provided"}), 400

    recommendations = get_recommendations(movie_name, limit=25)
    return jsonify({"recommendations": recommendations}) if recommendations else jsonify({"error": "No recommendations found"}), 404

@app.route("/emotion-recommend", methods=["POST"])
def emotion_recommend():
    data = request.get_json()
    input_type = data.get("inputType")

    if input_type == "text":
        input_text = data.get("inputText", "").strip()
        if not input_text:
            return jsonify({"error": "Invalid input"}), 400

        detected_emotion = emotion_classifier(input_text)[0]["label"].lower()
        recommendations = get_emotion_based_recommendations(detected_emotion)
        return jsonify({"emotion": detected_emotion, "recommendations": recommendations})

    elif input_type == "camera":
        image_data = data.get("imageData")
        if not image_data:
            return jsonify({"error": "Invalid input"}), 400

        try:
            # Remove 'data:image/png;base64,' if it exists
            if "," in image_data:
                image_data = image_data.split(",")[1]

            # Decode base64
            img_bytes = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            # Convert PIL image to NumPy array for OpenCV processing
            img_np = np.array(img)

            detected_emotion = detect_emotion_in_frame(img_np)
            recommendations = get_emotion_based_recommendations(detected_emotion)

            return jsonify({"emotion": detected_emotion, "recommendations": recommendations})

        except Exception as e:
            print(f"❌ Image Processing Error: {e}")
            return jsonify({"error": "Failed to process image"}), 400

    return jsonify({"error": "Invalid input"}), 400

# Capture frames from webcam for emotion detection
def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode(".jpg", frame)
            frame = buffer.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)












































