from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import sqlite3, os

app = Flask(__name__)
model = load_model('model.h5')

# Emotion categories
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            image TEXT,
            emotion TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# --- EMOTION PREDICTION FUNCTION ---
def predict_emotion(img_path):
    img = image.load_img(img_path, target_size=(48,48), color_mode='grayscale')
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    return EMOTIONS[np.argmax(prediction)]

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        username = request.form.get('username', 'Anonymous')

        if file:
            filepath = os.path.join('static', file.filename)
            file.save(filepath)

            emotion = predict_emotion(filepath)
            narrative = f"You seem {emotion.lower()}! Here's a tip: stay positive and take deep breaths."

            conn = sqlite3.connect('database.db')
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (name, image, emotion) VALUES (?, ?, ?)",
                           (username, filepath, emotion))
            conn.commit()
            conn.close()

            return render_template('index.html', emotion=emotion, image=filepath,
                                   narrative=narrative, username=username)
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)
