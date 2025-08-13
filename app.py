from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import os
from werkzeug.utils import secure_filename

# Flask app
app = Flask(__name__)

# Folder to store uploaded files
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Class names (same order as training)
CLASS_NAMES = ['covid19', 'normal', 'pneumonia', 'tuberculosis']

# Load trained model
model = load_model("chest_disease_detection.h5")

# Image size from training
IMG_SIZE = (224, 224)


# Homepage
@app.route('/')
def index():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('index'))

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Load and preprocess image (same as training)
        img = tf.keras.utils.load_img(filepath, target_size=IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img)
        img_array = (img_array / 127.5) - 1  # Normalization
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array)
        pred_index = np.argmax(predictions[0])
        confidence = round(100 * np.max(predictions[0]), 2)
        label = CLASS_NAMES[pred_index]

        return render_template('result.html',
                               filename=filename,
                               label=label,
                               confidence=confidence)


# Run app
if __name__ == '__main__':
    app.run(debug=True)
