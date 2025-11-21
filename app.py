from flask import Flask, request, jsonify, send_from_directory, url_for
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.vgg16 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

app = Flask(__name__)

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f'Image not found at the path: {image_path}')
    image = cv2.resize(image, (128, 128))  # Resize to 128x128 pixels
    image = image / 255.0  # Normalize pixel values to [0, 1]
    return image

def extract_features(img_path):
    base_model = VGG16(weights='imagenet', include_top=False)
    model = Model(inputs=base_model.input, outputs=base_model.get_layer('block5_pool').output)
    
    img = keras_image.load_img(img_path, target_size=(224, 224))
    x = keras_image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    
    features = model.predict(x)
    return features

def create_dummy_data():
    features_list = np.random.rand(10, 7, 7, 512)  # 10 samples with VGG16 output shape
    poverty_data_list = np.random.rand(10)  # 10 corresponding poverty levels
    return features_list, poverty_data_list

# Dummy training process
features_list, poverty_data_list = create_dummy_data()
X = features_list.reshape(features_list.shape[0], -1)
y = np.array(poverty_data_list)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    image_path = os.path.join('uploads', file.filename)
    file.save(image_path)

    new_features = extract_features(image_path)
    new_features_flat = new_features.reshape(1, -1)
    predicted_poverty_level = model.predict(new_features_flat)[0]

    if predicted_poverty_level < 0.5:
        category = "Low"
    elif 0.5 <= predicted_poverty_level < 0.6:
        category = "Medium"
    else:
        category = "High"

    predicted_percentage = predicted_poverty_level * 100
    image_url = url_for('uploaded_file', filename=file.filename)

    return jsonify({
        'category': category,
        'predicted_percentage': predicted_percentage,
        'image_url': image_url
    })

if __name__ == '__main__':
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    app.run(debug=True)
