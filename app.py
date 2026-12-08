from flask import Flask, request, jsonify
import os
import tensorflow as tf
from PIL import Image
import numpy as np
import requests
import json


app = Flask(__name__)

# CalorieNinjas API key — read from the environment, never hard-coded.
# Get a key at https://calorieninjas.com, then set it before starting the server:
#   export CALORIE_NINJAS_API_KEY="your-key-here"
CALORIE_NINJAS_API_KEY = os.environ.get("CALORIE_NINJAS_API_KEY")
if not CALORIE_NINJAS_API_KEY:
    raise RuntimeError(
        "CALORIE_NINJAS_API_KEY environment variable is not set. "
        "Set it before starting the server, e.g. "
        'export CALORIE_NINJAS_API_KEY="your-key-here"'
    )

# Load the model
model = tf.keras.models.load_model('food101_model.h5')

# Load class names from a JSON file
def load_class_names(filepath):
    with open(filepath, 'r') as file:
        class_names = file.read().splitlines() 
    return class_names

class_names = load_class_names('food_list.txt')

# Function to preprocess the image
def preprocess_image(image, target_size):
    image = image.resize(target_size)
    image = np.array(image)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route('/predict', methods=['POST'])
def predict():
    # Check if an image file was sent with the request
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    # Read the image file from the request
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Open and preprocess the image
    image = Image.open(file)
    processed_image = preprocess_image(image, target_size=(224, 224))

    # Make a prediction
    predictions = model.predict(processed_image)
    predicted_class = np.argmax(predictions, axis=1)

    # Map predicted class index to actual food name
    food_name = class_names[predicted_class[0]]

    api_url = 'https://api.calorieninjas.com/v1/nutrition?query='
    query = food_name
    response = requests.get(api_url + query, headers={'X-Api-Key': CALORIE_NINJAS_API_KEY})
    # Return the food name as a JSON response
    print(food_name)
    print(response.text)
    new_data={}
    if response.ok:
        data=json.loads(response.text)
        new_data = data['items'][0]

    return jsonify(new_data)

@app.route('/get-food-details', methods=['POST'])
def get_food_details():
    data = request.json
    
    # Extract the food name from the request
    food_name = data.get('food_name')
    api_url = 'https://api.calorieninjas.com/v1/nutrition?query='
    query = food_name
    response = requests.get(api_url + query, headers={'X-Api-Key': CALORIE_NINJAS_API_KEY})
    new_data={}
    if response.ok:
        data=json.loads(response.text)
        new_data = data['items'][0]
    return jsonify(new_data)
    

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
