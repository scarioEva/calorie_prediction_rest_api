# Live Food Image Calorie Estimation — REST API

A Python REST API that identifies food in a photo and returns its nutritional information. It is the backend for the [calorie_estimation_mobile_app](https://github.com/scarioEva/calorie_estimation_mobile_app), and part of a major project completed for the MSc in Computer Science at Nottingham Trent University (2024).

## How it works

1. The mobile app sends a food photo to the API.
2. The image is pre-processed — resized to 224×224 and pixel values normalised to 0–1.
3. A pre-trained **MobileNetV2** convolutional neural network (TensorFlow, loaded from `food101_model.h5`) classifies the image into one of 18 food categories.
4. The recognised food name is looked up with the **CalorieNinjas** nutrition API.
5. The API returns the nutritional information — calories and macronutrients — as JSON.

## Endpoints

### `POST /predict`

Classifies a food image and returns its nutritional information.

- **Request:** `multipart/form-data` with the image in the `file` field.
- **Response:** JSON with the nutritional information for the recognised food (calories, macronutrients and other dietary data from CalorieNinjas).
- **Errors:** `400` if no file is provided or no file is selected.

### `POST /get-food-details`

Returns nutritional information for a food name, without an image. Used when the user manually corrects the food name in the app.

- **Request:** JSON body, e.g. `{"food_name": "pizza"}`.
- **Response:** JSON with the nutritional information for that food.

## Recognised foods

The model was trained on a subset of the Food-101 dataset covering 18 food categories (listed in `food_list.txt`):

cheesecake, chicken_curry, chicken_wings, churros, donuts, french_fries, fried_rice, garlic_bread, hamburger, ice_cream, macarons, omelette, onion_rings, pizza, ramen, samosa, sushi, waffles

## Model performance

From the project evaluation: the MobileNetV2 model achieved **72.59% accuracy** on the test set across the 18 food categories, and calorie estimates were within **±10%** of the actual calorie content for standard portion sizes. The model is strongest on visually distinctive foods (for example pizza and sushi) and can confuse visually similar ones (for example donuts and ice cream).

## Tech stack

- **Python** with **Flask** — REST API
- **TensorFlow / Keras** — loads and runs the pre-trained MobileNetV2 model (`food101_model.h5`)
- **Pillow (PIL)** and **NumPy** — image loading and pre-processing
- **requests** — calls to the CalorieNinjas nutrition API

## Project structure

```
.
├── app.py             # Flask server: model loading, image
│                      # pre-processing, /predict and
│                      # /get-food-details endpoints
├── food101_model.h5   # Pre-trained MobileNetV2 model
├── food_list.txt      # The 18 recognised food class names
└── requirements.txt   # Python dependencies
```

## Setup

### Prerequisites

- Python 3
- A CalorieNinjas API key — the server queries the CalorieNinjas API for nutritional information, so a valid API key is required (set it in `app.py`)

### Run

```bash
# Install dependencies
pip install -r requirements.txt

# Start the server
python app.py
```

The server runs on `http://0.0.0.0:5000`. To call it from the mobile app, use your machine's local IP address on the same network, e.g. `http://192.168.x.x:5000`, and set that address in `estimate_page.dart` in the Flutter app.

## Related repositories

- [calorie_estimation_mobile_app](https://github.com/scarioEva/calorie_estimation_mobile_app) — Flutter app that captures food photos and displays the calorie estimates
