# Live Food Image Calorie Estimation — REST API

A Python REST API that identifies food in a photo and returns its nutritional
information. Send it a food image and it replies with the recognised dish
plus its calories and macronutrients, as JSON.

It is the backend for the
[calorie_estimation_mobile_app](https://github.com/scarioEva/calorie_estimation_mobile_app),
and part of a major project completed for the MSc in Computer Science at
Nottingham Trent University (2024) by Akhil Ashokan, supervised by Professor
Bradley Patrick.

## The problem

Obesity and diet-related illnesses are rising worldwide, yet the traditional
ways of tracking what you eat — manually recording meals and counting calories
— are burdensome, inaccurate and hard to keep up over time. This project uses
the smartphone camera, computer vision and machine learning to make dietary
tracking as simple as taking a photo. This API is the server side of that
system: it takes a food photo, recognises the dish with a trained neural
network, and looks up its nutrition from an external database, so the mobile
app can show a calorie estimate within seconds.

## Aim

Provide a REST API service that sits between the Flutter mobile app and the
machine learning model: accept food images, classify them with a trained
MobileNetV2 model, and return the corresponding nutritional information by
querying an external nutrition API.

### Project objectives

The objectives set for the API in the project plan were:

| Objective | Target |
| --- | --- |
| Build a RESTful API service with Flask | Handle at least 100 concurrent requests with a response time under 2 seconds and accurate JSON responses for all endpoints |
| Integrate an external nutrition API | Calorie estimates at least 90% accurate against a known nutritional database, with a response time under 2 seconds per query |
| Support the food classification model | Serve a model trained to at least 80% accuracy and 75% precision/recall in most food categories |

These were the targets set at the start of the project. The results actually
achieved are reported under [Evaluation](#evaluation) below.

## Architecture

```
Flutter mobile app
        │  multipart POST /predict (image)  /  POST /get-food-details (food name)
        ▼
Flask REST API  (app.py, port 5000)
        │
        ├── MobileNetV2 CNN (TensorFlow, food101_model.h5)
        │        classifies the image into one of 18 food categories
        │
        ├── CalorieNinjas nutrition API
        │        GET /v1/nutrition?query=<food name>
        │        returns calories, macronutrients and other dietary data
        │
        └── JSON response to the app
```

The heavy work — running the neural network — happens on the server rather
than the phone, so the app stays responsive on devices with limited processing
power. The API is stateless (REST): each request carries everything the
server needs, which keeps the system scalable and easy to maintain. The
nutrition data itself comes from CalorieNinjas rather than a database the
project would have to maintain and keep updated.

## Request / response pipeline

What happens inside the server for an image, step by step:

1. **Startup** — when `app.py` starts, it loads the pre-trained model from
   `food101_model.h5` with TensorFlow/Keras (`tf.keras.models.load_model`)
   and reads the 18 class names from `food_list.txt`.
2. **Receive the image** — `POST /predict` accepts a `multipart/form-data`
   request with the image in the `file` field. If no file is provided, or no
   file is selected, it returns a `400` error.
3. **Pre-process** — `preprocess_image()` resizes the image to **224×224**
   (the input size the model expects), converts it to a NumPy array,
   normalises the pixel values to **0–1** (dividing by 255.0) and adds a
   batch dimension.
4. **Classify** — the model predicts a probability distribution over the 18
   food categories; `argmax` picks the most likely class, and the class
   index is mapped to a food name using the list from `food_list.txt`.
5. **Nutrition lookup** — the server calls the CalorieNinjas API
   (`GET https://api.calorieninjas.com/v1/nutrition?query=<food name>`)
   with the predicted food name.
6. **Respond** — the first item from CalorieNinjas' response is returned to
   the client as JSON. If the nutrition lookup fails, an empty JSON object
   is returned.

The same lookup path is used by `POST /get-food-details`, except the food
name comes from the client (the mobile app's manual correction) instead of
from the model.

## Endpoints

### `POST /predict`

Classifies a food image and returns its nutritional information.

**Request** — `multipart/form-data` with the image in the `file` field:

```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@pizza.jpg"
```

**Response** — `200 OK`, JSON with the nutritional information for the
recognised food. The response is the first item returned by the CalorieNinjas
nutrition API, with these fields (sample values from the CalorieNinjas API
documentation):

```json
{
  "sugar_g": 13.3,
  "fiber_g": 4,
  "serving_size_g": 283.495,
  "sodium_mg": 8,
  "name": "onion",
  "potassium_mg": 99,
  "fat_saturated_g": 0.1,
  "fat_total_g": 0.5,
  "calories": 126.7,
  "cholesterol_mg": 0,
  "protein_g": 3.9,
  "carbohydrates_total_g": 28.6
}
```

The nutrition figures are for the default serving (100 g where no quantity
is specified by CalorieNinjas). The mobile app displays the food `name` and
renders every other field in a nutrition table.

**Errors**

| Status | Body | When |
| --- | --- | --- |
| `400` | `{"error": "No file provided"}` | No `file` part in the request |
| `400` | `{"error": "No file selected"}` | A `file` part was sent with an empty filename |

### `POST /get-food-details`

Returns nutritional information for a food name, without an image. Used by
the mobile app when the user manually corrects the food name after a wrong
prediction.

**Request** — JSON body:

```bash
curl -X POST http://localhost:5000/get-food-details \
  -H "Content-Type: application/json" \
  -d '{"food_name": "pizza"}'
```

**Response** — `200 OK`, JSON in the same CalorieNinjas item format as
`/predict` (see above), for the food name supplied.

## Recognised foods

The model was trained on a subset of the Food-101 dataset (over 100,000
images across 101 categories), focusing on 18 food categories that represent
a common diet. The class names are listed in `food_list.txt` (one per line,
in the order the model was trained on):

| | | |
| --- | --- | --- |
| cheesecake | chicken_curry | chicken_wings |
| churros | donuts | french_fries |
| fried_rice | garlic_bread | hamburger |
| ice_cream | macarons | omelette |
| onion_rings | pizza | ramen |
| samosa | sushi | waffles |

## Model

The food classifier is a **MobileNetV2** convolutional neural network
(Sandler et al., 2018), chosen for its lightweight, efficient design:

- **Depthwise separable convolutions** and an **inverted residual
  structure** keep the parameter count and computational cost low while
  keeping accuracy high — the reason it is suited to real-time use on mobile
  and resource-constrained devices.
- **Transfer learning** — the model starts from weights pre-trained on a
  large dataset and is fine-tuned on the 18 food classes, so good accuracy
  is possible from a limited food dataset.
- Training was done in an **Anaconda Jupyter Notebook**, using training code
  adapted from the Kaggle notebook "Food Image Classification" (2021). The
  trained network (architecture + weights) is saved as `food101_model.h5`
  and loaded by the API at startup.

Other architectures reviewed in the project report include EfficientNetB0,
VGG16, plain CNNs and Support Vector Machines; MobileNetV2 was chosen for
the balance of accuracy and efficiency. The report also notes that the model
could be swapped for a more accurate but heavier model (such as
EfficientNet) if server resources allow.

## Evaluation

From the project evaluation (Chapter 5 of the report):

- The MobileNetV2 model achieved **72.59% accuracy** on the test set across
  the 18 food categories.
- Calorie estimates were within **±10%** of the actual calorie content for
  **standard portion sizes**.
- The model is strongest on visually distinctive foods — for example **pizza
  and sushi**, whose textures, colours and shapes are easy to tell apart.
- It can confuse visually similar foods — for example **donuts and ice
  cream**, which are similar in colour and texture — as shown by the
  confusion matrix in the report.
- Calorie accuracy drops for **non-standard portion sizes**, because portion
  size is estimated from a 2D photo; this is the main limitation of the
  current approach.
- The classification report and confusion matrix from the evaluation are
  reproduced as figures in the project report (Figures 17–19).

## Tech stack

| Technology | Role |
| --- | --- |
| **Python 3** | Implementation language — chosen for its simplicity and its machine learning ecosystem (TensorFlow, PyTorch, scikit-learn) |
| **Flask** | Lightweight WSGI web framework; routing (`request`, `jsonify`) and the REST endpoints |
| **TensorFlow / Keras** | Loads and runs the pre-trained MobileNetV2 model (`food101_model.h5`) |
| **Pillow (PIL)** | Image loading and resizing (`Image.open`, resize to 224×224) |
| **NumPy** | Array handling — converting the image to an array, normalising pixel values, `argmax` over the prediction |
| **requests** | HTTP calls to the CalorieNinjas nutrition API |
| **json** | Parsing the CalorieNinjas response |

Flask was chosen for its simplicity, flexibility and fine-grained control
when building REST APIs. The model is served directly from the Flask app
rather than through a separate serving framework, which keeps the deployment
simple for a project of this size.

## Project structure

```
.
├── app.py             # Flask server: model loading, image
│                      # pre-processing, /predict and
│                      # /get-food-details endpoints
├── food101_model.h5   # Pre-trained MobileNetV2 model
├── food_list.txt      # The 18 recognised food class names
├── requirements.txt   # Python dependencies
├── .env.example       # Template for the CALORIE_NINJAS_API_KEY setting (placeholder only)
└── .gitignore         # Keeps .env and Python caches out of version control
```

## Setup

### Prerequisites

- Python 3
- A CalorieNinjas API key — the server queries the CalorieNinjas API for
  nutritional information, so a valid API key is required. Set it as the
  `CALORIE_NINJAS_API_KEY` environment variable before starting the server
  (see [Run](#run) below). Never put the key in the code or commit it.

### Run

```bash
# Install dependencies (run inside the project folder)
pip install -r requirements.txt

# Set your CalorieNinjas API key (get one at https://calorieninjas.com)
export CALORIE_NINJAS_API_KEY="your-key-here"

# Start the server
python app.py
```

The server exits with a clear error if `CALORIE_NINJAS_API_KEY` is not set.

The server runs on `http://0.0.0.0:5000`. To call it from the mobile app, use
your machine's local IP address on the same network, e.g.
`http://192.168.x.x:5000` (find it with `ipconfig` on Windows), and set that
address in `estimate_page.dart` in the Flutter app.

### Development environment

The project was developed on an HP Omen laptop (AMD Ryzen 5-4600H,
Windows 11) using Visual Studio Code with Python plugins; the model was
trained and tested in Anaconda Jupyter Notebook.

## Security notes

- The API currently runs in Flask **debug mode** (`app.run(debug=True)`) and
  is intended for **local development only** — do not expose it directly to
  the internet.
- The CalorieNinjas API key is read from the `CALORIE_NINJAS_API_KEY`
  environment variable at startup (`app.py` exits with an error if it is
  not set) and is never hard-coded or committed. A `.env.example` file
  shows the variable name with a placeholder value only, and `.gitignore`
  excludes `.env`, so a real key stays out of version control.
- **Rotate the key:** an earlier version of `app.py` contained a hard-coded
  key, so that key still exists in the repo's git history. Generate a new
  key in the CalorieNinjas dashboard and update the environment variable;
  treat the old key as compromised. Removing it from history entirely
  would require rewriting the repo's history (for example with
  `git filter-repo`), which changes commit hashes and needs everyone using
  the repo to re-clone — only do that if you decide it is worth it.
- The endpoints have no authentication of their own, so anyone who can reach
  the server can use them; add authentication (and HTTPS) before any public
  deployment.

## Limitations

- **One food item per photo** — the model classifies a single dish; a plate
  with several different foods is not recognised item by item.
- **18 food categories only** — dishes outside these classes cannot be
  recognised.
- **Portion size is estimated from a 2D photo** — calorie accuracy falls for
  non-standard portion sizes.
- **Visually similar foods** (for example donuts and ice cream) can be
  confused.
- **Photo quality matters** — lighting, camera angle and image quality all
  affect recognition.
- **Local server only** — the API runs on a local machine and is reachable
  only on the same network; it is not publicly hosted, and there is no
  authentication on the endpoints.

## Future work

Ideas identified in the project report for taking the system further:

- **Better portion size estimation** — 3D modelling / volume estimation,
  augmented reality or other computer vision techniques to measure portion
  size more precisely from a photo.
- **Multi-food item recognition** — identify and calculate calories for
  several foods in a single image.
- **A bigger, more diverse food database** — more categories, including
  regional cuisines and traditional dishes, so the tool works for a wider
  range of diets and cultures.
- **More nutritional metrics** — beyond calories and macronutrients, add
  micronutrients (vitamins and minerals) and dietary fibre.
- **Public hosting** — deploy on a cloud server (for example AWS EC2 or
  Heroku), with Nginx or Apache in front, Gunicorn as the application
  server, a domain name, and an SSL certificate from Let's Encrypt, plus
  logging, monitoring and backups so the service stays available.
- **User customisation and feedback loop** — let users enter custom portion
  sizes and ingredients, and feed corrections back so estimates improve
  over time.

## Related repositories

- [calorie_estimation_mobile_app](https://github.com/scarioEva/calorie_estimation_mobile_app)
  — Flutter app that captures food photos and displays the calorie estimates

## Project background

- **Report:** "Live Food Image Calorie Estimation Using Mobile App and
  Machine Learning", Akhil Ashokan (N1202438), MSc Computer Science,
  Nottingham Trent University, 2024.
- **Dataset:** Food-101 (Kaggle), 100,000+ images across 101 categories,
  with 18 categories used here.
- **Model:** MobileNetV2 (Sandler et al., 2018), trained by transfer
  learning; training code adapted from the Kaggle notebook "Food Image
  Classification" (2021).
- **Methodology:** Agile / Scrum, developed in two-to-four-week sprints with
  continuous testing and user feedback.

## Copyright and Licence

Copyright (c) 2024 Akhil Ashokan. All rights reserved. Shared for
portfolio viewing only. No copying, reuse, redistribution, or submission
as coursework without written permission. See the [LICENSE](LICENSE) file.
