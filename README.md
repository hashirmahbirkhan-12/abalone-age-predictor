

# Abalone Age Predictor

A Flask web app that predicts the number of rings (age) of an abalone from its physical measurements, using an Artificial Neural Network (ANN) built with TensorFlow/Keras.

## Dataset
- Name: Abalone
- Source: UCI Machine Learning Repository
- Link: https://archive.ics.uci.edu/dataset/1/abalone
- Problem type: Regression (target: Rings; age is about Rings + 1.5 years)

## Model
- Input: 10 features (7 numeric measurements + one-hot encoded Sex)
- Architecture: Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1)
- Optimizer: Adam, Loss: MSE
- Numeric features scaled with StandardScaler

## Project Files
- `app.py`: Flask application
- `templates/`: HTML pages (form and result)
- `model.keras`, `scaler.pkl`, `feature_order.json`: saved model and preprocessing objects
- `requirements.txt`, `Dockerfile`: dependencies and deployment

## Run Locally
1. Install Python 3.12 and clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Start the app: `python app.py`
4. Open http://localhost:7860

## How to Use
1. Choose the Sex of the abalone.
2. Enter the seven measurements in the dataset's units (for example Length 0.455, Diameter 0.365, Height 0.095).
3. Click Predict to see the predicted rings and estimated age.

Deployed on Render as a Docker web service: [add your live URL here once it is deployed]
