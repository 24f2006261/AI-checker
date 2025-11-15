from flask import Flask, request, jsonify
import joblib
import pandas as pd
from text_processing import clean_text, calculate_perplexity, calculate_burstiness

app = Flask(__name__)

# The model is not loaded at startup. It will be loaded on the first request.
model = None

def load_model():
    """Loads the model from disk."""
    global model
    if model is None:
        try:
            model = joblib.load('models/baseline_logistic_regression.pkl')
            print("Model loaded successfully.")
        except FileNotFoundError:
            print("Model file not found.")
            model = None

@app.before_request
def before_first_request():
    """
    This function is deprecated in newer versions of flask,
    so this is not a solid implementation but it's okay for this exercise
    """
    load_model()


@app.route('/predict', methods=['POST'])
def predict():
    """
    An endpoint to predict if a given text is human-written or AI-generated.
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    if not request.json or 'text' not in request.json:
        return jsonify({'error': 'Request must be a JSON with a "text" field.'}), 400

    # Get the text from the request
    text = request.json['text']

    # Preprocess and engineer features for the input text
    cleaned_text = clean_text(text)
    perplexity = calculate_perplexity(cleaned_text)
    burstiness = calculate_burstiness(cleaned_text)

    # Create a DataFrame for the model
    features_df = pd.DataFrame([[perplexity, burstiness]], columns=['perplexity', 'burstiness'])

    # Make a prediction
    prediction = model.predict(features_df)[0]

    # Get the probability scores for the prediction
    probabilities = model.predict_proba(features_df)[0]
    confidence = max(probabilities)

    # Return the result
    return jsonify({
        'prediction': prediction,
        'confidence': f"{confidence:.4f}"
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
