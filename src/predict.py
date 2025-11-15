import argparse
import joblib
import pandas as pd
from text_processing import clean_text, calculate_perplexity, calculate_burstiness

def predict_text(text):
    """
    Predicts if a given text is human-written or AI-generated using the baseline model.
    """
    # Load the trained baseline model
    try:
        model = joblib.load('models/baseline_logistic_regression.pkl')
    except FileNotFoundError:
        print("Error: The baseline model was not found. Please train the model first.")
        return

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

    # Print the results
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict if a text is human-written or AI-generated.")
    parser.add_argument("text", type=str, help="The text to classify.")
    args = parser.parse_args()

    predict_text(args.text)
