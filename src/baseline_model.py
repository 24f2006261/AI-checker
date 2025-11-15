import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

def train_baseline_model():
    """
    Trains a baseline Logistic Regression model on the engineered features.
    """
    # Load the processed data
    try:
        df = pd.read_csv('data/processed_text_data.csv')
    except FileNotFoundError:
        print("Error: The file 'data/processed_text_data.csv' was not found.")
        print("Please run the text_processing.py script first.")
        return

    # Define features (X) and target (y)
    features = ['perplexity', 'burstiness']
    X = df[features]
    y = df['label']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Initialize and train the Logistic Regression model
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    # Evaluate the model on the test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Baseline model accuracy: {accuracy:.4f}")

    # Ensure the models directory exists
    os.makedirs('models', exist_ok=True)

    # Save the trained model
    joblib.dump(model, 'models/baseline_logistic_regression.pkl')
    print("Baseline model trained and saved to models/baseline_logistic_regression.pkl")

if __name__ == "__main__":
    train_baseline_model()
