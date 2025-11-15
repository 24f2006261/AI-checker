# AI-Generated Text Detector

This project is a Python application designed to distinguish between human-written and AI-generated text. It uses a machine learning model to analyze text and classify it as either "human" or "ai".

## Project Structure

- `data/`: Contains the datasets used for training and evaluation.
- `src/`: Contains the Python source code for the project.
- `models/`: Contains the trained machine learning models.
- `tests/`: Contains the unit and integration tests.

## Setup

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the NLTK data:**
    ```bash
    python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
    ```

## How to Run

The project is divided into several steps. Here's how to run them in order:

### 1. Data Collection

This step creates a dummy dataset for training the models.

```bash
python3 src/data_collection.py
```

This will create a `text_data.csv` file in the `data/` directory.

### 2. Feature Engineering

This step processes the raw text data and engineers features for the baseline model.

```bash
python3 src/text_processing.py
```

This will create a `processed_text_data.csv` file in the `data/` directory.

### 3. Model Training

You can train either the baseline or the advanced model.

**Baseline Model:**

```bash
python3 src/baseline_model.py
```

This will train a Logistic Regression model and save it to `models/baseline_logistic_regression.pkl`.

**Advanced Model:**

```bash
python3 src/advanced_model.py
```

This will fine-tune a BERT model and save it to the `models/advanced_bert_model` directory.

### 4. Evaluation

This step evaluates the performance of the trained models on the test set.

```bash
python3 src/evaluation.py
```

### 5. Run the API

This will start a Flask web server that exposes a `/predict` endpoint for making predictions.

```bash
python3 src/app.py
```

The server will be running at `http://127.0.0.1:5000`. You can send a POST request to the `/predict` endpoint with a JSON payload containing the text to be classified:

```bash
curl -X POST -H "Content-Type: application/json" -d '{"text": "This is a test sentence."}' http://127.0.0.1:5000/predict
```
