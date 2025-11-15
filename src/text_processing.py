import pandas as pd
import numpy as np
import string
from nltk.tokenize import sent_tokenize, word_tokenize

def clean_text(text):
    """
    Cleans the text by converting to lowercase and removing punctuation.
    """
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def calculate_perplexity(text):
    """
    Calculates a simplified perplexity score.
    In a real scenario, this would involve a language model.
    Here, we'll use a simple proxy: the inverse of the average word frequency.
    A higher score suggests less predictable (more complex) text.
    """
    # Tokenize the text
    words = word_tokenize(text)
    if not words:
        return 0

    # Calculate word frequencies
    word_freq = pd.Series(words).value_counts() / len(words)

    # Calculate a simplified perplexity score
    # We'll use the inverse of the average frequency as a proxy
    # We add a small epsilon to avoid division by zero
    perplexity = 1 / (np.mean(word_freq) + 1e-9)

    return perplexity

def calculate_burstiness(text):
    """
    Calculates the burstiness of the text, which is the standard
    deviation of sentence lengths. Higher burstiness means more
    variation in sentence length.
    """
    sentences = sent_tokenize(text)
    if len(sentences) <= 1:
        return 0

    sentence_lengths = [len(word_tokenize(s)) for s in sentences]
    return np.std(sentence_lengths)

def process_text_data(df):
    """
    Applies all preprocessing and feature engineering steps to the
    input DataFrame.
    """
    # Clean the text first
    df['cleaned_text'] = df['text'].apply(clean_text)

    # Calculate features on the cleaned text
    df['perplexity'] = df['cleaned_text'].apply(calculate_perplexity)
    df['burstiness'] = df['cleaned_text'].apply(calculate_burstiness)

    return df

if __name__ == "__main__":
    # Example of how to use the functions
    try:
        df = pd.read_csv('data/text_data.csv')
        processed_df = process_text_data(df)
        print("Feature engineering complete.")
        print(processed_df.head())

        # Save the processed data
        processed_df.to_csv('data/processed_text_data.csv', index=False)
        print("\nProcessed data saved to data/processed_text_data.csv")

    except FileNotFoundError:
        print("Error: The file 'data/text_data.csv' was not found.")
        print("Please run the data_collection.py script first.")
