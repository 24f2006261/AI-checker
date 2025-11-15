# In a real-world scenario, this script would use APIs to fetch human-written text
# from sources like Wikipedia and generate AI text using a language model.
# For this exercise, we will simulate this process by creating a dummy dataset.

import os
import pandas as pd

def create_dummy_data():
    """
    Creates a dummy dataset of human-written and AI-generated text
    and saves it to a CSV file.
    """
    data = {
        'text': [
            # Human-written samples
            "The quick brown fox jumps over the lazy dog.",
            "She sells seashells by the seashore.",
            "To be or not to be, that is the question.",
            "I have a dream that one day this nation will rise up.",
            "The old man and the sea is a classic novel.",

            # AI-generated samples
            "The fast, cinnamon-colored fox gracefully leaps across the slumbering canine.",
            "She markets marine bivalve exoskeletons along the coastal shoreline.",
            "The fundamental query revolves around the dichotomy of existence versus non-existence.",
            "It is my aspiration that this country will, at a future time, ascend.",
            "The elderly gentleman and the ocean is a renowned literary work."
        ],
        'label': [
            'human', 'human', 'human', 'human', 'human',
            'ai', 'ai', 'ai', 'ai', 'ai'
        ]
    }

    df = pd.DataFrame(data)

    # Ensure the data directory exists
    os.makedirs('data', exist_ok=True)

    # Save the DataFrame to a CSV file
    df.to_csv('data/text_data.csv', index=False)
    print("Dummy data created and saved to data/text_data.csv")

if __name__ == "__main__":
    create_dummy_data()
