import unittest
import sys
import os

# Add the src directory to the Python path to allow for module imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from text_processing import clean_text, calculate_perplexity, calculate_burstiness

class TestTextProcessing(unittest.TestCase):

    def test_clean_text(self):
        """
        Tests that the text cleaning function correctly lowercases
        and removes punctuation.
        """
        text = "Hello, World! This is a TEST."
        expected = "hello world this is a test"
        self.assertEqual(clean_text(text), expected)

    def test_calculate_perplexity(self):
        """
        Tests the perplexity calculation. Since it's a simplified proxy,
        we'll check for a reasonable output.
        """
        text = "the quick brown fox"
        self.assertGreater(calculate_perplexity(text), 0)

    def test_calculate_burstiness(self):
        """
        Tests the burstiness calculation. A text with sentences of
        varying lengths should have a non-zero burstiness.
        """
        text = "This is a sentence. This is another sentence, but it is longer."
        self.assertGreater(calculate_burstiness(text), 0)

    def test_calculate_burstiness_single_sentence(self):
        """
        Tests that the burstiness is 0 for a single sentence.
        """
        text = "This is just one sentence."
        self.assertEqual(calculate_burstiness(text), 0)

if __name__ == '__main__':
    unittest.main()
