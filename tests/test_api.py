import unittest
import json
import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from app import app

class TestAPI(unittest.TestCase):

    def setUp(self):
        """
        Set up a test client for the Flask application.
        """
        self.app = app.test_client()
        self.app.testing = True

    def test_predict_endpoint(self):
        """
        Tests the /predict endpoint to ensure it returns a valid response.
        """
        # Define a sample payload
        payload = {'text': 'This is a test sentence.'}

        # Send a POST request to the /predict endpoint
        response = self.app.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )

        # Check that the response status code is 200 (OK)
        self.assertEqual(response.status_code, 200)

        # Parse the JSON response
        data = json.loads(response.get_data(as_text=True))

        # Check that the response contains the expected keys
        self.assertIn('prediction', data)
        self.assertIn('confidence', data)

        # Check that the prediction is either 'human' or 'ai'
        self.assertIn(data['prediction'], ['human', 'ai'])

if __name__ == '__main__':
    unittest.main()
