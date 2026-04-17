import unittest

import pandas as pd

from pipeline.inference.predict import predict_all
from pipeline.training.aspect import train_aspect_classifier
from pipeline.training.sentiment import train_and_evaluate


class TestInference(unittest.TestCase):
    def test_predict_all(self):
        dataset = pd.DataFrame(
            [
                {"clean_text": "clean room friendly staff", "label": "positive", "aspect_labels": ["room", "service"]},
                {"clean_text": "dirty room rude reception", "label": "negative", "aspect_labels": ["room", "cleanliness", "service"]},
                {"clean_text": "breakfast was average", "label": "neutral", "aspect_labels": ["breakfast"]},
                {"clean_text": "great location close station", "label": "positive", "aspect_labels": ["location"]},
                {"clean_text": "overpriced and bad value", "label": "negative", "aspect_labels": ["value"]},
                {"clean_text": "pool was excellent", "label": "positive", "aspect_labels": ["pool"]},
                {"clean_text": "restaurant service was poor", "label": "negative", "aspect_labels": ["restaurant", "service"]},
                {"clean_text": "location was okay", "label": "neutral", "aspect_labels": ["location"]},
                {"clean_text": "room was tiny but clean", "label": "neutral", "aspect_labels": ["room", "cleanliness"]},
                {"clean_text": "amazing breakfast and staff", "label": "positive", "aspect_labels": ["breakfast", "service"]},
                {"clean_text": "value was not good", "label": "negative", "aspect_labels": ["value"]},
                {"clean_text": "pool area was average", "label": "neutral", "aspect_labels": ["pool"]},
            ]
        )

        _, sentiment_model, _ = train_and_evaluate(dataset)
        aspect_model, mlb, _ = train_aspect_classifier(dataset)
        predictions = predict_all(sentiment_model, aspect_model, mlb, dataset)

        self.assertIn("pred_label", predictions.columns)
        self.assertIn("pred_aspects", predictions.columns)
        self.assertEqual(len(predictions), len(dataset))


if __name__ == "__main__":
    unittest.main()