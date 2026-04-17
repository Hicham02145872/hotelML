import unittest

import pandas as pd

from pipeline.training.aspect import train_aspect_classifier
from pipeline.training.sentiment import train_and_evaluate


class TestTraining(unittest.TestCase):
    def setUp(self):
        self.dataset = pd.DataFrame(
            [
                {"clean_text": "clean room friendly staff", "label": "positive", "aspect_labels": ["room", "service"]},
                {"clean_text": "dirty room rude reception", "label": "negative", "aspect_labels": ["room", "service", "cleanliness"]},
                {"clean_text": "good location near station", "label": "positive", "aspect_labels": ["location"]},
                {"clean_text": "breakfast was average", "label": "neutral", "aspect_labels": ["breakfast"]},
                {"clean_text": "overpriced for value", "label": "negative", "aspect_labels": ["value"]},
                {"clean_text": "pool and spa were nice", "label": "positive", "aspect_labels": ["pool"]},
                {"clean_text": "restaurant food was bad", "label": "negative", "aspect_labels": ["restaurant"]},
                {"clean_text": "city centre great location", "label": "neutral", "aspect_labels": ["location"]},
                {"clean_text": "service helpful and fast", "label": "positive", "aspect_labels": ["service"]},
                {"clean_text": "small room but clean", "label": "neutral", "aspect_labels": ["room", "cleanliness"]},
                {"clean_text": "excellent breakfast buffet", "label": "positive", "aspect_labels": ["breakfast"]},
                {"clean_text": "very noisy and dirty bathroom", "label": "negative", "aspect_labels": ["room", "cleanliness"]},
            ]
        )

    def test_train_sentiment(self):
        model_name, model, metrics = train_and_evaluate(self.dataset)
        self.assertIn(model_name, ["logistic_regression", "naive_bayes"])
        self.assertIn("validation_f1_weighted", metrics)
        self.assertIsNotNone(model)

    def test_train_aspect(self):
        model, mlb, metrics = train_aspect_classifier(self.dataset)
        self.assertTrue(len(mlb.classes_) > 0)
        self.assertIn("aspect_micro_f1", metrics)
        self.assertIsNotNone(model)


if __name__ == "__main__":
    unittest.main()