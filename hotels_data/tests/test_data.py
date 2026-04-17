import unittest

import pandas as pd

from pipeline.data.dataset import build_dataset, sentiment_label


class TestData(unittest.TestCase):
    def test_sentiment_label(self):
        self.assertEqual(sentiment_label(9.0), "positive")
        self.assertEqual(sentiment_label(6.5), "neutral")
        self.assertEqual(sentiment_label(4.0), "negative")

    def test_build_dataset(self):
        reviews = pd.DataFrame(
            [
                {"title": "Great stay", "positiveText": "Clean room and friendly staff", "negativeText": None, "reviewScore": 9.0},
                {"title": "Bad", "positiveText": None, "negativeText": "Dirty room", "reviewScore": 3.0},
            ]
        )
        dataset = build_dataset(reviews)
        self.assertEqual(len(dataset), 2)
        self.assertIn("clean_text", dataset.columns)
        self.assertIn("aspect_labels", dataset.columns)


if __name__ == "__main__":
    unittest.main()