import unittest

from pipeline.features.text import normalize_text, preprocess_text, tokenize_and_filter


class TestFeatures(unittest.TestCase):
    def test_normalize_text(self):
        text = "This Hotel is AMAZING!!! <b>Clean</b>"
        self.assertEqual(normalize_text(text), "this hotel is amazing clean")

    def test_tokenize_and_filter(self):
        tokens = tokenize_and_filter("this hotel is amazing and very clean")
        self.assertIn("hotel", tokens)
        self.assertIn("amazing", tokens)
        self.assertNotIn("is", tokens)

    def test_preprocess_text(self):
        processed = preprocess_text("The room was dirty, but staff were helpful")
        self.assertIn("room", processed)
        self.assertIn("dirty", processed)
        self.assertNotIn("the", processed)


if __name__ == "__main__":
    unittest.main()