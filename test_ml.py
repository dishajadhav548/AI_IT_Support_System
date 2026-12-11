"""
Machine Learning & NLP Unit Test Suite
AI-Based Intelligent IT Support Ticket Management System
"""

import os
import sys
import unittest
import joblib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.preprocess import clean_text
from ml.similarity import SimilarTicketEngine

class TestMachineLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        cls.cat_model = joblib.load(os.path.join(cls.models_dir, "category_model.pkl"))
        cls.cat_vec = joblib.load(os.path.join(cls.models_dir, "category_vectorizer.pkl"))
        cls.prio_model = joblib.load(os.path.join(cls.models_dir, "priority_model.pkl"))
        cls.prio_vec = joblib.load(os.path.join(cls.models_dir, "priority_vectorizer.pkl"))
        cls.sent_model = joblib.load(os.path.join(cls.models_dir, "sentiment_model.pkl"))
        cls.sent_vec = joblib.load(os.path.join(cls.models_dir, "sentiment_vectorizer.pkl"))
        cls.sim_engine = SimilarTicketEngine()

    def test_01_preprocessing_normalization(self):
        raw = "Wi-Fi connection is DOWN! Check https://status.wifi.com for details..."
        cleaned = clean_text(raw)
        self.assertNotIn("https", cleaned)
        self.assertNotIn("!", cleaned)
        self.assertIn("wi", cleaned)
        self.assertIn("fi", cleaned)

    def test_02_category_prediction_network(self):
        text = "Wi-Fi router disconnected and no internet connection across the entire floor."
        vec = self.cat_vec.transform([clean_text(text)])
        pred = self.cat_model.predict(vec)[0]
        self.assertEqual(pred, "Network")

    def test_03_category_prediction_database(self):
        text = "PostgreSQL database query deadlock error on transactional billing tables."
        vec = self.cat_vec.transform([clean_text(text)])
        pred = self.cat_model.predict(vec)[0]
        self.assertEqual(pred, "Database")

    def test_04_priority_prediction_critical(self):
        text = "Urgent: Core router rebooting in loop, all enterprise internet down!"
        vec = self.prio_vec.transform([clean_text(text)])
        pred = self.prio_model.predict(vec)[0]
        self.assertIn(pred, ["Critical", "High"])

    def test_05_sentiment_prediction_positive(self):
        text = "Thank you so much for restoring our database so rapidly, outstanding support!"
        vec = self.sent_vec.transform([clean_text(text, remove_stopwords=False)])
        pred = self.sent_model.predict(vec)[0]
        self.assertEqual(pred, "Positive")

    def test_06_similarity_engine_top_3(self):
        query = "Laptop screen has visible lines and flickers continuously."
        res = self.sim_engine.find_similar_tickets(query, top_k=3)
        self.assertEqual(len(res["similar_tickets"]), 3)
        self.assertGreater(res["similar_tickets"][0]["similarity_score"], 0.20)
        self.assertIn("resolution", res["similar_tickets"][0])
        self.assertIsNotNone(res["recommended_solution"])
        self.assertIn("NOT a generative AI", res["disclaimer"])

if __name__ == "__main__":
    unittest.main()
