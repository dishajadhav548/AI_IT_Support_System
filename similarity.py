"""
Similar Ticket Detection & Recommendation Engine
AI-Based Intelligent IT Support Ticket Management System

Uses TF-IDF Vector Space and Cosine Similarity to find the top 3
most similar historical resolved tickets and recommend proven solutions.
Calculates genuine mathematical cosine similarity scores.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure ml directory is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

class SimilarTicketEngine:
    """
    Engine to index historical IT support tickets in TF-IDF vector space
    and compute cosine similarity against incoming problem descriptions.
    """
    def __init__(self, dataset_path=None, models_dir=None):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.dataset_path = dataset_path or os.path.join(base_dir, "dataset", "tickets.csv")
        self.models_dir = models_dir or os.path.join(base_dir, "models")
        
        self.vectorizer_path = os.path.join(self.models_dir, "similarity_vectorizer.pkl")
        self.index_path = os.path.join(self.models_dir, "similarity_index.pkl")
        
        self.vectorizer = None
        self.historical_matrix = None
        self.historical_df = None
        
        self.load_or_build_index()

    def build_index(self):
        """Builds TF-IDF index from the dataset and saves artifacts."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")
            
        print(f"[+] Loading historical tickets from: {self.dataset_path}")
        self.historical_df = pd.read_csv(self.dataset_path)
        
        # Clean descriptions
        cleaned_docs = self.historical_df['description'].apply(clean_text)
        
        # Fit TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1
        )
        self.historical_matrix = self.vectorizer.fit_transform(cleaned_docs)
        
        # Serialize index for rapid inference in Flask app
        os.makedirs(self.models_dir, exist_ok=True)
        joblib.dump(self.vectorizer, self.vectorizer_path)
        joblib.dump({
            "matrix": self.historical_matrix,
            "df": self.historical_df
        }, self.index_path)
        print(f"[+] Similarity index built with {self.historical_matrix.shape[0]} documents and {self.historical_matrix.shape[1]} features.")
        print(f"[+] Saved similarity index to: {self.index_path}")

    def load_or_build_index(self):
        """Loads serialized similarity index if available, else builds from source."""
        if os.path.exists(self.vectorizer_path) and os.path.exists(self.index_path):
            try:
                self.vectorizer = joblib.load(self.vectorizer_path)
                data = joblib.load(self.index_path)
                self.historical_matrix = data["matrix"]
                self.historical_df = data["df"]
                return
            except Exception as e:
                print(f"[!] Warning: Could not load cached index ({e}), rebuilding...")
        
        self.build_index()

    def find_similar_tickets(self, new_description: str, top_k: int = 3) -> dict:
        """
        Finds top_k most similar historical tickets using Cosine Similarity.
        
        Args:
            new_description (str): Unseen problem description submitted by employee.
            top_k (int): Number of similar tickets to retrieve (default: 3).
            
        Returns:
            dict containing:
                - similar_tickets: List of dicts (ticket_id, description, category, priority, resolution, similarity_score, similarity_percentage)
                - recommended_solution: Best matching resolution string
                - recommendation_source: Ticket ID and similarity % attribution
                - disclaimer: Explicit notice that recommendation is similarity-based, not GenAI.
        """
        if not new_description or not isinstance(new_description, str) or not new_description.strip():
            return {
                "similar_tickets": [],
                "recommended_solution": "No description provided.",
                "recommendation_source": None,
                "disclaimer": "Recommendation is derived from historical ticket similarity and is NOT a generative AI answer."
            }

        # 1. Preprocess query
        cleaned_query = clean_text(new_description)
        
        # 2. Vectorize query
        query_vec = self.vectorizer.transform([cleaned_query])
        
        # 3. Calculate genuine Cosine Similarity against all historical vectors
        # cosine_similarity computes dot product of normalized TF-IDF vectors
        similarities = cosine_similarity(query_vec, self.historical_matrix)[0]
        
        # 4. Get top_k indices sorted descending
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        similar_tickets = []
        for idx in top_indices:
            score = float(similarities[idx])
            row = self.historical_df.iloc[idx]
            similar_tickets.append({
                "ticket_id": str(row["ticket_id"]),
                "description": str(row["description"]),
                "category": str(row["category"]),
                "priority": str(row["priority"]),
                "sentiment": str(row["sentiment"]),
                "resolution": str(row["resolution"]),
                "status": str(row["status"]),
                "similarity_score": round(score, 4),
                "similarity_percentage": round(score * 100, 1)
            })

        # 5. Extract Recommended Solution from top rank-1 ticket
        top_match = similar_tickets[0] if similar_tickets else None
        if top_match and top_match["similarity_score"] > 0.05:
            recommended_solution = top_match["resolution"]
            recommendation_source = f"Based on historical similarity with {top_match['ticket_id']} ({top_match['similarity_percentage']}%)"
        else:
            recommended_solution = "No sufficiently similar historical resolved ticket found. Ticket will be routed directly to an IT Support Specialist."
            recommendation_source = "No strong similarity match"

        return {
            "similar_tickets": similar_tickets,
            "recommended_solution": recommended_solution,
            "recommendation_source": recommendation_source,
            "disclaimer": "Recommendation is derived from historical ticket similarity and is NOT a generative AI answer."
        }


def test_similarity():
    print("=" * 70)
    print("      PHASE 6: SIMILAR TICKET DETECTION & SOLUTION RECOMMENDATION")
    print("=" * 70)
    
    engine = SimilarTicketEngine()
    
    test_queries = [
        "Internet is not working on my laptop.",
        "Wi-Fi connection stopped working on employee laptop.",
        "PostgreSQL database query running extremely slow and timing out.",
        "Employee forgot password and account is locked out of Windows.",
        "Received a suspicious phishing email pretending to be CEO asking for wire transfer.",
        "Printer on 2nd floor has paper jam error."
    ]

    for q in test_queries:
        print(f"\n[QUERY]: \"{q}\"")
        res = engine.find_similar_tickets(q, top_k=3)
        print("  Top 3 Similar Historical Tickets:")
        for idx, t in enumerate(res["similar_tickets"], 1):
            print(f"    {idx}. [{t['ticket_id']}] Similarity: {t['similarity_percentage']}% | Cat: {t['category']} | Prio: {t['priority']}")
            print(f"       Desc: {t['description']}")
            print(f"       Resolution: {t['resolution']}")
        print(f"  Recommended Solution: {res['recommended_solution']}")
        print(f"  Source: {res['recommendation_source']}")
        print(f"  Notice: {res['disclaimer']}")

    print("\n" + "=" * 70)
    print(">> PHASE 6 SIMILAR TICKET DETECTION ENGINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    test_similarity()
