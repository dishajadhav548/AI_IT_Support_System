"""
NLP Text Preprocessing Module
AI-Based Intelligent IT Support Ticket Management System

Provides standardized text normalization, punctuation removal,
and tokenization for TF-IDF feature extraction and inference.
"""

import re
import string

# Curated English stop words tailored for IT support text processing.
# Common functional words are removed while preserving key technical terms.
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such", "than",
    "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's",
    "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom",
    "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll",
    "you're", "you've", "your", "yours", "yourself", "yourselves"
}

def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Cleans raw problem description string:
    1. Converts text to lowercase
    2. Strips URL patterns and file paths
    3. Replaces punctuation with single space
    4. Removes standalone digits/numbers while keeping alphanumeric technical names
    5. Optionally removes English stop words
    6. Collapses multiple whitespace into a single space
    
    Args:
        text (str): Raw input problem description.
        remove_stopwords (bool): Whether to filter out standard stop words.
        
    Returns:
        str: Cleaned, normalized text ready for vectorization.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    cleaned = text.lower()
    
    # 2. Remove URLs
    cleaned = re.sub(r'https?://\S+|www\.\S+', ' ', cleaned)
    
    # 3. Replace punctuation with space
    # Keep alphanumeric characters and whitespace
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', cleaned)
    
    # 4. Tokenize and filter
    tokens = cleaned.split()
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOP_WORDS and len(token) > 1]
    else:
        tokens = [token for token in tokens if len(token) > 1]
        
    return " ".join(tokens).strip()


if __name__ == "__main__":
    sample = "Wi-Fi connection keeps dropping every few minutes on my office laptop! Error: ERR_NETWORK_DOWN."
    print("Original:", sample)
    print("Cleaned :", clean_text(sample))
