"""
Sentiment ML Model Training & Evaluation Script
AI-Based Intelligent IT Support Ticket Management System

Predicts ticket customer sentiment:
- Negative
- Neutral
- Positive

Uses NLP text preprocessing, TF-IDF vectorization, class-balanced supervised
learning, and computes full genuine test-set evaluation metrics.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# Ensure ml directory is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

def train_and_evaluate_sentiment_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "dataset", "tickets.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("=" * 70)
    print("      PHASE 5: IT TICKET SENTIMENT CLASSIFICATION PIPELINE")
    print("=" * 70)

    # 1. Load Data
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"\n[1] Loaded {len(df)} records from dataset/tickets.csv")

    # 2. Text Preprocessing
    print("[2] Preprocessing ticket descriptions using NLP pipeline...")
    # Note: For sentiment, we retain common sentiment words by passing remove_stopwords=False or custom cleaning
    # Keeping negative and positive markers like 'not', 'can't', 'thank', 'great'
    df['cleaned_text'] = df['description'].apply(lambda x: clean_text(x, remove_stopwords=False))

    X = df['cleaned_text']
    y = df['sentiment']
    
    sentiment_order = ["Negative", "Neutral", "Positive"]
    print(f"    - Target sentiment classes: {sentiment_order}")
    print("    - Class counts in dataset:")
    for s in sentiment_order:
        count = (y == s).sum()
        print(f"       * {s:10} : {count:3} tickets ({count/len(df)*100:.1f}%)")

    # 3. Stratified Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    print(f"\n[3] Train/Test Split (Stratified 80/20):")
    print(f"    - Training samples   : {len(X_train)} (80%)")
    print(f"    - Testing samples    : {len(X_test)} (20%)")
    for s in sentiment_order:
        print(f"       * {s:10} -> Train: {(y_train == s).sum():2} | Test: {(y_test == s).sum():2}")

    # 4. TF-IDF Feature Extraction
    print("\n[4] Extracting TF-IDF Features (unigrams + bigrams)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"    - Vocabulary size : {len(vectorizer.vocabulary_)} features")
    print(f"    - TF-IDF Shape    : Train {X_train_tfidf.shape}, Test {X_test_tfidf.shape}")

    # 5. Candidate Classifiers with Balanced Class Weights
    candidates = {
        "Logistic Regression (Balanced)": LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        ),
        "Linear SVM (Balanced)": LinearSVC(
            C=1.0,
            class_weight='balanced',
            random_state=42,
            dual='auto'
        )
    }

    results = {}
    print("\n[5] Training and Evaluating Candidate Classifiers:")
    print("-" * 70)

    for name, clf in candidates.items():
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)

        acc = accuracy_score(y_test, y_pred)
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=sentiment_order, average='macro', zero_division=0
        )
        p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=sentiment_order, average='weighted', zero_division=0
        )
        report_dict = classification_report(
            y_test, y_pred, labels=sentiment_order, target_names=sentiment_order, output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_test, y_pred, labels=sentiment_order, target_names=sentiment_order, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=sentiment_order)

        results[name] = {
            "model_obj": clf,
            "accuracy": float(acc),
            "precision_macro": float(p_macro),
            "recall_macro": float(r_macro),
            "f1_macro": float(f1_macro),
            "precision_weighted": float(p_weighted),
            "recall_weighted": float(r_weighted),
            "f1_weighted": float(f1_weighted),
            "classification_report_dict": report_dict,
            "classification_report_text": report_text,
            "confusion_matrix": cm.tolist()
        }

        print(f"==> Architecture: {name}")
        print(f"    - Accuracy           : {acc:.4f} ({acc*100:.2f}%)")
        print(f"    - Macro F1-Score     : {f1_macro:.4f}")
        print(f"    - Weighted F1-Score  : {f1_weighted:.4f}")
        print(f"    - Macro Precision    : {p_macro:.4f}")
        print(f"    - Macro Recall       : {r_macro:.4f}\n")

    # 6. Comparison Summary
    print("=" * 70)
    print("             SENTIMENT MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Model Architecture':<32} | {'Accuracy':<10} | {'Macro F1':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 70)
    for name, res in results.items():
        print(f"{name:<32} | {res['accuracy']:<10.4f} | {res['f1_macro']:<10.4f} | {res['precision_macro']:<10.4f} | {res['recall_macro']:<10.4f}")
    print("-" * 70)

    # 7. Select Best Model
    winner_name = max(results.keys(), key=lambda k: (results[k]['f1_macro'], results[k]['accuracy']))
    winner = results[winner_name]
    print(f"\n[+] SELECTION DECISION:")
    print(f"    Selected Winner Model: '{winner_name}'")
    print(f"    Reason: Highest Macro F1 score ({winner['f1_macro']:.4f}) and Accuracy ({winner['accuracy']*100:.2f}%).")

    print(f"\n[+] Detailed Classification Report for Winner ({winner_name}):\n")
    print(winner['classification_report_text'])

    # 8. Save Model and Vectorizer
    print("\n[8] Serializing Sentiment Model Artifacts...")
    model_save_path = os.path.join(models_dir, "sentiment_model.pkl")
    vec_save_path = os.path.join(models_dir, "sentiment_vectorizer.pkl")
    metrics_save_path = os.path.join(models_dir, "sentiment_metrics.json")
    cm_plot_path = os.path.join(models_dir, "sentiment_confusion_matrix.png")

    joblib.dump(winner["model_obj"], model_save_path)
    joblib.dump(vectorizer, vec_save_path)
    print(f"    - Saved Model to       : {model_save_path}")
    print(f"    - Saved Vectorizer to  : {vec_save_path}")

    metrics_payload = {
        "model_type": "Sentiment Classification",
        "selected_model": winner_name,
        "classes": sentiment_order,
        "test_samples_total": len(y_test),
        "comparison": {
            k: {
                "accuracy": round(v["accuracy"] * 100, 2),
                "f1_macro": round(v["f1_macro"] * 100, 2),
                "precision_macro": round(v["precision_macro"] * 100, 2),
                "recall_macro": round(v["recall_macro"] * 100, 2)
            } for k, v in results.items()
        },
        "winner_metrics": {
            "accuracy": round(winner["accuracy"] * 100, 2),
            "precision": round(winner["precision_macro"] * 100, 2),
            "recall": round(winner["recall_macro"] * 100, 2),
            "f1_score": round(winner["f1_macro"] * 100, 2),
            "confusion_matrix": winner["confusion_matrix"],
            "classification_report": winner["classification_report_dict"]
        }
    }

    with open(metrics_save_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=4)
    print(f"    - Saved Test Metrics to: {metrics_save_path}")

    # 9. Plot Confusion Matrix
    print("\n[9] Plotting Sentiment Confusion Matrix...")
    cm_arr = np.array(winner["confusion_matrix"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=sentiment_order,
        yticklabels=sentiment_order,
        cbar=True
    )
    plt.title(f"Sentiment Model Confusion Matrix ({winner_name})\nTest Set Accuracy: {winner['accuracy']*100:.2f}%", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Predicted Sentiment", fontsize=11, fontweight='bold')
    plt.ylabel("Actual Sentiment", fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"    - Saved Confusion Matrix Plot to: {cm_plot_path}")

    # 10. Sample Inference Verification
    print("\n[10] Real-World Inference Test Across Sentiment Classes:")
    samples = [
        ("Urgent: Core router rebooting in loop, all enterprise internet down!", "Negative"),
        ("Laptop battery drains in 20 minutes with swelling, very dangerous situation.", "Negative"),
        ("Requesting access permissions to Marketing shared folder on network drive.", "Neutral"),
        ("Please add database column 'is_verified' BOOLEAN to user_profiles table.", "Neutral"),
        ("Thank you so much for restoring our deleted staging table so rapidly, great work!", "Positive"),
        ("Very glad to see our two-factor authentication blocked an unauthorized login, thanks team!", "Positive")
    ]

    for text, expected in samples:
        c_text = clean_text(text, remove_stopwords=False)
        vec = vectorizer.transform([c_text])
        pred = winner["model_obj"].predict(vec)[0]
        status = "MATCH" if pred == expected else "MISMATCH"
        print(f"    * [{expected:<8}] Predicted: [{pred:<8}] ({status}) -> \"{text[:50]}...\"")

    print("\n" + "=" * 70)
    print(">> PHASE 5 SENTIMENT MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    train_and_evaluate_sentiment_model()
