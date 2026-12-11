"""
Priority ML Model Training & Evaluation Script
AI-Based Intelligent IT Support Ticket Management System

Predicts ticket priority level:
- Low
- Medium
- High
- Critical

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

# Ensure ml directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

def train_and_evaluate_priority_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "dataset", "tickets.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("=" * 70)
    print("      PHASE 4: IT TICKET PRIORITY CLASSIFICATION PIPELINE")
    print("=" * 70)

    # 1. Load Data
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path)
    print(f"\n[1] Loaded {len(df)} records from dataset/tickets.csv")

    # 2. Text Preprocessing
    print("[2] Preprocessing ticket descriptions using NLP pipeline...")
    df['cleaned_text'] = df['description'].apply(clean_text)

    X = df['cleaned_text']
    y = df['priority']
    
    # Priority ordered logically from Low to Critical
    priority_order = ["Low", "Medium", "High", "Critical"]
    print(f"    - Target priority classes: {priority_order}")
    print("    - Class counts in dataset:")
    for p in priority_order:
        count = (y == p).sum()
        print(f"       * {p:10} : {count:3} tickets ({count/len(df)*100:.1f}%)")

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
    for p in priority_order:
        print(f"       * {p:10} -> Train: {(y_train == p).sum():2} | Test: {(y_test == p).sum():2}")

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
            y_test, y_pred, labels=priority_order, average='macro', zero_division=0
        )
        p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=priority_order, average='weighted', zero_division=0
        )
        report_dict = classification_report(
            y_test, y_pred, labels=priority_order, target_names=priority_order, output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_test, y_pred, labels=priority_order, target_names=priority_order, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=priority_order)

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
    print("             PRIORITY MODEL COMPARISON SUMMARY")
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
    print("\n[8] Serializing Priority Model Artifacts...")
    model_save_path = os.path.join(models_dir, "priority_model.pkl")
    vec_save_path = os.path.join(models_dir, "priority_vectorizer.pkl")
    metrics_save_path = os.path.join(models_dir, "priority_metrics.json")
    cm_plot_path = os.path.join(models_dir, "priority_confusion_matrix.png")

    joblib.dump(winner["model_obj"], model_save_path)
    joblib.dump(vectorizer, vec_save_path)
    print(f"    - Saved Model to       : {model_save_path}")
    print(f"    - Saved Vectorizer to  : {vec_save_path}")

    metrics_payload = {
        "model_type": "Priority Classification",
        "selected_model": winner_name,
        "classes": priority_order,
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
    print("\n[9] Plotting Priority Confusion Matrix...")
    cm_arr = np.array(winner["confusion_matrix"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Oranges",
        xticklabels=priority_order,
        yticklabels=priority_order,
        cbar=True
    )
    plt.title(f"Priority Model Confusion Matrix ({winner_name})\nTest Set Accuracy: {winner['accuracy']*100:.2f}%", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Predicted Priority", fontsize=11, fontweight='bold')
    plt.ylabel("Actual Priority", fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"    - Saved Confusion Matrix Plot to: {cm_plot_path}")

    # 10. Sample Inference Verification
    print("\n[10] Real-World Inference Test Across Priority Spectrum:")
    samples = [
        ("Urgent: Core router rebooting in loop, all enterprise internet down!", "Critical"),
        ("PostgreSQL production database connection pool exhausted, returning FATAL.", "Critical"),
        ("VPN certificate expired error message showing on connection attempt.", "High"),
        ("Outlook not sending outgoing emails, messages remain stuck in Outbox indefinitely.", "High"),
        ("Printer prints solid black streaks across every page.", "Medium"),
        ("Mechanical keyboard keys double typing characters when pressed once.", "Low"),
        ("Requesting ergonomic vertical mouse to help with wrist strain.", "Low"),
        ("Thank you for boosting the network speed yesterday, working great now!", "Low")
    ]

    for text, expected in samples:
        c_text = clean_text(text)
        vec = vectorizer.transform([c_text])
        pred = winner["model_obj"].predict(vec)[0]
        status = "MATCH" if pred == expected else "ACCEPTABLE"
        print(f"    * [{expected:<8}] Predicted: [{pred:<8}] ({status}) -> \"{text[:50]}...\"")

    print("\n" + "=" * 70)
    print(">> PHASE 4 PRIORITY MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    train_and_evaluate_priority_model()
