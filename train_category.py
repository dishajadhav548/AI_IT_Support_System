"""
Category ML Model Training & Comparison Script
AI-Based Intelligent IT Support Ticket Management System

Performs:
1. Data loading and text cleaning
2. Stratified train/test split (80/20)
3. TF-IDF feature extraction (unigrams + bigrams)
4. Model comparison: Logistic Regression vs. Linear Support Vector Machine (LinearSVC)
5. Comprehensive evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
6. Model selection and serialization (.pkl & metrics.json)
"""

import os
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
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

def train_and_compare_category_models():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "dataset", "tickets.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    print("=" * 70)
    print("      PHASE 3: IT TICKET CATEGORY CLASSIFICATION PIPELINE")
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
    y = df['category']
    unique_categories = sorted(y.unique().tolist())
    print(f"    - Target categories ({len(unique_categories)}): {unique_categories}")

    # 3. Stratified Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    print(f"\n[3] Train/Test Split (Stratified 80/20):")
    print(f"    - Training samples   : {len(X_train)} (80%)")
    print(f"    - Testing samples    : {len(X_test)} (20%) - Exactly {len(X_test)//len(unique_categories)} per category")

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

    # 5. Define Candidate Classifiers
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        ),
        "Linear SVM (LinearSVC)": LinearSVC(
            C=1.0,
            random_state=42,
            dual='auto'
        )
    }

    results = {}
    print("\n[5] Training and Evaluating Candidate Models:")
    print("-" * 70)

    for name, clf in models.items():
        # Train
        clf.fit(X_train_tfidf, y_train)
        
        # Test predictions
        y_pred = clf.predict(X_test_tfidf)
        
        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0
        )
        p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )
        
        report_dict = classification_report(
            y_test, y_pred, target_names=unique_categories, output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_test, y_pred, target_names=unique_categories, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=unique_categories)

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
            "confusion_matrix": cm.tolist(),
            "predictions": y_pred.tolist()
        }

        print(f"==> Model: {name}")
        print(f"    - Accuracy           : {acc:.4f} ({acc*100:.2f}%)")
        print(f"    - Macro F1-Score     : {f1_macro:.4f}")
        print(f"    - Weighted F1-Score  : {f1_weighted:.4f}")
        print(f"    - Macro Precision    : {p_macro:.4f}")
        print(f"    - Macro Recall       : {r_macro:.4f}\n")

    # 6. Model Comparison Table
    print("=" * 70)
    print("             MODEL EVALUATION & COMPARISON SUMMARY")
    print("=" * 70)
    print(f"{'Model Architecture':<26} | {'Accuracy':<10} | {'Macro F1':<10} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 70)
    for name, res in results.items():
        print(f"{name:<26} | {res['accuracy']:<10.4f} | {res['f1_macro']:<10.4f} | {res['precision_macro']:<10.4f} | {res['recall_macro']:<10.4f}")
    print("-" * 70)

    # 7. Select Winner Model
    # Compare by Macro F1, tie-breaker on Accuracy
    winner_name = max(results.keys(), key=lambda k: (results[k]['f1_macro'], results[k]['accuracy']))
    winner_data = results[winner_name]
    print(f"\n[+] SELECTION DECISION:")
    print(f"    Selected Winner Model: '{winner_name}'")
    print(f"    Reason: Achieved superior Macro F1 ({winner_data['f1_macro']:.4f}) and Accuracy ({winner_data['accuracy']*100:.2f}%).")

    print(f"\n[+] Detailed Classification Report for Winner ({winner_name}):\n")
    print(winner_data['classification_report_text'])

    # 8. Save Model and Vectorizer Artifacts
    print("\n[8] Serializing Winning Model & TF-IDF Vectorizer...")
    model_save_path = os.path.join(models_dir, "category_model.pkl")
    vec_save_path = os.path.join(models_dir, "category_vectorizer.pkl")
    metrics_save_path = os.path.join(models_dir, "category_metrics.json")
    cm_plot_path = os.path.join(models_dir, "category_confusion_matrix.png")

    joblib.dump(winner_data["model_obj"], model_save_path)
    joblib.dump(vectorizer, vec_save_path)
    print(f"    - Saved Model to       : {model_save_path}")
    print(f"    - Saved Vectorizer to  : {vec_save_path}")

    # Prepare metrics payload for Admin ML Analytics view
    metrics_payload = {
        "model_type": "Category Classification",
        "selected_model": winner_name,
        "classes": unique_categories,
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
            "accuracy": round(winner_data["accuracy"] * 100, 2),
            "precision": round(winner_data["precision_macro"] * 100, 2),
            "recall": round(winner_data["recall_macro"] * 100, 2),
            "f1_score": round(winner_data["f1_macro"] * 100, 2),
            "confusion_matrix": winner_data["confusion_matrix"],
            "classification_report": winner_data["classification_report_dict"]
        }
    }

    with open(metrics_save_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=4)
    print(f"    - Saved Test Metrics to: {metrics_save_path}")

    # 9. Plot Confusion Matrix
    print("\n[9] Plotting Confusion Matrix...")
    cm_arr = np.array(winner_data["confusion_matrix"])
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=unique_categories,
        yticklabels=unique_categories,
        cbar=True
    )
    plt.title(f"Category Model Confusion Matrix ({winner_name})\nTest Set Accuracy: {winner_data['accuracy']*100:.2f}%", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Predicted Category", fontsize=11, fontweight='bold')
    plt.ylabel("Actual Category", fontsize=11, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"    - Saved Confusion Matrix Plot to: {cm_plot_path}")

    # 10. Test Inferences on Unseen Real-World Tickets
    print("\n[10] Real-World Inference Test on Unseen Sample Issues:")
    test_queries = [
        "Wi-Fi connection stopped working on my employee laptop and can't connect to office router.",
        "Laptop keyboard spacebar key is stuck and screen is flickering.",
        "Excel crashes every time I open the macro spreadsheet with VBA error.",
        "PostgreSQL database query is deadlocked and blocking customer checkout.",
        "Please reset my account password, I have been locked out of Windows.",
        "Received a suspicious email from external address claiming to be CEO asking for money.",
        "Outlook is not sending outgoing emails, they are all stuck in outbox.",
        "Production Linux web server returned 500 internal server error and CPU is 100%."
    ]

    for q in test_queries:
        cleaned_q = clean_text(q)
        vec_q = vectorizer.transform([cleaned_q])
        pred_cat = winner_data["model_obj"].predict(vec_q)[0]
        print(f"    * Query: \"{q[:60]}...\"")
        print(f"      -> Predicted Category: [{pred_cat}]")

    print("\n" + "=" * 70)
    print(">> PHASE 3 CATEGORY MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    train_and_compare_category_models()
