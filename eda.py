"""
Exploratory Data Analysis (EDA) & Dataset Validation Script
AI-Based Intelligent IT Support Ticket Management System
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/script execution
import matplotlib.pyplot as plt
import seaborn as sns

def clean_text_basic(text):
    """Basic NLP text cleaning: lowercase, remove special characters, remove extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_eda():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "dataset", "tickets.csv")
    eda_output_dir = os.path.join(base_dir, "dataset", "eda_report")
    processed_path = os.path.join(base_dir, "dataset", "processed_tickets.csv")

    os.makedirs(eda_output_dir, exist_ok=True)

    print("=" * 65)
    print("      EXPLORATORY DATA ANALYSIS (EDA) & DATASET AUDIT")
    print("=" * 65)

    if not os.path.exists(dataset_path):
        print(f"[-] Error: Dataset file not found at {dataset_path}")
        return False

    df = pd.read_csv(dataset_path)

    # 1. Basic Structure
    print(f"\n[1] DATASET OVERVIEW:")
    print(f"    - Total Records (Rows)   : {len(df)}")
    print(f"    - Total Features (Cols)  : {len(df.columns)}")
    print(f"    - Column Names           : {list(df.columns)}")

    # 2. Missing Values Check
    print(f"\n[2] MISSING VALUE CHECK:")
    missing = df.isnull().sum()
    has_missing = False
    for col, count in missing.items():
        print(f"    - {col:22} : {count} missing ({count/len(df)*100:.1f}%)")
        if count > 0:
            has_missing = True
    if not has_missing:
        print("    -> Result: No missing values found in any column (100% complete).")

    # 3. Duplicate Values Check
    print(f"\n[3] DUPLICATE RECORDS CHECK:")
    exact_duplicates = df.duplicated().sum()
    desc_duplicates = df.duplicated(subset=['description']).sum()
    print(f"    - Exact row duplicates    : {exact_duplicates}")
    print(f"    - Description duplicates  : {desc_duplicates}")
    if desc_duplicates == 0:
        print("    -> Result: All ticket descriptions are distinct and unique.")

    # 4. Class Distribution Analysis
    print(f"\n[4] CLASS DISTRIBUTIONS:")
    
    print("\n    A. Category Distribution (8 Target Classes):")
    cat_counts = df['category'].value_counts()
    for cat, count in cat_counts.items():
        print(f"       * {cat:15} : {count:3} tickets ({count/len(df)*100:5.1f}%)")

    print("\n    B. Priority Distribution (4 Target Classes):")
    prio_counts = df['priority'].value_counts()
    for prio, count in prio_counts.items():
        print(f"       * {prio:15} : {count:3} tickets ({count/len(df)*100:5.1f}%)")

    print("\n    C. Sentiment Distribution (3 Target Classes):")
    sent_counts = df['sentiment'].value_counts()
    for sent, count in sent_counts.items():
        print(f"       * {sent:15} : {count:3} tickets ({count/len(df)*100:5.1f}%)")

    # 5. Text Statistics & Basic Preprocessing
    print(f"\n[5] TEXT STATISTICS & PREPROCESSING:")
    df['word_count'] = df['description'].apply(lambda x: len(str(x).split()))
    df['char_count'] = df['description'].apply(lambda x: len(str(x)))
    df['cleaned_description'] = df['description'].apply(clean_text_basic)

    print(f"    - Mean Word Count        : {df['word_count'].mean():.2f} words")
    print(f"    - Min / Max Word Count   : {df['word_count'].min()} / {df['word_count'].max()} words")
    print(f"    - Mean Character Length  : {df['char_count'].mean():.2f} chars")

    # Save processed dataset
    df.to_csv(processed_path, index=False)
    print(f"\n[+] Saved processed dataset with 'cleaned_description' to:\n    {processed_path}")

    # 6. Generate Visualization Plots for Academic Report & Viva
    print(f"\n[6] GENERATING VISUALIZATION CHARTS...")
    sns.set_theme(style="whitegrid", palette="muted")

    # Chart 1: Category Distribution
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x=cat_counts.index, y=cat_counts.values, hue=cat_counts.index, legend=False, palette="viridis")
    plt.title("IT Support Tickets - Category Distribution", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Category", fontsize=11)
    plt.ylabel("Number of Tickets", fontsize=11)
    plt.xticks(rotation=30)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 6), textcoords='offset points', fontweight='bold')
    plt.tight_layout()
    cat_plot_path = os.path.join(eda_output_dir, "category_distribution.png")
    plt.savefig(cat_plot_path, dpi=200)
    plt.close()
    print(f"    [+] Saved: {cat_plot_path}")

    # Chart 2: Priority Distribution
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=prio_counts.index, y=prio_counts.values, hue=prio_counts.index, legend=False, palette="magma")
    plt.title("IT Support Tickets - Priority Distribution", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Priority Level", fontsize=11)
    plt.ylabel("Number of Tickets", fontsize=11)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 6), textcoords='offset points', fontweight='bold')
    plt.tight_layout()
    prio_plot_path = os.path.join(eda_output_dir, "priority_distribution.png")
    plt.savefig(prio_plot_path, dpi=200)
    plt.close()
    print(f"    [+] Saved: {prio_plot_path}")

    # Chart 3: Sentiment Distribution
    plt.figure(figsize=(7, 5))
    ax = sns.barplot(x=sent_counts.index, y=sent_counts.values, hue=sent_counts.index, legend=False, palette="Set2")
    plt.title("IT Support Tickets - Sentiment Distribution", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Sentiment", fontsize=11)
    plt.ylabel("Number of Tickets", fontsize=11)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 6), textcoords='offset points', fontweight='bold')
    plt.tight_layout()
    sent_plot_path = os.path.join(eda_output_dir, "sentiment_distribution.png")
    plt.savefig(sent_plot_path, dpi=200)
    plt.close()
    print(f"    [+] Saved: {sent_plot_path}")

    # Chart 4: Word Count Distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(df['word_count'], kde=True, bins=15, color="#2563eb")
    plt.title("Distribution of Ticket Description Word Counts", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Word Count", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.tight_layout()
    wc_plot_path = os.path.join(eda_output_dir, "word_count_distribution.png")
    plt.savefig(wc_plot_path, dpi=200)
    plt.close()
    print(f"    [+] Saved: {wc_plot_path}")

    # Chart 5: Category vs Priority Crosstab Heatmap
    plt.figure(figsize=(10, 6))
    ct = pd.crosstab(df['category'], df['priority'])
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", cbar=True)
    plt.title("Cross-Tabulation: Category vs. Priority", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Priority", fontsize=11)
    plt.ylabel("Category", fontsize=11)
    plt.tight_layout()
    ct_plot_path = os.path.join(eda_output_dir, "category_vs_priority.png")
    plt.savefig(ct_plot_path, dpi=200)
    plt.close()
    print(f"    [+] Saved: {ct_plot_path}")

    print("\n" + "=" * 65)
    print(">> EXPLORATORY DATA ANALYSIS (EDA) COMPLETED SUCCESSFULLY!")
    print(">> All plots generated in: dataset/eda_report/")
    print("=" * 65)
    return True

if __name__ == "__main__":
    run_eda()
