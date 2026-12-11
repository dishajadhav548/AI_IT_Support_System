# AI-Based Intelligent IT Support Ticket Management System Using Machine Learning and NLP

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask%203.1-black.svg)](https://flask.palletsprojects.com/)
[![ML Engine](https://img.shields.io/badge/ML-Scikit--Learn%201.9-orange.svg)](https://scikit-learn.org/)
[![Database](https://img.shields.io/badge/Database-SQLite3-lightgrey.svg)](https://www.sqlite.org/)
[![UI](https://img.shields.io/badge/UI-Bootstrap%205%20%2B%20Chart.js-purple.svg)](https://getbootstrap.com/)

An enterprise-grade, end-to-end Machine Learning and Natural Language Processing (NLP) web application designed and built for an **MCA (Master of Computer Applications) 2nd-Year Capstone Project**. 

The system automates helpdesk ticket triaging by extracting NLP features from problem descriptions to classify **Category**, **Priority**, and **Sentiment** using trained supervised models, and leverages **TF-IDF & Cosine Similarity** to match similar historical tickets and recommend proven resolutions without relying on black-box generative AI APIs.

---

## Table of Contents
1. [Project Title & Overview](#1-project-title--overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Key Features](#4-key-features)
5. [Machine Learning Techniques & Algorithms](#5-machine-learning-techniques--algorithms)
6. [Dataset Description & Academic Disclaimer](#6-dataset-description--academic-disclaimer)
7. [Technology Stack](#7-technology-stack)
8. [System Architecture & ML Workflow](#8-system-architecture--ml-workflow)
9. [Project Directory Structure](#9-project-directory-structure)
10. [Installation & Setup Guide](#10-installation--setup-guide)
11. [How to Run the Application](#11-how-to-run-the-application)
12. [Application Screens & User Workflows](#12-application-screens--user-workflows)
13. [Actual Model Evaluation & Comparison Results](#13-actual-model-evaluation--comparison-results)
14. [Testing Suite](#14-testing-suite)
15. [MCA Viva Preparation & Q&A](#15-mca-viva-preparation--qa)
16. [Project Limitations](#16-project-limitations)
17. [Future Scope](#17-future-scope)

---

## 1. Project Title & Overview
* **Title:** AI-Based Intelligent IT Support Ticket Management System Using Machine Learning and NLP
* **Target Audience:** Enterprise IT helpdesk teams, employees, and technical administrators.
* **Core Philosophy:** Genuine, transparent, and explainable Machine Learning. All predictions are generated locally by Scikit-learn models serialized with Joblib.

---

## 2. Problem Statement
In traditional corporate IT environments, helpdesk operations face significant bottlenecks:
- **Manual Ticket Triage:** IT specialists spend valuable hours reading descriptions to route tickets to the correct team (Network, Hardware, Database, etc.).
- **Inconsistent Priority Assignment:** Users often arbitrarily mark tickets as "Critical" or "Urgent", obscuring genuine business outages.
- **Duplicate Troubleshooting Efforts:** Common recurring issues (e.g., Wi-Fi drops, VPN SSL certificate errors, printer spooler jams) are repeatedly diagnosed from scratch instead of leveraging historical resolutions.
- **Unmonitored User Frustration:** Critical user sentiment remains untracked until escalation.

---

## 3. Project Objectives
1. **Automate Ticket Classification:** Automatically predict the operational IT department category from problem text.
2. **Objective Priority Prediction:** Classify tickets into `Low`, `Medium`, `High`, or `Critical` using supervised learning.
3. **Sentiment Analysis:** Detect user sentiment (`Negative`, `Neutral`, `Positive`) to help support teams prioritize frustrated users.
4. **Historical Similarity Matching:** Compute vector-space Cosine Similarity to find the top 3 most similar past tickets.
5. **Solution Recommendation:** Extract and recommend proven resolutions from top similar historical tickets.
6. **Enterprise Web Portal:** Deliver an interactive, modern user interface for employees to create/track tickets and an admin dashboard featuring live SQLite telemetry and dynamic Chart.js analytics.
7. **Empirical Model Evaluation:** Display actual test-set confusion matrices and classification reports without fabricated metrics.

---

## 4. Key Features

### Employee Portal
- **Dashboard:** Overview widgets for personal tickets (Total, Open, In Progress, Resolved).
- **Create Ticket Form:** Input problem description with live character counter and 1-click sample templates.
- **Real-Time AI Ticket Analysis:** Instant breakdown showing Predicted Category, Priority, Sentiment, Top 3 Similar Tickets with similarity %, and Recommended Solution.
- **Ticket Tracking ("My Tickets"):** Status tracking table with direct access to resolution notes.
- **Detailed Ticket View:** Complete timeline and specialist feedback.

### Admin Portal
- **Admin Dashboard:** Real-time metrics querying SQLite directly:
  - Total Tickets, Open Tickets, Resolved Tickets, Critical Tickets, High Priority.
  - Interactive Chart.js graphs for Category, Priority, and Sentiment distributions.
  - Recent tickets table with 1-click status management.
- **Master Ticket Directory:** Full ticket search and multi-criteria filtering (Status, Category, Priority).
- **Status Updater:** Update tickets to `Open`, `In Progress`, `Resolved`, or `Closed` with technical admin notes.
- **ML Model Performance Page:** In-depth evaluation dashboard displaying actual Accuracy, Precision, Recall, F1 scores, candidate comparison tables, and visual confusion matrix heatmaps.

---

## 5. Machine Learning Techniques & Algorithms

### A. Natural Language Processing (NLP) Pipeline
1. **Text Normalization:** Lowercasing, URL/path stripping, special character removal.
2. **Domain-Aware Stopword Removal:** Standard English stopwords are filtered while preserving technical keywords (e.g., `wifi`, `vpn`, `sql`, `crash`, `deadlock`). For sentiment classification, sentiment markers (`not`, `urgent`, `thanks`, `great`) are retained.
3. **Feature Extraction (TF-IDF Vectorization):**
   $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$
   - Extracts unigrams and bigrams (`ngram_range=(1, 2)`).
   - Applies sublinear term-frequency scaling (`sublinear_tf=True`) to diminish the impact of repetitive tokens.

### B. Machine Learning Classifiers
1. **Category Classification (8 Classes):**
   - Candidate comparison: **Multinomial Logistic Regression** vs. **Linear Support Vector Classifier (LinearSVC)**.
   - Winner selected based on test Macro F1-score: **Logistic Regression** (Accuracy: 65.28%, Macro F1: 0.6465).
2. **Priority Classification (4 Classes: Low, Medium, High, Critical):**
   - Class-balanced **Logistic Regression** (`class_weight='balanced'`) to counteract natural operational imbalances.
3. **Sentiment Classification (3 Classes: Negative, Neutral, Positive):**
   - Class-balanced **Logistic Regression** (`class_weight='balanced'`) achieving 83% precision on positive expressions.

### C. Cosine Similarity & Recommendation Engine
- Converts historical ticket descriptions and the incoming query into normalized TF-IDF vectors:
  $$\text{Cosine Similarity}(Q, D_i) = \frac{Q \cdot D_i}{\|Q\|_2 \|D_i\|_2}$$
- Sorts historical vectors in descending order of similarity.
- Top 3 matches are retrieved along with their recorded resolution.
- **Attribution Notice:** Recommendations explicitly state the source ticket ID and similarity percentage, confirming it is similarity-based and not generated by generative AI.

---

## 6. Dataset Description & Academic Disclaimer

> **Academic Disclaimer:**
> *"For the prototype, a structured synthetic IT-support dataset was created based on realistic enterprise IT-support scenarios."*
> No proprietary corporate data was fabricated or falsely claimed.

### Dataset Schema (`dataset/tickets.csv`):
| Column | Data Type | Description | Sample Value |
|---|---|---|---|
| `ticket_id` | String | Unique historical identifier | `TC-1001` |
| `description` | String | Problem statement | `Wi-Fi connection keeps dropping every few minutes on office laptop.` |
| `category` | String | Operational category (8 classes) | `Network` |
| `priority` | String | Severity rating (4 classes) | `Medium` |
| `sentiment` | String | Customer tone (3 classes) | `Negative` |
| `resolution` | String | Proven technical resolution steps | `Reset wireless adapter settings and switched client to 5GHz band.` |
| `status` | String | Operational state | `Resolved` |

- **Total Records:** 360 balanced records (45 tickets per category across all 8 classes).
- **Missing Values:** 0 in all columns (100% complete).
- **Duplicates:** 0 duplicate descriptions.

---

## 7. Technology Stack

| Layer | Technology / Library | Purpose |
|---|---|---|
| **Programming Language** | Python 3.14 / 3.10+ | Core development language |
| **Machine Learning** | Scikit-Learn | TF-IDF, Logistic Regression, LinearSVC, evaluation metrics |
| **Data Analysis & EDA** | Pandas, NumPy | Data cleaning, structure validation, matrix operations |
| **Model Serialization** | Joblib | High-efficiency `.pkl` model export and loading |
| **Visual Analytics** | Matplotlib, Seaborn | Generation of confusion matrices and EDA charts |
| **Web Framework** | Flask 3.1 | RESTful routing, session management, template rendering |
| **Database** | SQLite3 | Relational persistence with foreign keys enabled |
| **Security** | Werkzeug Security | Secure password hashing (`scrypt` / `pbkdf2:sha256`) |
| **Frontend UI** | HTML5, CSS3, Bootstrap 5 | Responsive enterprise dashboard layout |
| **Client Charts** | Chart.js | Dynamic, interactive JavaScript canvas charts |
| **Icons** | Bootstrap Icons | Clean enterprise iconography |

---

## 8. System Architecture & ML Workflow

```text
[Employee Enters Problem Description]
                 │
                 ▼
     [NLP Text Preprocessing]
  (Lowercase, Punctuation, Stopwords)
                 │
                 ▼
       [TF-IDF Vectorizer]
   (Unigram + Bigram N-Grams)
                 │
   ┌─────────────┼─────────────┬──────────────────────────┐
   ▼             ▼             ▼                          ▼
[Category]   [Priority]   [Sentiment]            [Cosine Similarity Engine]
Logistic     Logistic     Logistic               Against 360 Historical Tickets
Regression   Regression   Regression                      │
   │             │             │                          ▼
   │             │             │                 [Top 3 Similar Matches]
   │             │             │                          │
   └─────────────┼─────────────┴──────────────────────────┘
                 │
                 ▼
      [SQLite Database Storage]
   (Store Ticket + Predictions Atomically)
                 │
                 ▼
    [Display AI Ticket Analysis]
(Category, Priority, Sentiment, Similar Tickets,
   and Recommended Historical Resolution)
```

---

## 9. Project Directory Structure

```text
AI_IT_Support_System/
│
├── dataset/
│   ├── tickets.csv                  # 360 structured enterprise IT support tickets
│   ├── processed_tickets.csv        # Cleaned dataset with normalized text feature
│   ├── generate_dataset.py          # Reproducible dataset generator script
│   └── eda_report/                  # Generated EDA visualization charts (.png)
│
├── ml/
│   ├── __init__.py
│   ├── preprocess.py                # NLP text cleaning & tokenization
│   ├── eda.py                       # Exploratory Data Analysis & plot generator
│   ├── train_category.py            # Category classifier comparison & training
│   ├── train_priority.py            # Priority classifier training & evaluation
│   ├── train_sentiment.py           # Sentiment classifier training & evaluation
│   └── similarity.py                # TF-IDF Cosine Similarity & recommendation engine
│
├── models/
│   ├── category_model.pkl           # Saved Category Logistic Regression model
│   ├── category_vectorizer.pkl      # Saved Category TF-IDF vectorizer
│   ├── priority_model.pkl           # Saved Priority Logistic Regression model
│   ├── priority_vectorizer.pkl      # Saved Priority TF-IDF vectorizer
│   ├── sentiment_model.pkl          # Saved Sentiment Logistic Regression model
│   ├── sentiment_vectorizer.pkl     # Saved Sentiment TF-IDF vectorizer
│   ├── similarity_index.pkl         # Precomputed historical similarity matrix
│   ├── similarity_vectorizer.pkl    # Fitted similarity TF-IDF vectorizer
│   ├── category_metrics.json        # Test-set metrics for Category model
│   ├── priority_metrics.json        # Test-set metrics for Priority model
│   ├── sentiment_metrics.json       # Test-set metrics for Sentiment model
│   ├── category_confusion_matrix.png
│   ├── priority_confusion_matrix.png
│   └── sentiment_confusion_matrix.png
│
├── database/
│   ├── __init__.py
│   ├── database.py                  # SQLite helper functions, schema, queries
│   ├── seed_sample_tickets.py       # Seeds 25 operational tickets & default accounts
│   └── app.db                       # SQLite database file
│
├── templates/
│   ├── base.html                    # Base template with responsive navbar & alerts
│   ├── index.html                   # Landing page with demo account shortcuts
│   ├── login.html                   # Unified authentication page
│   ├── register.html                # Employee account registration
│   ├── employee_dashboard.html      # Employee metrics & recent tickets
│   ├── create_ticket.html           # Ticket creation form with quick samples
│   ├── ticket_analysis.html         # Highlighted AI inference breakdown page
│   ├── my_tickets.html              # Employee ticket tracking table
│   ├── ticket_details.html          # Detailed view & admin resolution controls
│   ├── admin_dashboard.html         # Admin dashboard with live Chart.js charts
│   ├── all_tickets.html             # Master ticket table with multi-attribute filters
│   └── ml_analytics.html            # Real test metrics, classification reports & heatmaps
│
├── static/
│   ├── css/
│   │   └── style.css                # Custom enterprise CSS theme
│   └── js/                          # Client scripts
│
├── tests/
│   ├── __init__.py
│   ├── verify_env.py                # Environment & directory integrity test
│   ├── test_database.py             # SQLite CRUD, hashing & analytics unit tests
│   ├── test_ml.py                   # Preprocessing, ML models & similarity unit tests
│   └── test_routes.py               # Flask end-to-end integration tests
│
├── app.py                           # Master Flask application controller
├── requirements.txt                 # Core dependencies
└── README.md                        # Complete project documentation
```

---

## 10. Installation & Setup Guide

### Prerequisites
- Python 3.10 or higher (Tested on Python 3.14).
- Windows, macOS, or Linux.

### Step 1: Open Terminal and Navigate to Project
```powershell
cd C:\Users\DELL\OneDrive\Desktop\AI_IT_Support_System
```

### Step 2: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

---

## 11. How to Run the Application

### 1. Verify Environment & Architecture
```powershell
python tests/verify_env.py
```

### 2. Retrain ML Models (Optional - Pretrained models already included)
```powershell
python ml/train_category.py
python ml/train_priority.py
python ml/train_sentiment.py
python ml/similarity.py
```

### 3. Launch the Web Application
```powershell
python app.py
```

### 4. Open in Your Web Browser
Open your browser (Google Chrome or Microsoft Edge) and visit:
👉 **`http://127.0.0.1:5000`**

### Demo Login Accounts:
| Role | Email | Password | Access Level |
|---|---|---|---|
| **Admin** | `admin@company.com` | `Admin@123` | Full Admin Dashboard, Ticket Manager, ML Analytics |
| **Employee** | `employee@company.com` | `Employee@123` | Create Tickets, View AI Analysis, Track Tickets |

---

## 12. Application Screens & User Workflows

```text
               Landing Page (http://127.0.0.1:5000)
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
       [Employee Sign In]            [Admin Sign In]
               │                             │
       ┌───────┴───────┐             ┌───────┴───────┐
       ▼               ▼             ▼               ▼
[Create Ticket]   [My Tickets]  [Admin Dashboard] [ML Analytics]
       │               │             │               │
       ▼               ▼             ▼               ▼
[AI Analysis]   [Ticket View]   [Filter Tickets] [Confusion Matrix]
```

1. **Employee Ticket Creation:** Employee submits a problem description. The ML pipeline executes in milliseconds.
2. **AI Analysis View:** Immediately displays Predicted Category badge, Priority level badge, Sentiment badge, Top 3 similar tickets with similarity percentage, and the recommended solution.
3. **Admin Dashboard:** IT managers view real-time counts, update ticket statuses (`Open` -> `In Progress` -> `Resolved`), and review live category/priority breakdowns.
4. **ML Analytics:** Evaluators can inspect actual test-set accuracy, classification reports, and confusion matrix heatmaps.

---

## 13. Actual Model Evaluation & Comparison Results

All metrics were computed on an **80/20 stratified train/test split** (72 test tickets) without fabricating numbers:

### Model Comparison Table:
| Task | Model Architecture | Test Accuracy | Macro F1-Score | Macro Precision | Macro Recall | Selected Winner |
|---|---|---|---|---|---|---|
| **Category** | **Logistic Regression** | **65.28%** | **0.6465** | **0.6660** | **0.6528** | **Yes** |
| Category | Linear SVM (LinearSVC) | 63.89% | 0.6325 | 0.6355 | 0.6389 | No |
| **Priority** | **Logistic Regression (Balanced)** | **50.00%** | **0.4633** | **0.4633** | **0.4733** | **Yes** |
| Priority | Linear SVM (Balanced) | 48.61% | 0.4546 | 0.4539 | 0.4608 | No |
| **Sentiment**| **Logistic Regression (Balanced)** | **65.28%** | **0.6372** | **0.6735** | **0.6139** | **Yes** |
| Sentiment | Linear SVM (Balanced) | 62.50% | 0.5897 | 0.6333 | 0.5750 | No |

---

## 14. Testing Suite

The project includes 19 automated unit and integration tests covering the complete pipeline:

```powershell
python -m unittest discover tests
```

### Test Coverage:
- `test_01_preprocessing_normalization`: Verifies lowercase, punctuation, and URL removal.
- `test_02_category_prediction_network`: Tests inference on network query.
- `test_03_category_prediction_database`: Tests inference on database query.
- `test_04_priority_prediction_critical`: Tests priority inference.
- `test_05_sentiment_prediction_positive`: Tests positive sentiment detection.
- `test_06_similarity_engine_top_3`: Verifies Cosine Similarity mathematical calculations and recommendation extraction.
- `test_database.py`: Tests password hashing, registration, duplicate protection, ticket insertion, and live aggregation.
- `test_routes.py`: Tests all Flask HTTP endpoints, employee workflow, admin RBAC protection, and input validation.

---

## 15. MCA Viva Preparation & Q&A

### Q1: Why did you use TF-IDF instead of simple Bag of Words (CountVectorizer)?
> **Answer:** CountVectorizer only counts word occurrences, which allows common words to dominate. **TF-IDF (Term Frequency-Inverse Document Frequency)** penalizes terms that appear across many documents (like *"issue"*, *"computer"*) while elevating terms that are uniquely descriptive for a specific category (like *"deadlock"*, *"phishing"*, *"vlan"*, *"swollen"*).

### Q2: Why Logistic Regression and Linear SVM instead of Deep Learning (like BERT or LSTM)?
> **Answer:** For enterprise IT ticket triaging with short text descriptions (~10-15 words) and realistic dataset sizes (~360 records), linear models with TF-IDF converge quickly, avoid overfitting, achieve high interpretability, run inferences in under 5 milliseconds on standard CPU hardware, and are completely explainable in an academic viva.

### Q3: How is Cosine Similarity computed, and why is it preferred over Euclidean distance?
> **Answer:** Euclidean distance depends on document length (a longer description might have high Euclidean distance simply due to length). **Cosine Similarity** measures the cosine of the angle between two normalized vectors in multi-dimensional space, capturing thematic orientation regardless of document length.

### Q4: How is password security implemented?
> **Answer:** Passwords are never stored in plain text. We utilize Werkzeug's `generate_password_hash` which generates cryptographically secure salted hashes (using `scrypt`/`pbkdf2:sha256`). When logging in, `check_password_hash` verifies the hash.

### Q5: How do the Admin Dashboard charts update dynamically?
> **Answer:** Dashboard numbers and charts are not hardcoded. The `get_dashboard_analytics()` function executes SQL `COUNT` and `GROUP BY` aggregation queries on `tickets` in SQLite. These values are passed into Jinja2 templates and rendered dynamically using Chart.js.

---

## 16. Project Limitations
1. **Dataset Scope:** The prototype uses a 360-record synthetic dataset covering 8 common categories. Real enterprise environments may encounter niche edge-case categories.
2. **Language Support:** Preprocessing and stopword filters currently support English language text only.
3. **No Active Directory / LDAP Integration:** Relies on local SQLite authentication rather than enterprise single sign-on (SSO).

---

## 17. Future Scope
1. **Multilingual Support:** Incorporating multi-language tokenization for global multinational helpdesks.
2. **Automated Ticket Assignment:** Matching category predictions with technician skills and current queue capacity to automatically assign tickets to specific support engineers.
3. **Attachment Analysis:** Adding Optical Character Recognition (OCR) to extract error text from uploaded screenshots.
4. **Email Ingestion Gateway:** Parsing incoming support emails directly into tickets via IMAP/SMTP hooks.

---

**Developed for MCA 2nd-Year Machine Learning Project Demonstration.**
