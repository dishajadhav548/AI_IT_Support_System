"""
AI-Based Intelligent IT Support Ticket Management System
Flask Web Application & Machine Learning Inference Controller
"""

import os
import sys
import json
import joblib
from functools import wraps
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session, jsonify, send_from_directory
)

# Add project root and ml directory to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
ML_DIR = os.path.join(BASE_DIR, "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from database.database import (
    init_db, seed_default_users, register_user, authenticate_user,
    get_user_by_id, get_user_by_email, create_ticket as db_create_ticket, get_user_tickets, get_ticket_details,
    get_all_tickets, update_ticket_status, get_dashboard_analytics
)
from database.seed_sample_tickets import seed_sample_tickets
from ml.preprocess import clean_text
from ml.similarity import SimilarTicketEngine

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "mca-ai-it-support-secret-key-2026")

# Global ML Artifacts Container
MODELS = {
    "category_model": None,
    "category_vectorizer": None,
    "priority_model": None,
    "priority_vectorizer": None,
    "sentiment_model": None,
    "sentiment_vectorizer": None,
    "similarity_engine": None,
    "category_metrics": {},
    "priority_metrics": {},
    "sentiment_metrics": {}
}

def load_ml_pipeline():
    """Loads trained ML models, TF-IDF vectorizers, and metrics on app startup."""
    models_dir = os.path.join(BASE_DIR, "models")
    print("[*] Initializing Machine Learning inference pipeline...")

    try:
        MODELS["category_model"] = joblib.load(os.path.join(models_dir, "category_model.pkl"))
        MODELS["category_vectorizer"] = joblib.load(os.path.join(models_dir, "category_vectorizer.pkl"))
        print("[+] Loaded Category Classification Model & Vectorizer")
    except Exception as e:
        print(f"[!] Warning: Could not load Category model ({e})")

    try:
        MODELS["priority_model"] = joblib.load(os.path.join(models_dir, "priority_model.pkl"))
        MODELS["priority_vectorizer"] = joblib.load(os.path.join(models_dir, "priority_vectorizer.pkl"))
        print("[+] Loaded Priority Classification Model & Vectorizer")
    except Exception as e:
        print(f"[!] Warning: Could not load Priority model ({e})")

    try:
        MODELS["sentiment_model"] = joblib.load(os.path.join(models_dir, "sentiment_model.pkl"))
        MODELS["sentiment_vectorizer"] = joblib.load(os.path.join(models_dir, "sentiment_vectorizer.pkl"))
        print("[+] Loaded Sentiment Classification Model & Vectorizer")
    except Exception as e:
        print(f"[!] Warning: Could not load Sentiment model ({e})")

    # Load Similarity Engine
    try:
        MODELS["similarity_engine"] = SimilarTicketEngine()
        print("[+] Initialized TF-IDF Cosine Similarity Engine")
    except Exception as e:
        print(f"[!] Warning: Could not initialize Similarity engine ({e})")

    # Load Evaluated Metrics JSON files
    for key, filename in [("category_metrics", "category_metrics.json"),
                          ("priority_metrics", "priority_metrics.json"),
                          ("sentiment_metrics", "sentiment_metrics.json")]:
        path = os.path.join(models_dir, filename)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                MODELS[key] = json.load(f)

# Authentication Decorators
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please sign in to access this page.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please sign in as Administrator.", "warning")
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("Access denied. Administrator privileges required.", "danger")
            return redirect(url_for("employee_dashboard"))
        return f(*args, **kwargs)
    return decorated_function

# ==================== PUBLIC & AUTH ROUTES ====================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        
        user = authenticate_user(email, password)
        if user:
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["email"] = user["email"]
            session["role"] = user["role"]
            session["department"] = user["department"]
            
            flash(f"Welcome back, {user['name']}!", "success")
            if user["role"] == "admin":
                return redirect(url_for("admin_dashboard"))
            else:
                return redirect(url_for("employee_dashboard"))
        else:
            flash("Invalid email or password. Please try again.", "danger")

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        department = request.form.get("department", "General").strip()

        success, result = register_user(name, email, password, department, role="employee")
        if success:
            flash("Registration successful! You may now sign in.", "success")
            return redirect(url_for("login"))
        else:
            flash(f"Registration failed: {result}", "danger")

    return render_template("register.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been signed out successfully.", "info")
    return redirect(url_for("login"))

@app.route("/demo-switch/<role>")
def demo_switch(role):
    """Instant 1-click role switcher designed for Viva/Presentation demonstration."""
    email_map = {
        "admin": "admin@company.com",
        "employee": "employee@company.com"
    }
    target_email = email_map.get(role.lower(), "employee@company.com")
    user = get_user_by_email(target_email)
    if user:
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["email"] = user["email"]
        session["role"] = user["role"]
        session["department"] = user["department"]
        flash(f"Switched to {user['name']} ({user['role'].capitalize()}).", "success")
        if user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("employee_dashboard"))
    flash("Demo user account not found.", "warning")
    return redirect(url_for("index"))

# ==================== EMPLOYEE ROUTES ====================

@app.route("/employee/dashboard")
@login_required
def employee_dashboard():
    user_id = session.get("user_id")
    my_tickets = get_user_tickets(user_id)
    return render_template("employee_dashboard.html", my_tickets=my_tickets, active_page="employee_dashboard")

@app.route("/ticket/create", methods=["GET", "POST"])
@login_required
def create_ticket():
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        description = request.form.get("description", "").strip()

        if not title or not description:
            flash("Please enter both ticket subject and problem description.", "warning")
            return redirect(url_for("create_ticket"))

        if len(description) < 10:
            flash("Please enter a more detailed description (at least 10 characters).", "warning")
            return redirect(url_for("create_ticket"))

        # --- REAL MACHINE LEARNING INFERENCE PIPELINE ---
        cleaned_query = clean_text(description)
        cleaned_sentiment_query = clean_text(description, remove_stopwords=False)

        # 1. Predict Category
        if MODELS["category_model"] and MODELS["category_vectorizer"]:
            cat_vec = MODELS["category_vectorizer"].transform([cleaned_query])
            pred_category = MODELS["category_model"].predict(cat_vec)[0]
        else:
            pred_category = "General"

        # 2. Predict Priority
        if MODELS["priority_model"] and MODELS["priority_vectorizer"]:
            prio_vec = MODELS["priority_vectorizer"].transform([cleaned_query])
            pred_priority = MODELS["priority_model"].predict(prio_vec)[0]
        else:
            pred_priority = "Medium"

        # 3. Predict Sentiment
        if MODELS["sentiment_model"] and MODELS["sentiment_vectorizer"]:
            sent_vec = MODELS["sentiment_vectorizer"].transform([cleaned_sentiment_query])
            pred_sentiment = MODELS["sentiment_model"].predict(sent_vec)[0]
        else:
            pred_sentiment = "Neutral"

        # 4. Similar Tickets & Solution Recommendation
        if MODELS["similarity_engine"]:
            sim_result = MODELS["similarity_engine"].find_similar_tickets(description, top_k=3)
            recommended_solution = sim_result["recommended_solution"]
            similar_tickets = sim_result["similar_tickets"]
            similarity_score = similar_tickets[0]["similarity_score"] if similar_tickets else 0.0
        else:
            recommended_solution = "Routing ticket to IT Specialist."
            similar_tickets = []
            similarity_score = 0.0

        # 5. Store in SQLite Database
        ticket_id, ticket_number = db_create_ticket(
            user_id=session.get("user_id"),
            title=title,
            description=description,
            category=pred_category,
            priority=pred_priority,
            sentiment=pred_sentiment,
            recommended_solution=recommended_solution,
            similar_tickets=similar_tickets,
            similarity_score=similarity_score
        )

        flash(f"Ticket {ticket_number} created and analyzed by AI!", "success")
        return redirect(url_for("ticket_analysis", ticket_id=ticket_id))

    return render_template("create_ticket.html", active_page="create_ticket")

@app.route("/ticket/analysis/<int:ticket_id>")
@login_required
def ticket_analysis(ticket_id):
    ticket = get_ticket_details(ticket_id)
    if not ticket:
        flash("Ticket not found.", "danger")
        return redirect(url_for("employee_dashboard"))

    # Security check: ensure user owns ticket or is admin
    if session.get("role") != "admin" and ticket["user_id"] != session.get("user_id"):
        flash("Unauthorized to view this ticket.", "danger")
        return redirect(url_for("employee_dashboard"))

    return render_template("ticket_analysis.html", ticket=ticket)

@app.route("/ticket/<int:ticket_id>/resolve", methods=["POST"])
@login_required
def resolve_ticket_route(ticket_id):
    ticket = get_ticket_details(ticket_id)
    if not ticket:
        flash("Ticket not found.", "danger")
        return redirect(url_for("employee_dashboard"))

    if session.get("role") != "admin" and ticket["user_id"] != session.get("user_id"):
        flash("Unauthorized to update this ticket.", "danger")
        return redirect(url_for("employee_dashboard"))

    update_ticket_status(ticket_id, "Resolved", "Confirmed resolved by employee via recommended AI solution.")
    flash(f"Ticket #{ticket['ticket_number']} marked as Resolved successfully!", "success")
    return redirect(url_for("ticket_analysis", ticket_id=ticket_id))

@app.route("/my_tickets")
@login_required
def my_tickets():
    user_id = session.get("user_id")
    tickets = get_user_tickets(user_id)
    return render_template("my_tickets.html", tickets=tickets, active_page="my_tickets")

@app.route("/ticket/<int:ticket_id>")
@login_required
def ticket_details(ticket_id):
    ticket = get_ticket_details(ticket_id)
    if not ticket:
        flash("Ticket not found.", "danger")
        return redirect(url_for("employee_dashboard"))

    if session.get("role") != "admin" and ticket["user_id"] != session.get("user_id"):
        flash("Unauthorized to view this ticket.", "danger")
        return redirect(url_for("employee_dashboard"))

    return render_template("ticket_details.html", ticket=ticket)

# ==================== ADMIN ROUTES ====================

@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    stats = get_dashboard_analytics()
    return render_template("admin_dashboard.html", stats=stats, active_page="admin_dashboard")

@app.route("/admin/tickets")
@admin_required
def all_tickets():
    status_filter = request.args.get("status", "All")
    category_filter = request.args.get("category", "All")
    priority_filter = request.args.get("priority", "All")

    tickets = get_all_tickets(status=status_filter, category=category_filter, priority=priority_filter)
    return render_template(
        "all_tickets.html",
        tickets=tickets,
        selected_status=status_filter,
        selected_category=category_filter,
        selected_priority=priority_filter,
        active_page="all_tickets"
    )

@app.route("/admin/ticket/<int:ticket_id>/update_status", methods=["POST"])
@admin_required
def update_ticket_status_route(ticket_id):
    new_status = request.form.get("status", "Open")
    admin_notes = request.form.get("admin_notes", "").strip()

    update_ticket_status(ticket_id, new_status, admin_notes)
    flash(f"Ticket #{ticket_id} status updated to '{new_status}' successfully.", "success")
    return redirect(url_for("ticket_details", ticket_id=ticket_id))

@app.route("/admin/ml_analytics")
@admin_required
def ml_analytics():
    return render_template(
        "ml_analytics.html",
        category_metrics=MODELS["category_metrics"],
        priority_metrics=MODELS["priority_metrics"],
        sentiment_metrics=MODELS["sentiment_metrics"],
        active_page="ml_analytics"
    )

@app.route("/models/<path:filename>")
def static_model_file(filename):
    """Serves generated confusion matrix images from models directory."""
    models_dir = os.path.join(BASE_DIR, "models")
    return send_from_directory(models_dir, filename)

@app.route("/api/analytics")
@admin_required
def api_analytics():
    """Returns JSON payload of SQLite analytics for asynchronous dashboard polling."""
    return jsonify(get_dashboard_analytics())

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Public endpoint for quick live sandbox demonstration on landing page."""
    data = request.get_json(silent=True) or {}
    text = data.get("description", "").strip()
    if not text:
        return jsonify({"error": "Please enter a problem description."}), 400

    c_text = clean_text(text)
    c_sent = clean_text(text, remove_stopwords=False)

    cat = MODELS["category_model"].predict(MODELS["category_vectorizer"].transform([c_text]))[0] if MODELS["category_model"] else "General"
    prio = MODELS["priority_model"].predict(MODELS["priority_vectorizer"].transform([c_text]))[0] if MODELS["priority_model"] else "Medium"
    sent = MODELS["sentiment_model"].predict(MODELS["sentiment_vectorizer"].transform([c_sent]))[0] if MODELS["sentiment_model"] else "Neutral"
    
    sim_res = MODELS["similarity_engine"].find_similar_tickets(text, top_k=3) if MODELS["similarity_engine"] else {}

    return jsonify({
        "category": cat,
        "priority": prio,
        "sentiment": sent,
        "recommended_solution": sim_res.get("recommended_solution", "Routing to IT team."),
        "similar_tickets": sim_res.get("similar_tickets", [])
    })

# Initialize DB and models on start
init_db()
seed_default_users()
seed_sample_tickets()
load_ml_pipeline()

if __name__ == "__main__":
    print("\n========================================================")
    print("   AI IT SUPPORT TICKET MANAGEMENT SYSTEM STARTED")
    print("   Open your browser at: http://127.0.0.1:5000")
    print("========================================================\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
