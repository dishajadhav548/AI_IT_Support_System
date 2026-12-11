"""
SQLite Database Layer
AI-Based Intelligent IT Support Ticket Management System

Handles schema creation, connections, secure Werkzeug password hashing,
CRUD operations, and live database analytics aggregation for the Admin Dashboard.
"""

import os
import sqlite3
import json
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.db")

def get_db_connection():
    """Returns a SQLite connection with Row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    """Initializes tables in app.db if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Users Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'employee',
        department TEXT DEFAULT 'IT Operations',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 2. Tickets Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_number TEXT UNIQUE NOT NULL,
        user_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        category TEXT NOT NULL,
        priority TEXT NOT NULL,
        sentiment TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Open',
        recommended_solution TEXT,
        admin_notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    # 3. Predictions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticket_id INTEGER NOT NULL,
        predicted_category TEXT NOT NULL,
        predicted_priority TEXT NOT NULL,
        predicted_sentiment TEXT NOT NULL,
        recommended_solution TEXT,
        similarity_score REAL,
        top_similar_tickets_json TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (ticket_id) REFERENCES tickets (id) ON DELETE CASCADE
    )
    """)

    conn.commit()
    conn.close()
    print(f"[+] Initialized SQLite database at: {DB_PATH}")

def seed_default_users():
    """Seeds default admin and employee accounts with realistic Indian names."""
    conn = get_db_connection()
    cursor = conn.cursor()

    default_users = [
        ("Rahul Sharma (IT Admin)", "admin@company.com", "Admin@123", "admin", "IT Administration"),
        ("Rahul Sharma (IT Admin)", "rahul@company.com", "Rahul@123", "admin", "IT Administration"),
        ("Shreya Patel", "employee@company.com", "Employee@123", "employee", "Software Engineering"),
        ("Shreya Patel", "shreya@company.com", "Shreya@123", "employee", "Software Engineering"),
        ("Riya Sen", "alice@company.com", "Alice@123", "employee", "Marketing Operations"),
        ("Riya Sen", "riya@company.com", "Riya@123", "employee", "Marketing Operations")
    ]

    for name, email, password, role, dept in default_users:
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        hashed_pw = generate_password_hash(password)
        if not row:
            cursor.execute("""
            INSERT INTO users (name, email, password_hash, role, department)
            VALUES (?, ?, ?, ?, ?)
            """, (name, email, hashed_pw, role, dept))
            print(f"[+] Seeded user: {name} <{email}> (Role: {role})")
        else:
            # Update user display name to ensure real names are always reflected
            cursor.execute("""
            UPDATE users SET name = ?, department = ? WHERE email = ?
            """, (name, dept, email))

    conn.commit()
    conn.close()

def register_user(name: str, email: str, password: str, department: str = "General", role: str = "employee"):
    """Registers a new user with hashed password."""
    if not name or not email or not password:
        return False, "All fields (name, email, password) are required."
    
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
        
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        pw_hash = generate_password_hash(password)
        cursor.execute("""
        INSERT INTO users (name, email, password_hash, role, department)
        VALUES (?, ?, ?, ?, ?)
        """, (name.strip(), email.strip().lower(), pw_hash, role, department.strip()))
        conn.commit()
        user_id = cursor.lastrowid
        return True, user_id
    except sqlite3.IntegrityError:
        return False, "An account with this email address already exists."
    finally:
        conn.close()

def authenticate_user(email: str, password: str):
    """Authenticates a user against stored password hash."""
    if not email or not password:
        return None
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))
    user = cursor.fetchone()
    conn.close()

    if user and check_password_hash(user["password_hash"], password):
        return dict(user)
    return None

def get_user_by_id(user_id: int):
    """Fetches user record by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email, role, department, created_at FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    conn.close()
    return dict(user) if user else None

def get_user_by_email(email: str):
    """Fetches user record by email for demo/quick-switch access."""
    if not email:
        return None
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email, role, department, created_at FROM users WHERE email = ?", (email.strip().lower(),))
    user = cursor.fetchone()
    conn.close()
    return dict(user) if user else None

def create_ticket(user_id: int, title: str, description: str, 
                  category: str, priority: str, sentiment: str, 
                  recommended_solution: str, similar_tickets: list, 
                  similarity_score: float):
    """
    Inserts a ticket and its ML prediction metadata atomically.
    Generates a unique ticket number: TCK-YYYYMMDD-XXXX
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        # Generate ticket number
        now = datetime.now()
        date_str = now.strftime("%Y%m%d")
        cursor.execute("SELECT COUNT(*) FROM tickets WHERE ticket_number LIKE ?", (f"TCK-{date_str}-%",))
        today_count = cursor.fetchone()[0] + 1
        ticket_number = f"TCK-{date_str}-{today_count:04d}"

        # Insert Ticket
        cursor.execute("""
        INSERT INTO tickets (ticket_number, user_id, title, description, category, priority, sentiment, recommended_solution, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Open')
        """, (ticket_number, user_id, title.strip(), description.strip(), category, priority, sentiment, recommended_solution))
        
        ticket_id = cursor.lastrowid

        # Insert Prediction Details
        similar_json = json.dumps(similar_tickets)
        cursor.execute("""
        INSERT INTO predictions (ticket_id, predicted_category, predicted_priority, predicted_sentiment, 
                                recommended_solution, similarity_score, top_similar_tickets_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (ticket_id, category, priority, sentiment, recommended_solution, similarity_score, similar_json))

        conn.commit()
        return ticket_id, ticket_number
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()

def get_user_tickets(user_id: int):
    """Fetches all tickets belonging to a specific employee."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT t.*, p.similarity_score, p.top_similar_tickets_json
    FROM tickets t
    LEFT JOIN predictions p ON t.id = p.ticket_id
    WHERE t.user_id = ?
    ORDER BY t.created_at DESC
    """, (user_id,))
    tickets = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return tickets

def get_ticket_details(ticket_id: int):
    """Fetches comprehensive ticket information including predictions and submitter name."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT t.*, u.name as user_name, u.email as user_email, u.department as user_dept,
           p.similarity_score, p.top_similar_tickets_json, p.predicted_category,
           p.predicted_priority, p.predicted_sentiment
    FROM tickets t
    JOIN users u ON t.user_id = u.id
    LEFT JOIN predictions p ON t.id = p.ticket_id
    WHERE t.id = ?
    """, (ticket_id,))
    ticket = cursor.fetchone()
    conn.close()
    if ticket:
        ticket_dict = dict(ticket)
        if ticket_dict.get("top_similar_tickets_json"):
            try:
                ticket_dict["similar_tickets"] = json.loads(ticket_dict["top_similar_tickets_json"])
            except Exception:
                ticket_dict["similar_tickets"] = []
        else:
            ticket_dict["similar_tickets"] = []
        return ticket_dict
    return None

def get_all_tickets(status: str = None, category: str = None, priority: str = None):
    """Fetches all tickets with optional filtering for Admin."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = """
    SELECT t.*, u.name as user_name, u.email as user_email, u.department as user_dept,
           p.similarity_score
    FROM tickets t
    JOIN users u ON t.user_id = u.id
    LEFT JOIN predictions p ON t.id = p.ticket_id
    WHERE 1=1
    """
    params = []
    if status and status != "All":
        query += " AND t.status = ?"
        params.append(status)
    if category and category != "All":
        query += " AND t.category = ?"
        params.append(category)
    if priority and priority != "All":
        query += " AND t.priority = ?"
        params.append(priority)
        
    query += " ORDER BY t.created_at DESC"
    cursor.execute(query, params)
    tickets = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return tickets

def update_ticket_status(ticket_id: int, new_status: str, admin_notes: str = None):
    """Updates ticket status ('Open', 'In Progress', 'Resolved', 'Closed') and admin notes."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE tickets
    SET status = ?, admin_notes = COALESCE(?, admin_notes), updated_at = CURRENT_TIMESTAMP
    WHERE id = ?
    """, (new_status, admin_notes, ticket_id))
    conn.commit()
    conn.close()
    return True

def get_dashboard_analytics():
    """
    Calculates live dashboard statistics and distributions directly from SQLite.
    NO HARDCODED NUMBERS.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Total counts
    cursor.execute("SELECT COUNT(*) FROM tickets")
    total_tickets = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM tickets WHERE status = 'Open'")
    open_tickets = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM tickets WHERE status = 'Resolved'")
    resolved_tickets = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM tickets WHERE status = 'In Progress'")
    in_progress_tickets = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM tickets WHERE priority = 'Critical'")
    critical_tickets = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM tickets WHERE priority = 'High'")
    high_tickets = cursor.fetchone()[0]

    # 2. Category Distribution
    cursor.execute("""
    SELECT category, COUNT(*) as count 
    FROM tickets 
    GROUP BY category 
    ORDER BY count DESC
    """)
    category_distribution = {row["category"]: row["count"] for row in cursor.fetchall()}

    # 3. Priority Distribution
    cursor.execute("""
    SELECT priority, COUNT(*) as count 
    FROM tickets 
    GROUP BY priority 
    ORDER BY count DESC
    """)
    priority_distribution = {row["priority"]: row["count"] for row in cursor.fetchall()}

    # 4. Sentiment Distribution
    cursor.execute("""
    SELECT sentiment, COUNT(*) as count 
    FROM tickets 
    GROUP BY sentiment 
    ORDER BY count DESC
    """)
    sentiment_distribution = {row["sentiment"]: row["count"] for row in cursor.fetchall()}

    # 5. Recent 5 Tickets
    cursor.execute("""
    SELECT t.*, u.name as user_name 
    FROM tickets t 
    JOIN users u ON t.user_id = u.id 
    ORDER BY t.created_at DESC 
    LIMIT 5
    """)
    recent_tickets = [dict(row) for row in cursor.fetchall()]

    conn.close()

    return {
        "total_tickets": total_tickets,
        "open_tickets": open_tickets,
        "in_progress_tickets": in_progress_tickets,
        "resolved_tickets": resolved_tickets,
        "critical_tickets": critical_tickets,
        "high_tickets": high_tickets,
        "category_distribution": category_distribution,
        "priority_distribution": priority_distribution,
        "sentiment_distribution": sentiment_distribution,
        "recent_tickets": recent_tickets
    }


if __name__ == "__main__":
    init_db()
    seed_default_users()
    stats = get_dashboard_analytics()
    print("\n[+] Live SQLite Analytics Check:")
    print(f"    - Total Tickets: {stats['total_tickets']}")
    print(f"    - Open Tickets : {stats['open_tickets']}")
    print(">> Database ready.")
