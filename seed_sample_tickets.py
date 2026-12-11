"""
Database Seed Script for Sample Operational Tickets
AI-Based Intelligent IT Support Ticket Management System

Populates SQLite app.db with 24 initial operational tickets spanning
various categories, statuses (Open, In Progress, Resolved, Closed),
and ML predictions to demonstrate the Admin and Employee dashboards.
"""

import os
import sys
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

try:
    from database.database import (
        init_db, seed_default_users, authenticate_user,
        create_ticket, update_ticket_status, get_db_connection
    )
except ImportError:
    from database import (
        init_db, seed_default_users, authenticate_user,
        create_ticket, update_ticket_status, get_db_connection
    )
from ml.similarity import SimilarTicketEngine

def seed_sample_tickets():
    init_db()
    seed_default_users()
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM tickets")
    count = cursor.fetchone()[0]
    conn.close()

    if count >= 10:
        print(f"[+] Database already contains {count} tickets. Seeding skipped.")
        return

    print("[+] Seeding realistic initial tickets for Employee and Admin dashboards...")
    
    # Get user accounts
    shreya = authenticate_user("shreya@company.com", "Shreya@123") or authenticate_user("employee@company.com", "Employee@123")
    riya = authenticate_user("riya@company.com", "Riya@123") or authenticate_user("alice@company.com", "Alice@123")
    users = [shreya["id"], riya["id"]]

    dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "tickets.csv")
    df = pd.read_csv(dataset_path)
    engine = SimilarTicketEngine()

    # Pick 24 diverse tickets (3 per category)
    categories = df['category'].unique()
    sample_rows = []
    for cat in categories:
        cat_df = df[df['category'] == cat].head(3)
        sample_rows.extend(cat_df.to_dict(orient="records"))

    statuses = ["Open", "In Progress", "Resolved", "Closed"]

    for idx, row in enumerate(sample_rows):
        user_id = users[idx % len(users)]
        sim_res = engine.find_similar_tickets(row["description"], top_k=3)
        
        ticket_id, ticket_num = create_ticket(
            user_id=user_id,
            title=row["description"][:50] + "...",
            description=row["description"],
            category=row["category"],
            priority=row["priority"],
            sentiment=row["sentiment"],
            recommended_solution=sim_res["recommended_solution"],
            similar_tickets=sim_res["similar_tickets"],
            similarity_score=sim_res["similar_tickets"][0]["similarity_score"] if sim_res["similar_tickets"] else 0.0
        )

        # Distribute realistic statuses
        status = statuses[idx % len(statuses)]
        admin_notes = f"Investigated by Level-2 IT team. Action status updated to {status}." if status != "Open" else None
        update_ticket_status(ticket_id, status, admin_notes)

    print(f"[+] Successfully seeded {len(sample_rows)} operational tickets with ML predictions into app.db!")

if __name__ == "__main__":
    seed_sample_tickets()
