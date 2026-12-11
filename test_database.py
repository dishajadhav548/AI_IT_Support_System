"""
Database Test Suite
AI-Based Intelligent IT Support Ticket Management System
"""

import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from database.database import (
    init_db, seed_default_users, register_user, authenticate_user,
    create_ticket, get_user_tickets, get_ticket_details,
    update_ticket_status, get_dashboard_analytics
)

class TestDatabase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        seed_default_users()

    def test_01_authentication_seeded_admin(self):
        admin = authenticate_user("admin@company.com", "Admin@123")
        self.assertIsNotNone(admin)
        self.assertEqual(admin["role"], "admin")

    def test_02_authentication_invalid_password(self):
        bad_auth = authenticate_user("admin@company.com", "WrongPassword")
        self.assertIsNone(bad_auth)

    def test_03_register_new_employee(self):
        import time
        test_email = f"test_dev_{int(time.time() * 1000)}@company.com"
        success, res = register_user("Test Developer", test_email, "DevPass123", "Engineering", "employee")
        self.assertTrue(success)
        self.assertIsInstance(res, int)

        # Authenticate newly created user
        user = authenticate_user(test_email, "DevPass123")
        self.assertIsNotNone(user)
        self.assertEqual(user["name"], "Test Developer")

    def test_04_prevent_duplicate_email(self):
        import time
        test_email = f"duplicate_{int(time.time() * 1000)}@company.com"
        success1, _ = register_user("User 1", test_email, "Pass1234")
        self.assertTrue(success1)
        success2, msg = register_user("User 2", test_email, "Pass1234")
        self.assertFalse(success2)
        self.assertIn("already exists", msg)

    def test_05_create_and_fetch_ticket(self):
        user = authenticate_user("employee@company.com", "Employee@123")
        self.assertIsNotNone(user)

        similar_sample = [
            {"ticket_id": "TC-1001", "similarity_percentage": 78.5, "resolution": "Reboot router"}
        ]
        ticket_id, ticket_num = create_ticket(
            user_id=user["id"],
            title="Wi-Fi connection issue",
            description="Wi-Fi keeps dropping on laptop.",
            category="Network",
            priority="Medium",
            sentiment="Negative",
            recommended_solution="Reboot router and reset network adapter.",
            similar_tickets=similar_sample,
            similarity_score=0.785
        )
        self.assertIsNotNone(ticket_id)
        self.assertTrue(ticket_num.startswith("TCK-"))

        # Verify details
        details = get_ticket_details(ticket_id)
        self.assertEqual(details["category"], "Network")
        self.assertEqual(details["priority"], "Medium")
        self.assertEqual(details["status"], "Open")
        self.assertEqual(len(details["similar_tickets"]), 1)

        # Update status
        update_ticket_status(ticket_id, "In Progress", admin_notes="Assigned to Network admin.")
        updated_details = get_ticket_details(ticket_id)
        self.assertEqual(updated_details["status"], "In Progress")
        self.assertEqual(updated_details["admin_notes"], "Assigned to Network admin.")

    def test_06_dashboard_analytics(self):
        stats = get_dashboard_analytics()
        self.assertGreaterEqual(stats["total_tickets"], 1)
        self.assertIn("category_distribution", stats)
        self.assertIn("priority_distribution", stats)
        self.assertIn("sentiment_distribution", stats)
        print("\n[+] Live Database Stats:")
        print(f"    - Total Tickets: {stats['total_tickets']}")
        print(f"    - Categories   : {stats['category_distribution']}")

if __name__ == "__main__":
    unittest.main()
