"""
Flask Web Application End-to-End Route & Integration Tests
AI-Based Intelligent IT Support Ticket Management System
"""

import os
import sys
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app
from database.database import init_db, seed_default_users

class TestFlaskApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        init_db()
        seed_default_users()
        cls.client = app.test_client()

    def test_01_landing_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI IT Support System", response.data)

    def test_02_login_employee(self):
        response = self.client.post("/login", data={
            "email": "employee@company.com",
            "password": "Employee@123"
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Employee Dashboard", response.data)

    def test_03_login_admin(self):
        response = self.client.post("/login", data={
            "email": "admin@company.com",
            "password": "Admin@123"
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Admin Dashboard", response.data)

    def test_04_create_ticket_with_ml_inference(self):
        # 1. Login as employee
        self.client.post("/login", data={
            "email": "employee@company.com",
            "password": "Employee@123"
        }, follow_redirects=True)

        # 2. Submit ticket
        response = self.client.post("/ticket/create", data={
            "title": "Wi-Fi keeps dropping on my laptop",
            "description": "Wi-Fi connection keeps dropping every few minutes on my office laptop and cannot connect to office router."
        }, follow_redirects=True)
        
        self.assertEqual(response.status_code, 200)
        # Should redirect to ticket analysis page
        self.assertIn(b"AI Ticket Analysis Result", response.data)
        self.assertIn(b"Predicted Category", response.data)
        self.assertIn(b"Network", response.data)
        self.assertIn(b"Recommended Solution", response.data)
        self.assertIn(b"Cosine Similarity", response.data)

    def test_05_admin_ml_analytics(self):
        # Login as admin
        self.client.post("/login", data={
            "email": "admin@company.com",
            "password": "Admin@123"
        }, follow_redirects=True)

        response = self.client.get("/admin/ml_analytics")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Category Model (8 Classes)", response.data)
        self.assertIn(b"Priority Model (4 Classes)", response.data)
        self.assertIn(b"Sentiment Model (3 Classes)", response.data)
        self.assertIn(b"Per-Class Classification Report", response.data)

    def test_06_unauthorized_admin_access_blocked(self):
        # Login as employee
        self.client.post("/login", data={
            "email": "employee@company.com",
            "password": "Employee@123"
        }, follow_redirects=True)

        # Attempt to access admin dashboard
        response = self.client.get("/admin/dashboard", follow_redirects=True)
        self.assertIn(b"Access denied", response.data)

    def test_07_empty_ticket_validation(self):
        self.client.post("/login", data={
            "email": "employee@company.com",
            "password": "Employee@123"
        }, follow_redirects=True)

        response = self.client.post("/ticket/create", data={
            "title": "",
            "description": ""
        }, follow_redirects=True)
        self.assertIn(b"Please enter both ticket subject", response.data)

if __name__ == "__main__":
    unittest.main()
