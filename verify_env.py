"""
Environment Verification Script
AI-Based Intelligent IT Support Ticket Management System
"""

import sys
import os

def check_environment():
    print("=" * 60)
    print("   AI IT Support System - Environment Verification Check")
    print("=" * 60)
    
    all_passed = True
    
    # Check Python version
    py_version = sys.version_info
    print(f"[+] Python Version: {sys.version.split()[0]}", end=" ")
    if py_version >= (3, 9):
        print("-> OK")
    else:
        print("-> FAILED (Python >= 3.9 recommended)")
        all_passed = False

    # Check Libraries
    modules_to_test = [
        ("flask", "Flask (Web Framework)"),
        ("werkzeug", "Werkzeug (WSGI & Security Utilities)"),
        ("sklearn", "Scikit-Learn (Machine Learning)"),
        ("pandas", "Pandas (Data Analysis)"),
        ("numpy", "NumPy (Numerical Computing)"),
        ("scipy", "SciPy (Scientific Algorithms)"),
        ("joblib", "Joblib (Model Serialization)"),
        ("matplotlib", "Matplotlib (Plotting)"),
        ("seaborn", "Seaborn (Statistical Data Visualization)"),
        ("sqlite3", "SQLite3 (Database Engine)")
    ]

    import importlib.metadata

    for mod_name, label in modules_to_test:
        try:
            mod = __import__(mod_name)
            try:
                version = importlib.metadata.version(mod_name)
            except Exception:
                version = getattr(mod, "__version__", "built-in")
            print(f"[+] {label:42} : Version {version:<10} -> OK", flush=True)
        except ImportError as e:
            print(f"[-] {label:42} : MISSING ({e}) -> FAILED", flush=True)
            all_passed = False

    # Check Required Project Folders
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    required_folders = ["dataset", "ml", "models", "database", "templates", "static", "tests"]
    
    print("\n[+] Checking Project Folders:")
    for folder in required_folders:
        folder_path = os.path.join(base_dir, folder)
        if os.path.isdir(folder_path):
            print(f"    - {folder:12} : Exists and readable -> OK")
        else:
            print(f"    - {folder:12} : Missing -> FAILED")
            all_passed = False

    print("=" * 60)
    if all_passed:
        print(">> ALL ENVIRONMENT AND FOLDER CHECKS PASSED SUCCESSFULLY!")
        print(">> PHASE 1 READY.")
        print("=" * 60)
        sys.exit(0)
    else:
        print(">> SOME CHECKS FAILED. Please review missing components.")
        print("=" * 60)
        sys.exit(1)

if __name__ == "__main__":
    check_environment()
