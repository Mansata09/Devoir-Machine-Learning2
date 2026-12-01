from pathlib import Path

def test_app_exists():
    assert Path("app.py").exists()