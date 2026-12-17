"""
Pytest configuration — adds project root to sys.path so imports resolve cleanly.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
