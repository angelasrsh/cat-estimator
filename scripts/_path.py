# Lets `python scripts/xyz.py` import the catmood package from the project root.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
