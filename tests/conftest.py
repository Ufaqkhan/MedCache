import sys
from pathlib import Path

# Run the tests against this checkout without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
