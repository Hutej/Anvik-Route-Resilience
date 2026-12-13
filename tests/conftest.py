# pytest configuration for the ANVIK tests.
#
# WHAT IT DOES
#     Adds scripts/inspection to sys.path so tests can `import common`.
# RUN
#     cd /home/hutej/Projects/anvik && venv/bin/python -m pytest -q tests
# OUTPUT
#     No output itself; makes the imports in test_inspection.py work.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "inspection"))
