import sys
from pathlib import Path

# The MNIST code imports its modules as top-level packages (crl, utilities, ...),
# so tests need the MNIST directory on the import path. The tests directory
# itself is added so shared test helpers can be imported directly.
MNIST_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for path in (MNIST_DIR, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
