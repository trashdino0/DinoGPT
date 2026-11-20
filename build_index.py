"""One-time (or --force) index builder: python build_index.py [--force]"""

import sys

from rag import build_index, index_stats

if __name__ == "__main__":
    force = "--force" in sys.argv
    print(build_index(force=force))
    print(index_stats())
