#!/usr/bin/env python
"""CLI for Accuracy-Guided Compression with Fast Model Recovery.

    python experiments/run_guided.py --stage train --seeds 0 1 2
    python experiments/run_guided.py --stage benchmark
    python experiments/run_guided.py --stage aggregate

See `python experiments/run_guided.py --help` and docs/REPRODUCIBILITY.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recaccel.guided.experiment import main  # noqa: E402

if __name__ == "__main__":
    main()
