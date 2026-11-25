"""Pytest configuration: run the tests without writing bytecode or log files into the source tree."""

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTEC3D_LOG_FILE", "0")   # (the solvers' log files: tests that need one give a path)
