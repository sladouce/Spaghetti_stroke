"""Meal-based multiple single-case analysis."""

import sys

__version__ = "1.0.0"

# The scripts print tables with typographic minus signs and degree symbols; make sure this works
# on consoles whose default encoding cannot represent them (for example cp1252 on Windows).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and (getattr(_stream, "encoding", "") or "").lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8", errors="replace")
