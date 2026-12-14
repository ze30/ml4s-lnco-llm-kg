"""Participant-level scientific analyses of the LNCO Study 4 interview knowledge graphs.

Self-contained (numpy/scipy/pandas/matplotlib/statsmodels only, no torch) so it runs on
any lab machine. Reads canonical LLM KGs (and, optionally, transcripts for the
interviewer-probing control) and writes aggregate-only outputs.

Entry point:  python -m src.science.run --help
"""

LEXICON_VERSION = "v1-preregistered-2026-12-14"
