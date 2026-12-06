"""Conghui scene reconstruction. Start with README.md and pipeline/.

Historical imports are resolved in one compatibility directory. Current code
uses the explicit pipeline/tools/experiments paths; no top-level link forest.
"""
from pathlib import Path as _Path
__path__.append(str(_Path(__file__).parent / 'compat/modules'))
