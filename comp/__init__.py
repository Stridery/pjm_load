"""INFORMS ENRE 2026-27 price challenge. Self-contained: reads src/, never writes to it.

src.config validates PJM_DATASET at import and comp imports it (for the shared network classes
and their hyperparameters). Nothing comp takes from it depends on the zone, so pin a valid one
for this process rather than fail on whatever the shell happens to have set.
"""
import os

os.environ['PJM_DATASET'] = 'dom'
os.environ.pop('PJM_TRAIN_ONLY', None)
