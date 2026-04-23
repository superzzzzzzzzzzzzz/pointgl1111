"""Compatibility wrapper around the unified classification trainer.

This module is kept so older imports keep working, while all training and
ScanObjectNN-C evaluation logic now lives in examples.classification.train.
"""

from examples.classification.train import (
    evaluate_scanobjectnnc,
    main,
    testscanobjectnnc,
    validate_scanobjectnnc,
)

__all__ = [
    'evaluate_scanobjectnnc',
    'main',
    'testscanobjectnnc',
    'validate_scanobjectnnc',
]
