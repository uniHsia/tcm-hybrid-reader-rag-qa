"""Core package for the TCM retrieval-augmented QA system."""

import os

# This project uses PyTorch. Explicitly disable optional TensorFlow/Flax
# integrations before Transformers is imported, because an incompatible
# TensorFlow installation must not prevent the retrieval system from starting.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from .pipeline import TCMQAPipeline

__all__ = ["TCMQAPipeline"]
