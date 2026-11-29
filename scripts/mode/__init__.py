"""MoDE guardrail-update experiment (RQ1 + RQ2) library.

Heavy dependencies (torch, transformers, model weights) are imported lazily so
the offline tests can exercise the experiment logic without a GPU.
"""
