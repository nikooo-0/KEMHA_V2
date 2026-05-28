# KEMHA Model Package

"""
This directory contains modular model components:

models/
├── components/     # Core neural network components
│   └── __init__.py  # Coarse/Fine alignment, MoE
├── encoders/       # Feature encoders (legacy)
└── classifiers/   # Classification heads
    └── networks.py # Main model architectures
"""

from .components import (
    CoarseAlignment,
    FineAlignment,
    MOEGate,
    MOEGateSoftmax,
    KEMHAMoE,
    KEMHAMoESoftmax
)

from .classifiers import (
    get_model,
    KEMHANet,
    KEMHANetNoCoarse,
    KEMHANetNoFine,
    KEMHANetConcat,
    KEMHANetSoftmaxMoE,
    MODELS
)

__all__ = [
    'CoarseAlignment',
    'FineAlignment',
    'MOEGate',
    'KEMHAMoE',
    'get_model',
    'KEMHANet',
    'MODELS'
]