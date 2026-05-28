# Config Module

"""Provides configuration classes for different datasets."""

from .base_config import (
    BaseConfig,
    GossipCopConfig,
    WeiboConfig,
    get_config
)

__all__ = [
    'BaseConfig',
    'GossipCopConfig',
    'WeiboConfig',
    'get_config'
]