"""KEMHA Model Configuration Module.

This module provides configuration classes for different datasets supported by the KEMHA model.
Each dataset configuration extends the base configuration with dataset-specific paths and hyperparameters.
"""
import os
import torch
from dataclasses import dataclass, field
from typing import Dict, Optional, Union

# Get project root directory (parent of config/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@datlass
class BaseConfig:
    """Base configuration for all KEMHA experiments."""
    # Device
    device: torch.device = field(default_factory=lambda: torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    # Data directories
    root_dir: str = ""
    checkpoint_dir: str = ""

    # Model dimensions
    clip_embed_dim: int = 512
    bert_hidden_dim: int = 768
    emotion_text_dim: int = 54
    emotion_img_dim: int = 512
    common_dim: int = 256
    num_classes: int = 2

    # Model paths
    clip_model_name: str = "openai/clip-vit-base-patch32"
    bert_model_path: str = "bert-base-uncased"

    # Data parameters
    max_text_length: int = 300
    max_summary_length: int = 128
    image_size: int = 224
    batch_size: int = 32
    num_epochs: int = 10
    learning_rate: float = 2e-5
    weight_decay: float = 0.02
    dropout: float = 0.5
    num_workers: int = 4

    # Model options
    freeze_clip: bool = True

    # Emotion feature path (optional)
    emotion_resources_path: str = ""
    baidu_api_credentials: Dict = field(default_factory=dict)

    def __post_init__(self):
        if self.checkpoint_dir:
            os.makedirs(self.checkpoint_dir, exist_ok=True)


@dataclass
class GossipCopConfig(BaseConfig):
    """Configuration for GossipCop dataset."""
    # Use environment variable if set, otherwise use relative path from project root
    root_dir: str = field(default_factory=lambda: os.environ.get('KEMHA_DATA_ROOT', os.path.join(PROJECT_ROOT, 'data', 'gossipcop')))

    # GossipCop paths
    train_coarse_path: str = field(init=False)
    train_fine_path: str = field(init=False)
    train_emo_path: str = field(init=False)
    val_coarse_path: str = field(init=False)
    val_fine_path: str = field(init=False)
    val_emo_path: str = field(init=False)
    test_coarse_path: str = field(init=False)
    test_fine_path: str = field(init=False)
    test_emo_path: str = field(init=False)
    checkpoint_dir: str = ""

    clip_embed_dim: int = 512
    bert_hidden_dim: int = 768
    emotion_text_dim: int = 54
    emotion_img_dim: int = 512
    common_dim: int = 256
    num_classes: int = 2

    clip_model_name: str = "openai/clip-vit-base-patch32"
    bert_model_path: str = "bert-base-uncased"

    max_text_length: int = 300
    max_summary_length: int = 128
    image_size: int = 224
    batch_size: int = 32
    num_epochs: int = 10
    learning_rate: float = 2e-5
    weight_decay: float = 0.02
    dropout: float = 0.6
    num_workers: int = 4

    freeze_clip: bool = True
    # Use environment variable if set, otherwise use relative path from project root
    emotion_resources_path: str = field(default_factory=lambda: os.environ.get('KEMHA_EMOTION_RESOURCES', os.path.join(PROJECT_ROOT, 'utils', 'Emotion')))
    # Baidu API credentials - set via environment variable or replace with your own
    baidu_api_credentials: Dict = field(default_factory=lambda: {
        'app_id': os.environ.get('BAIDU_APP_ID', 'YOUR_APP_ID'),
        'api_key': os.environ.get('BAIDU_API_KEY', 'YOUR_API_KEY'),
        'secret_key': os.environ.get('BAIDU_SECRET_KEY', 'YOUR_SECRET_KEY')
    })

    def __post_init__(self):
        self.train_coarse_path = os.path.join(self.root_dir, "features/gossipcop_train_coarse.pt")
        self.train_fine_path = os.path.join(self.root_dir, "train_reasoning_top10.csv")
        self.train_emo_path = os.path.join(self.root_dir, "features/gossipcop_train_aux.pkl")

        self.val_coarse_path = os.path.join(self.root_dir, "features/gossipcop_val_coarse.pt")
        self.val_fine_path = os.path.join(self.root_dir, "val_reasoning_top10.csv")
        self.val_emo_path = os.path.join(self.root_dir, "features/gossipcop_val_aux.pkl")

        self.test_coarse_path = os.path.join(self.root_dir, "features/gossipcop_test_coarse.pt")
        self.test_fine_path = os.path.join(self.root_dir, "test_reasoning_top10.csv")
        self.test_emo_path = os.path.join(self.root_dir, "features/gossipcop_test_aux.pkl")

        self.checkpoint_dir = os.path.join(self.root_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)


@dataclass
class WeiboConfig(BaseConfig):
    """Configuration for Weibo dataset."""
    # Use environment variable if set, otherwise use relative path from project root
    root_dir: str = field(default_factory=lambda: os.environ.get('KEMHA_DATA_ROOT', os.path.join(PROJECT_ROOT, 'data', 'weibo')))

    # Weibo paths
    train_coarse_path: str = field(init=False)
    train_fine_path: str = field(init=False)
    train_emo_path: str = field(init=False)
    val_coarse_path: str = field(init=False)
    val_fine_path: str = field(init=False)
    val_emo_path: str = field(init=False)
    test_coarse_path: str = field(init=False)
    test_fine_path: str = field(init=False)
    test_emo_path: str = field(init=False)
    checkpoint_dir: str = ""

    clip_embed_dim: int = 512
    bert_hidden_dim: int = 768
    emotion_text_dim: int = 55
    emotion_img_dim: int = 512
    common_dim: int = 256
    num_classes: int = 2

    clip_model_name: str = "OFA-Sys/chinese-clip-vit-base-patch16"
    bert_model_path: str = "bert-base-chinese"

    max_text_length: int = 512
    max_summary_length: int = 128
    image_size: int = 224
    batch_size: int = 64
    num_epochs: int = 20
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    dropout: float = 0.5
    num_workers: int = 4

    freeze_clip: bool = True
    # Use environment variable if set, otherwise use relative path from project root
    emotion_resources_path: str = field(default_factory=lambda: os.environ.get('KEMHA_EMOTION_RESOURCES', os.path.join(PROJECT_ROOT, 'utils', 'Emotion')))
    # Baidu API credentials - set via environment variable or replace with your own
    baidu_api_credentials: Dict = field(default_factory=lambda: {
        'app_id': os.environ.get('BAIDU_APP_ID', 'YOUR_APP_ID'),
        'api_key': os.environ.get('BAIDU_API_KEY', 'YOUR_API_KEY'),
        'secret_key': os.environ.get('BAIDU_SECRET_KEY', 'YOUR_SECRET_KEY')
    })

    def __post_init__(self):
        self.train_coarse_path = os.path.join(self.root_dir, "weibo_train_coarse.pt")
        self.train_fine_path = os.path.join(self.root_dir, "reasoning_train.csv")
        self.train_emo_path = os.path.join(self.root_dir, "weibo_train_emo.pkl")

        self.val_coarse_path = os.path.join(self.root_dir, "weibo_val_coarse.pt")
        self.val_fine_path = os.path.join(self.root_dir, "reasoning_val.csv")
        self.val_emo_path = os.path.join(self.root_dir, "weibo_val_emo.pkl")

        self.test_coarse_path = os.path.join(self.root_dir, "weibo_test_coarse.pt")
        self.test_fine_path = os.path.join(self.root_dir, "reasoning_test.csv")
        self.test_emo_path = os.path.join(self.root_dir, "weibo_test_emo.pkl")

        self.checkpoint_dir = os.path.join(self.root_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)


def get_config(dataset: str) -> Union[GossipCopConfig, WeiboConfig]:
    """Factory function to get configuration by dataset name.

    Args:
        dataset: Name of the dataset ('gossipcop' or 'weibo')

    Returns:
        Appropriate configuration object
    """
    configs = {
        'gossipcop': GossipCopConfig,
        'weibo': WeiboConfig,
    }
    if dataset.lower() not in configs:
        raise ValueError(f"Unknown dataset: {dataset}. Available: {list(configs.keys())}")
    return configs[dataset.lower()]()