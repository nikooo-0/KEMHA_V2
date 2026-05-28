"""
KEMHA V2 - Complete Package

Knowledge-Enhanced Multi-modal Hybrid Architecture
for Fake News Detection

Main Modules:
- config: Configuration classes
- data: Data loading
- models: Neural network models
- trainers: Training utilities
- evaluators: Evaluation utilities
- preprocessing: Feature extraction
- utils: I/O and helpers
"""
import os
import sys

# Version
__version__ = "2.0.0"
__author__ = "KEMHA Team"

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Import all submodules
from config import (
    get_config,
    BaseConfig,
    GossipCopConfig,
    WeiboConfig
)

from data.dataloaders import (
    KEMHADataset,
    KEMHACollate,
    create_dataloader,
    create_all_dataloaders
)

from models.classifiers import (
    get_model,
    KEMHANet,
    KEMHANetNoCoarse,
    KEMHANetNoFine,
    KEMHANetConcat,
    KEMHANetSoftmaxMoE,
    MODELS
)

from models.components import (
    CoarseAlignment,
    FineAlignment,
    MOEGate,
    KEMHAMoE,
    KEMHAMoESoftmax
)

from trainers import (
    set_seed,
    FocalLoss,
    TrainingLogger,
    plot_training_curves,
    train_one_epoch,
    evaluate,
    training_loop,
    train_gossipcop,
    train_weibo,
    main
)

from evaluators import (
    evaluate_model,
    evaluate_with_threshold_search,
    generate_report,
    plot_confusion_matrix,
    plot_roc_curve,
    save_predictions
)

from preprocessing import (
    load_clip_model,
    extract_image_features,
    extract_text_features,
    extract_emotion_features
)

from utils import (
    load_json_file,
    save_json_file,
    load_pickle_file,
    save_pickle_file,
    load_csv_file,
    normalize_id,
    print_header
)


__all__ = [
    '__version__',
    # Config
    'get_config',
    'BaseConfig',
    'GossipCopConfig',
    'WeiboConfig',
    # Data
    'KEMHADataset',
    'KEMHACollate',
    'create_dataloader',
    'create_all_dataloaders',
    # Models
    'get_model',
    'KEMHANet',
    'MODELS',
    'CoarseAlignment',
    'FineAlignment',
    'KEMHAMoE',
    # Training
    'set_seed',
    'FocalLoss',
    'training_loop',
    'train_gossipcop',
    'train_weibo',
    'main',
    # Evaluation
    'evaluate_model',
    'generate_report',
    'plot_confusion_matrix',
    # Utils
    'load_json_file',
    'load_pickle_file',
    'normalize_id',
    'print_header'
]


# Quick-start function
def quick_start(dataset='gossipcop', model_name='kemha'):
    """Quick start training.

    Args:
        dataset: Dataset name ('gossipcop' or 'weibo')
        model_name: Model architecture name

    Returns:
        tuple: (config, model, loaders)
    """
    print(f"Quick starting {dataset} with {model_name}...")

    # Config
    config = get_config(dataset)

    # Data
    train_loader, val_loader, test_loader = create_all_dataloaders(config)

    # Model
    model = get_model(model_name, config)

    return config, model, (train_loader, val_loader, test_loader)


if __name__ == "__main__":
    main()