"""Evaluation Module for KEMHA.

Provides comprehensive evaluation functions:
- Metrics computation
- Threshold search
- ROC/Confusion matrix plotting
- Detailed reports
"""
import os
import torch
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(model, dataloader, device, return_probs=False, threshold=0.5):
    """Evaluate model with optional threshold.

    Args:
        model: PyTorch model
        dataloader: DataLoader
        device: torch.device
        return_probs: Return probabilities
        threshold: Decision threshold

    Returns:
        dict: Metrics
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            logits, _ = model(batch)
            probs = torch.softmax(logits, dim=-1)

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            labels = batch['label'].cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Threshold-based predictions
    threshold_preds = (all_probs >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0

    metrics = {
        'accuracy': float(accuracy_score(all_labels, all_preds)),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'auc': float(auc),
        'confusion_matrix': confusion_matrix(all_labels, all_preds).tolist(),
    }

    return metrics


def evaluate_with_threshold_search(model, dataloader, device, target_class=1):
    """Evaluate with optimal threshold search."""
    model.eval()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            logits, _ = model(batch)
            probs = torch.softmax(logits, dim=-1)

            all_probs.extend(probs[:, target_class].cpu().numpy())
            all_labels.extend(batch['label'].cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Search best threshold
    best_t = 0.5
    best_f1 = 0.0

    for t in np.linspace(0.3, 0.8, 51):
        preds = (all_probs >= t).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            all_labels, preds, average='binary', zero_division=0
        )
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    # Final evaluation
    final_preds = (all_probs >= best_t).astype(int)

    return {
        'best_threshold': float(best_t),
        'accuracy': float(accuracy_score(all_labels, final_preds)),
        'f1': float(best_f1),
    }, all_labels, final_preds, all_probs


def generate_report(model, dataloader, device, save_dir=None, target_names=None):
    """Generate detailed evaluation report."""
    if target_names is None:
        target_names = ['Real', 'Fake']

    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_ids = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating Report"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            logits, _ = model(batch)
            probs = torch.softmax(logits, dim=-1)

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch['label'].cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            if 'id' in batch:
                all_ids.extend(batch['id'])

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Generate report
    report = classification_report(all_labels, all_preds, target_names=target_names, digits=4)
    cm = confusion_matrix(all_labels, all_preds)

    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'report': report,
        'confusion_matrix': cm.tolist(),
    }

    # Save if requested
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        # Save predictions
        df = pd.DataFrame({
            'id': all_ids,
            'true_label': all_labels,
            'pred_label': all_preds,
            'prob_fake': all_probs
        })
        df.to_csv(os.path.join(save_dir, 'predictions.csv'), index=False)

        # Save metrics
        with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
            json.dump({
                'accuracy': metrics['accuracy'],
                'confusion_matrix': cm.tolist()
            }, f, indent=4)

    return metrics


def plot_confusion_matrix(metrics, save_path=None, class_names=None):
    """Plot confusion matrix."""
    cm = np.array(metrics['confusion_matrix'])

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names or ['Real', 'Fake'],
                yticklabels=class_names or ['Real', 'Fake'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def plot_roc_curve(labels, probs, save_path=None):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def save_predictions(ids, labels, preds, probs, save_path):
    """Save predictions to CSV."""
    df = pd.DataFrame({
        'id': ids,
        'true_label': labels,
        'pred_label': preds,
        'prob_fake': probs
    })
    df.to_csv(save_path, index=False)
    return df