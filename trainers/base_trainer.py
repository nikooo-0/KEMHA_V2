"""Complete Training Module for KEMHA V2.

Based on train_gs2.py with all advanced features:
- Gradient accumulation
- Mixed precision training
- SWA (Stochastic Weight Averaging)
- Threshold search
- Early stopping
- Multiple checkpoint types
"""
import os
import sys
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import numpy as np
import json
import random
import copy
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from transformers import get_cosine_schedule_with_warmup
from torch.cuda.amp import autocast, GradScaler


# ============ Constants ============

TENSOR_KEYS = [
    'c_text', 'c_image',
    'input_ids', 'attn_mask', 'token_type_ids',
    'emo_text', 'label'
]


# ============ Utility Functions ============

def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def average_weights(state_dicts):
    """SWA: Average model weights."""
    avg_dict = copy.deepcopy(state_dicts[0])
    for key in avg_dict:
        if not avg_dict[key].is_floating_point():
            continue
        for i in range(1, len(state_dicts)):
            avg_dict[key] += state_dicts[i][key]
        avg_dict[key] = avg_dict[key] / len(state_dicts)
    return avg_dict


def search_best_threshold(logits, labels, target_class=1):
    """Search optimal threshold for F1 optimization."""
    if isinstance(logits, torch.Tensor):
        probs = torch.softmax(logits, dim=1)[:, target_class].cpu().numpy()
    else:
        probs = torch.softmax(torch.tensor(logits), dim=1)[:, target_class].numpy()

    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    best_t = 0.5
    best_score = 0.0
    thresholds = np.linspace(0.3, 0.8, 51)

    print(f"\n[Threshold Search] Scanning {len(thresholds)} thresholds...")

    for t in thresholds:
        preds = (probs >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='macro', zero_division=0)
        if f1 > best_score:
            best_score = f1
            best_t = t

    print(f"[Threshold Search] Best: {best_t:.3f} (F1: {best_score:.4f})")
    return best_t


# ============ Loss Functions ============

class FocalLoss(nn.Module):
    """Focal Loss with label smoothing."""
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction='none', label_smoothing=label_smoothing)

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets.data.view(-1)).view_as(targets)
        else:
            at = 1.0

        f_loss = at * ((1 - pt) ** self.gamma) * ce_loss
        return torch.mean(f_loss)


# ============ Logging Utilities ============

class TrainingLogger:
    """Training progress logger."""

    def __init__(self, save_dir: str):
        self.save_dir = save_dir
        self.save_path = os.path.join(save_dir, "training_log.json")
        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [], "val_f1": []
        }

    def log(self, t_loss, t_acc, v_loss, v_acc, v_f1):
        self.history["train_loss"].append(float(t_loss))
        self.history["train_acc"].append(float(t_acc))
        self.history["val_loss"].append(float(v_loss))
        self.history["val_acc"].append(float(v_acc))
        self.history["val_f1"].append(float(v_f1))

        with open(self.save_path, 'w') as f:
            json.dump(self.history, f, indent=4)


def plot_training_curves(log_path, output_path):
    """Plot training curves with enhanced styling."""
    if not os.path.exists(log_path):
        print(f"[Warning] Log file not found: {log_path}")
        return

    with open(log_path, 'r') as f:
        history = json.load(f)

    epochs = range(1, len(history['train_loss']) + 1)

    plt.style.use('bmh')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Loss Curve
    ax1.plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='#1f77b4')
    ax1.plot(epochs, history['val_loss'], 's-', label='Val Loss', color='#d62728')
    if len(history['val_loss']) > 0:
        min_loss_idx = np.argmin(history['val_loss'])
        min_loss = history['val_loss'][min_loss_idx]
        ax1.annotate(f'{min_loss:.4f}',
                     xy=(min_loss_idx + 1, min_loss),
                     xytext=(min_loss_idx + 1, min_loss + 0.05),
                     arrowprops=dict(facecolor='black', shrink=0.05),
                     ha='center')
    ax1.set_title('Loss Curve')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Metrics Curve
    ax2.plot(epochs, history['val_acc'], 'o-', label='Val Acc', color='#2ca02c')
    ax2.plot(epochs, history['val_f1'], '^-', label='Val F1', color='#ff7f0e')
    if len(history['val_f1']) > 0:
        max_f1_idx = np.argmax(history['val_f1'])
        max_f1 = history['val_f1'][max_f1_idx]
        ax2.annotate(f'{max_f1:.4f}',
                     xy=(max_f1_idx + 1, max_f1),
                     xytext=(max_f1_idx + 1, max_f1 - 0.05),
                     arrowprops=dict(facecolor='black', shrink=0.05),
                     ha='center')
    ax2.set_title('Validation Metrics')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"[Output] Curves saved: {output_path}")


# ============ Core Training Functions ============

def train_one_epoch(model, dataloader, optimizer, criterion, device,
                   epoch, scaler, scheduler, accumulation_steps=4):
    """Train for one epoch with gradient accumulation."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    optimizer.zero_grad()
    loop = tqdm(dataloader, desc=f"Training Epoch {epoch}")

    for i, batch in enumerate(loop):
        # Prepare inputs
        inputs = {}
        for k in TENSOR_KEYS:
            if k in batch:
                inputs[k] = batch[k].to(device)

        # Forward with mixed precision
        with autocast():
            logits, _ = model(inputs)
            loss = criterion(logits, inputs['label'])
            loss = loss / accumulation_steps

        # Backward
        scaler.scale(loss).backward()

        # Optimizer step
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        # Metrics
        current_real_loss = loss.item() * accumulation_steps
        total_loss += current_real_loss
        preds = torch.argmax(logits, dim=1)
        correct += (preds == inputs['label']).sum().item()
        total += inputs['label'].size(0)

        loop.set_postfix(loss=current_real_loss, acc=correct / total)

    return total_loss / len(dataloader), correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, return_logits=False):
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_logits_list = []

    if len(dataloader) == 0:
        empty_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        if return_logits:
            return 0.0, 0.0, empty_metrics, [], [], []
        return 0.0, 0.0, empty_metrics

    for batch in dataloader:
        inputs = {}
        for k in TENSOR_KEYS:
            if k in batch:
                inputs[k] = batch[k].to(device)

        logits, _ = model(inputs)
        loss = criterion(logits, inputs['label'])
        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(inputs['label'].cpu().numpy())

        if return_logits:
            all_logits_list.append(logits.cpu())

    avg_loss = total_loss / len(dataloader)
    overall_acc = accuracy_score(all_labels, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )

    metrics = {
        "accuracy": float(overall_acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1)
    }

    if return_logits:
        all_logits = torch.cat(all_logits_list, dim=0)
        return avg_loss, overall_acc, metrics, np.array(all_labels), np.array(all_preds), all_logits

    return avg_loss, overall_acc, metrics


# ============ Main Training Loop ============

def training_loop(model, train_loader, val_loader, config, save_dir,
               max_epochs=None, accumulation_steps=4, use_amp=True,
               early_stopping_patience=5, swa_top_n=3, freeze_bert=False):
    """Complete training loop with all advanced features.

    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration object
        save_dir: Directory to save checkpoints
        max_epochs: Max epochs (default from config)
        accumulation_steps: Gradient accumulation steps
        use_amp: Use automatic mixed precision
        early_stopping_patience: Early stopping patience
        swa_top_n: Number of top models for SWA
        freeze_bert: Freeze BERT parameters
    """
    set_seed(42)
    os.makedirs(save_dir, exist_ok=True)

    device = config.device
    model = model.to(device)

    # Freeze BERT if requested
    if freeze_bert and hasattr(model, 'fine_aligner'):
        if hasattr(model.fine_aligner, 'bert'):
            print("   -> Freezing BERT parameters...")
            for param in model.fine_aligner.bert.parameters():
                param.requires_grad = False

    # Compute class weights
    train_dataset = train_loader.dataset
    if hasattr(train_dataset, 'get_label_distribution'):
        counts = train_dataset.get_label_distribution()
    else:
        counts = [1000, 1000]
        print(f"[Warning] Using default counts: {counts}")

    total_samples = sum(counts)
    class_weights = [total_samples / (2 * c) if c > 0 else 1.0 for c in counts]
    alpha_tensor = torch.tensor(class_weights).float().to(device)
    print(f"   -> Focal Alpha: {alpha_tensor.cpu().numpy()}")

    # Optimizer (only trainable params if BERT frozen)
    if freeze_bert:
        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = AdamW(trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    # Scheduler
    num_epochs = max_epochs or config.num_epochs
    total_steps = len(train_loader) * num_epochs // accumulation_steps
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    scaler = GradScaler() if use_amp else None
    criterion = FocalLoss(alpha=alpha_tensor, gamma=2.0).to(device)
    logger = TrainingLogger(save_dir)

    # Training state
    best_f1 = 0.0
    best_val_loss = float('inf')
    early_stop_counter = 0
    swa_candidates = []

    print(f"\n>>> Starting Training Loop ({num_epochs} epochs)...")

    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, epoch, scaler, scheduler, accumulation_steps
        )

        # Validate
        val_loss, val_acc, val_metrics = evaluate(model, val_loader, criterion, device)
        logger.log(train_loss, train_acc, val_loss, val_acc, val_metrics['f1'])

        print(f"Epoch {epoch:02d} | T_Loss: {train_loss:.4f} | V_Loss: {val_loss:.4f} | V_F1: {val_metrics['f1']:.4f}")

        # Checkpoint: Best F1
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            torch.save(model.state_dict(), os.path.join(save_dir, "best_f1_model.pth"))
            print(f"   >>> [Save] Best F1 Model ({best_f1:.4f})")

        # Save SWA candidates
        current_ckpt = os.path.join(save_dir, f"ckpt_epoch_{epoch}.pth")
        torch.save(model.state_dict(), current_ckpt)
        swa_candidates.append((val_metrics['f1'], current_ckpt))
        swa_candidates.sort(key=lambda x: x[0], reverse=True)
        if len(swa_candidates) > swa_top_n:
            _, worst_path = swa_candidates.pop()
            if os.path.exists(worst_path):
                os.remove(worst_path)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= early_stopping_patience:
                print(f"   !!! Early stopping at Epoch {epoch} !!!")
                break

    # Post-training
    print(f"\n{'='*60}")
    print("Processing SWA...")
    if len(swa_candidates) > 0:
        loaded_dicts = [torch.load(p[1], map_location=device) for p in swa_candidates]
        avg_state = average_weights(loaded_dicts)
        swa_path = os.path.join(save_dir, "swa_model.pth")
        torch.save(avg_state, swa_path)
        print(f"   -> SWA Model saved: {swa_path}")
        model.load_state_dict(avg_state)
        test_model_name = "SWA Model"
    else:
        model.load_state_dict(torch.load(os.path.join(save_dir, "best_f1_model.pth"), map_location=device))
        test_model_name = "Best F1 Model"

    # Plot curves
    plot_training_curves(logger.save_path, os.path.join(save_dir, "training_curves.png"))

    return model, logger.history, test_model_name


# ============ Quick Entry Points ============

def train_gossipcop(config):
    """Train on GossipCop dataset."""
    from config import GossipCopConfig

    print("[System] Training on GossipCop...")
    from data.dataloaders import create_dataloader
    from models.classifiers import get_model

    train_loader = create_dataloader(config, mode='train')
    val_loader = create_dataloader(config, mode='val')
    model = get_model('kemha', config)

    model, history, test_model_name = training_loop(
        model, train_loader, val_loader, config,
        save_dir=config.checkpoint_dir,
        freeze_bert=True
    )

    return model, history, test_model_name


def train_weibo(config):
    """Train on Weibo dataset."""
    from config import WeiboConfig

    print("[System] Training on Weibo...")
    from data.dataloaders import create_dataloader
    from models.classifiers import get_model

    train_loader = create_dataloader(config, mode='train')
    val_loader = create_dataloader(config, mode='val')
    model = get_model('kemha', config)

    model, history, test_model_name = training_loop(
        model, train_loader, val_loader, config,
        save_dir=config.checkpoint_dir,
        freeze_bert=False  # Chinese BERT needs training
    )

    return model, history, test_model_name


# Entry point
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='gossipcop',
                        choices=['gossipcop', 'weibo'])
    args = parser.parse_args()

    from config import get_config
    config = get_config(args.dataset)

    if args.dataset == 'gossipcop':
        train_gossipcop(config)
    else:
        train_weibo(config)


if __name__ == "__main__":
    main()