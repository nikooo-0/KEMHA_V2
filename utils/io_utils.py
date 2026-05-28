"""Utility Functions for KEMHA.

Common utility functions:
- JSON/ Pickle loading and saving
- Data cleaning
- Result processing
"""
import json
import pickle
import os
import re
import csv
import numpy as np
import pandas as pd
from pathlib import Path


# ============ File I/O ============

def load_json_file(json_path):
    """Load JSON file with error handling."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"[Error] JSON file not found: {json_path}")
        return {}
    except json.JSONDecodeError:
        print(f"[Error] Invalid JSON format: {json_path}")
        # Try to fix
        with open(json_path, 'r', encoding='utf-8') as f:
            content = f.read()
            pattern = r"'(\d+)':\s*({[^}]+})"
            matches = re.findall(pattern, content)
            data = {}
            for match in matches:
                try:
                    fixed_json = match[1].replace("'", '"')
                    data[match[0]] = json.loads(fixed_json)
                except:
                    pass
            return data


def save_json_file(data, json_path):
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_pickle_file(pickle_path):
    """Load Pickle file."""
    try:
        with open(pickle_path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"[Error] Pickle file not found: {pickle_path}")
        return []
    except Exception as e:
        print(f"[Error] Failed to load pickle: {e}")
        return []


def save_pickle_file(data, pickle_path):
    """Save data to Pickle file."""
    os.makedirs(os.path.dirname(pickle_path), exist_ok=True)
    with open(pickle_path, 'wb') as f:
        pickle.dump(data, f)


def load_csv_file(csv_path, encoding='utf-8'):
    """Load CSV file."""
    try:
        return pd.read_csv(csv_path, encoding=encoding)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, encoding='latin1')


def save_csv_file(df, csv_path):
    """Save DataFrame to CSV."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)


# ============ Data Cleaning ============

def is_knowledge_empty(knowledge_data):
    """Check if knowledge data is empty."""
    if not knowledge_data:
        return True

    if isinstance(knowledge_data, str):
        if knowledge_data.strip() == '[]':
            return True
        try:
            parsed = json.loads(knowledge_data)
            return not parsed
        except:
            return False

    elif isinstance(knowledge_data, list):
        return len(knowledge_data) == 0

    elif isinstance(knowledge_data, dict):
        return not bool(knowledge_data)

    return False


def find_failed_entries(json_data):
    """Find failed entries in JSON data."""
    failed_ids = []
    for news_id, entry in json_data.items():
        text_knowledge = entry.get('text knowledge', entry.get('text_knowledge', []))
        image_knowledge = entry.get('image knowledge', entry.get('image_knowledge', []))

        if is_knowledge_empty(text_knowledge) and is_knowledge_empty(image_knowledge):
            failed_ids.append(news_id)

    return failed_ids


def clean_text(text):
    """Clean text data."""
    if not text:
        return ""
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def normalize_id(uid):
    """Normalize sample ID for matching."""
    s = str(uid).strip()
    if '/' in s:
        s = s.split('/')[-1]
    if '\\' in s:
        s = s.split('\\')[-1]
    if '.' in s:
        s = s.split('.')[0]
    return re.sub(r'\D', '', s)


# ============ Model Results ============

def load_results(results_dir):
    """Load all results from directory."""
    results = {}
    for f in os.listdir(results_dir):
        if f.endswith('.json'):
            path = os.path.join(results_dir, f)
            data = load_json_file(path)
            results[f] = data
    return results


def aggregate_predictions(prediction_files, output_path):
    """Aggregate predictions from multiple files."""
    all_preds = []
    for pf in prediction_files:
        df = load_csv_file(pf)
        all_preds.append(df)

    combined = pd.concat(all_preds, ignore_index=True)
    combined.to_csv(output_path, index=False)
    return combined


def compute_ensemble(prediction_files, method='vote'):
    """Ensemble predictions from multiple models."""
    dfs = [load_csv_file(pf) for pf in prediction_files]

    if method == 'vote':
        # Majority voting
        votes = np.stack([df['pred_label'].values for df in dfs])
        ensemble = np.round(np.mean(votes, axis=0)).astype(int)
    elif method == 'avg_prob':
        # Average probabilities
        probs = np.stack([df['prob_fake'].values for df in dfs])
        ensemble = (np.mean(probs, axis=0) >= 0.5).astype(int)

    return ensemble


# ============ Print Utilities ============

def print_progress(current, total, prefix='', suffix=''):
    """Print progress bar."""
    pct = current / total * 100
    bar_len = 30
    filled = int(bar_len * current // total)
    bar = '█' * filled + '-' * (bar_len - filled)
    print(f'{prefix} |{bar}| {pct:.1f}% {suffix}', end='\r')


def print_header(text):
    """Print section header."""
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)