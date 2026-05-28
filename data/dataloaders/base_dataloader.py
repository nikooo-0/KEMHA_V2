"""Data Loaders for KEMHA.

Provides unified dataset classes and dataloader factories.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import os
import joblib
import pandas as pd
import numpy as np
from transformers import AutoTokenizer
import re
import pickle


# ============ Base Dataset Class ============

class KEMHADataset(Dataset):
    """Base dataset for KEMHA model.

    Loads data from three sources:
    1. Coarse features (.pt): CLIP text/image embeddings
    2. Emotion features (.pkl): Auxiliary emotion features
    3. Fine text (.csv): Reasoning text for fine-grained pathway
    """

    TENSOR_KEYS = [
        'c_text', 'c_image',
        'input_ids', 'attn_mask', 'token_type_ids',
        'emo_text', 'label'
    ]

    def __init__(self, config, mode='train', tokenizer=None):
        self.config = config
        self.mode = mode

        # Initialize tokenizer
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.bert_model_path)
        self.max_len = getattr(config, 'max_text_length', 512)

        # Determine paths based on config
        self.coarse_path = self._get_path(config, 'coarse', mode)
        self.fine_path = self._get_path(config, 'fine', mode)
        self.emo_path = self._get_path(config, 'emo', mode)

        print(f"\n[{mode.upper()}] Loading data from: {config.root_dir}")

        # Initialize mappings
        self.coarse_data = self._load_coarse_features()
        self.emo_map = self._load_emotion_features()
        self.text_map = self._load_text_map()

        # Find intersection of valid IDs
        self.valid_sample_ids = self._align_ids()

        if len(self.valid_sample_ids) == 0:
            raise ValueError("No valid samples! Check data files.")

        # Pre-tokenize all texts for efficiency
        self._pre_tokenize_all()

    def _get_path(self, config, feature_type, mode):
        """Get file path for feature type.

        Supports both new naming (train_coarse_path) and legacy naming (gossip_train_coarse_path).
        """
        # New naming convention
        new_mapping = {
            ('coarse', 'train'): getattr(config, 'train_coarse_path', None),
            ('coarse', 'val'): getattr(config, 'val_coarse_path', None),
            ('coarse', 'test'): getattr(config, 'test_coarse_path', None),
            ('fine', 'train'): getattr(config, 'train_fine_path', None),
            ('fine', 'val'): getattr(config, 'val_fine_path', None),
            ('fine', 'test'): getattr(config, 'test_fine_path', None),
            ('emo', 'train'): getattr(config, 'train_emo_path', None),
            ('emo', 'val'): getattr(config, 'val_emo_path', None),
            ('emo', 'test'): getattr(config, 'test_emo_path', None),
        }

        # Legacy naming for GossipCop
        legacy_mapping = {
            ('coarse', 'train'): getattr(config, 'gossip_train_coarse_path', None),
            ('coarse', 'val'): getattr(config, 'gossip_val_coarse_path', None),
            ('coarse', 'test'): getattr(config, 'gossip_test_coarse_path', None),
            ('fine', 'train'): getattr(config, 'gossip_train_fine_path', None),
            ('fine', 'val'): getattr(config, 'gossip_val_fine_path', None),
            ('fine', 'test'): getattr(config, 'gossip_test_fine_path', None),
            ('emo', 'train'): getattr(config, 'gossip_train_emo_path', None),
            ('emo', 'val'): getattr(config, 'gossip_val_emo_path', None),
            ('emo', 'test'): getattr(config, 'gossip_test_emo_path', None),
        }

        # Try new name first, then legacy
        key = (feature_type, mode)
        path = new_mapping.get(key)
        if path is None:
            path = legacy_mapping.get(key)

        return path if path else ''

    def _normalize_id(self, uid):
        """Normalize sample ID for consistent matching."""
        s = str(uid).strip()
        if '/' in s:
            s = s.split('/')[-1]
        if '\\' in s:
            s = s.split('\\')[-1]
        if '.' in s:
            s = s.split('.')[0]
        return re.sub(r'\D', '', s)

    def _load_coarse_features(self):
        """Load coarse CLIP features."""
        if not os.path.exists(self.coarse_path):
            raise FileNotFoundError(f"Coarse file: {self.coarse_path}")
        data = torch.load(self.coarse_path, map_location='cpu')

        # Build ID map
        self.coarse_id_map = {}
        for idx, raw_id in enumerate(data['ids']):
            norm_id = self._normalize_id(raw_id)
            self.coarse_id_map[norm_id] = idx

        print(f"   [Coarse] {len(self.coarse_id_map)} samples")
        return data

    def _load_emotion_features(self):
        """Load auxiliary emotion features."""
        mapping = {}
        if not os.path.exists(self.emo_path):
            print(f"   [Emotion] File not found, skipping")
            return mapping

        try:
            data = joblib.load(self.emo_path)
        except:
            with open(self.emo_path, 'rb') as f:
                data = pickle.load(f)

        if isinstance(data, dict):
            for raw_id, content in data.items():
                norm_id = self._normalize_id(raw_id)
                txt_f = content.get('text_feat')
                if txt_f is None:
                    txt_f = content.get('text_features')
                if txt_f is not None and txt_f is not False:
                    if not isinstance(txt_f, torch.Tensor):
                        if hasattr(txt_f, 'shape') and len(txt_f.shape) > 0:
                            txt_f = torch.tensor(txt_f, dtype=torch.float32)
                        else:
                            continue
                    mapping[norm_id] = txt_f

        print(f"   [Emotion] {len(mapping)} samples")
        return mapping

    def _load_text_map(self):
        """Load fine-grained text data from CSV."""
        mapping = {}
        if not os.path.exists(self.fine_path):
            return mapping

        try:
            df = pd.read_csv(self.fine_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(self.fine_path, encoding='latin1')

        # Find ID column
        id_col = None
        for col in ['image_id(s)', 'post_id', 'id', 'gossip_id', 'weibo_id']:
            if col in df.columns:
                id_col = col
                break
        if id_col is None:
            return mapping

        # Normalize columns
        if 'post_text' in df.columns and 'content' not in df.columns:
            df['content'] = df['post_text']

        df[id_col] = df[id_col].astype(str)
        df['content'] = df['content'].fillna("").astype(str)

        reasoning_col = 'reasoning_summary' if 'reasoning_summary' in df.columns else 'reasoning'
        if reasoning_col not in df.columns:
            df[reasoning_col] = "No reasoning."
        else:
            df[reasoning_col] = df[reasoning_col].fillna("No reasoning.")

        for _, row in df.iterrows():
            raw_val = row[id_col]
            norm_id = self._normalize_id(raw_val)
            mapping[norm_id] = {
                'news_text': row['content'],
                'reasoning_text': row[reasoning_col]
            }

        print(f"   [Text] {len(mapping)} samples")
        return mapping

    def _align_ids(self):
        """Find intersection of all valid IDs."""
        set_c = set(self.coarse_id_map.keys())
        set_e = set(self.emo_map.keys())
        set_t = set(self.text_map.keys())

        inter_ce = set_c & set_e
        valid_ids = inter_ce & set_t

        print(f"   [{self.mode.upper()}] Valid samples: {len(valid_ids)}")
        return sorted(list(valid_ids))

    def _pre_tokenize_all(self):
        """Pre-tokenize all texts for efficiency."""
        print(f"[{self.mode.upper()}] Pre-tokenizing texts...")

        news_list = []
        reason_list = []
        for uid in self.valid_sample_ids:
            news_list.append(self.text_map[uid]['news_text'])
            reason_list.append(self.text_map[uid]['reasoning_text'])

        encoded = self.tokenizer(
            text=news_list,
            text_pair=reason_list,
            truncation='only_first',
            max_length=self.max_len,
            padding='max_length',
            return_tensors='pt'
        )

        self.tokenized_data = {}
        for idx, uid in enumerate(self.valid_sample_ids):
            token_type_ids = (encoded['token_type_ids'][idx]
                             if 'token_type_ids' in encoded
                             else torch.zeros_like(encoded['input_ids'][idx]))

            self.tokenized_data[uid] = {
                'input_ids': encoded['input_ids'][idx],
                'attn_mask': encoded['attention_mask'][idx],
                'token_type_ids': token_type_ids
            }

        print(f"[{self.mode.upper()}] Tokenization done!")

    def __len__(self):
        return len(self.valid_sample_ids)

    def __getitem__(self, idx):
        uid = self.valid_sample_ids[idx]
        c_idx = self.coarse_id_map[uid]

        return {
            'id': uid,
            'c_text': self.coarse_data['text_features'][c_idx],
            'c_image': self.coarse_data['image_features'][c_idx],
            'emo_text': self.emo_map[uid],
            'input_ids': self.tokenized_data[uid]['input_ids'],
            'attn_mask': self.tokenized_data[uid]['attn_mask'],
            'token_type_ids': self.tokenized_data[uid]['token_type_ids'],
            'label': self.coarse_data['labels'][c_idx].long()
        }

    def get_label_distribution(self):
        """Return class distribution [neg, pos]."""
        from collections import Counter
        labels = [int(self.coarse_data['labels'][self.coarse_id_map[uid]])
                 for uid in self.valid_sample_ids]
        c = Counter(labels)
        return [c.get(0, 0), c.get(1, 0)]


# ============ Collate Function ============

class KEMHACollate:
    """Collate function for batching."""
    def __init__(self, tokenizer_path=None):
        pass

    def __call__(self, batch):
        return {
            'id': [item['id'] for item in batch],
            'c_text': torch.stack([item['c_text'] for item in batch]),
            'c_image': torch.stack([item['c_image'] for item in batch]),
            'emo_text': torch.stack([item['emo_text'] for item in batch]),
            'label': torch.stack([item['label'] for item in batch]),
            'input_ids': torch.stack([item['input_ids'] for item in batch]),
            'attn_mask': torch.stack([item['attn_mask'] for item in batch]),
            'token_type_ids': torch.stack([item['token_type_ids'] for item in batch]),
        }


# ============ DataLoader Factory ============

def create_dataloader(config, mode='train', tokenizer=None):
    """Create dataloader for specified mode.

    Args:
        config: Configuration object
        mode: 'train', 'val', or 'test'
        tokenizer: Optional tokenizer (will load if not provided)

    Returns:
        DataLoader
    """
    dataset = KEMHADataset(config, mode=mode, tokenizer=tokenizer)
    bs = getattr(config, 'batch_size', 32)
    nw = getattr(config, 'num_workers', 4)

    loader = DataLoader(
        dataset=dataset,
        batch_size=bs,
        shuffle=(mode == 'train'),
        num_workers=nw,
        collate_fn=KEMHACollate(config.bert_model_path),
        pin_memory=True
    )
    return loader


def create_all_dataloaders(config):
    """Create train/val/test dataloaders."""
    train_loader = create_dataloader(config, mode='train')
    val_loader = create_dataloader(config, mode='val')
    test_loader = create_dataloader(config, mode='test')
    return train_loader, val_loader, test_loader