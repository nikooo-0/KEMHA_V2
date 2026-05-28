"""Feature Extraction Utilities for KEMHA.

Feature extraction tools:
- CLIP features: Image and text embedding extraction
- Emotion features: Sentiment/emotion analysis
- Coarse features: Combined multimodal features
"""
import os
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


def load_clip_model(model_name="openai/clip-vit-base-patch32", device='cuda'):
    """Load CLIP model."""
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return model, processor


def extract_image_features(image_path, model, processor, device):
    """Extract CLIP image features."""
    try:
        image = Image.open(image_path).convert('RGB')
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        return features.cpu().numpy()
    except Exception as e:
        print(f"Error extracting image: {e}")
        return None


def extract_text_features(text, model, processor, device):
    """Extract CLIP text features."""
    try:
        inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
        return features.cpu().numpy()
    except Exception as e:
        print(f"Error extracting text: {e}")
        return None


def batch_extract_images(image_paths, model, processor, device, batch_size=32):
    """Batch extract image features."""
    all_features = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                images.append(img)
            except:
                images.append(Image.new('RGB', (224, 224)))

        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        all_features.append(features.cpu())

    return torch.cat(all_features, dim=0).numpy()


def batch_extract_texts(texts, model, processor, device, batch_size=32):
    """Batch extract text features."""
    all_features = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = processor(text=batch_texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            features = model.get_text_features(**inputs)
        all_features.append(features.cpu())

    return torch.cat(all_features, dim=0).numpy()


# ============ Emotion Features ============

def load_demographics(emotion_resource_path):
    """Load emotion lexicon/resources."""
    # Placeholder for emotion resource loading
    # Actual implementation depends on emotion tool used
    return {}


def extract_emotion_features(text, emotion_resources):
    """Extract emotion features from text."""
    # Simplified version - actual depends on emotion tool
    # Returns fixed-dim vector of emotion scores
    return np.zeros(55)  # Placeholder


# ============ Coarse Features ============

def combine_coarse_features(text_features, image_features, emotion_features):
    """Combine all coarse features."""
    combined = np.concatenate([
        text_features,
        image_features,
        emotion_features
    ])
    return combined


# ============ Fine Features ============

def extract_berttokenized(text, tokenizer, max_length=512):
    """Tokenize text for BERT."""
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'
    )
    return encoded