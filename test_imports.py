"""Import test for KEMHA_V2 - verifies all modules can be imported."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

passed = []
failed = []

# Test imports - each in separate try block
test_cases = [
    ("config", "from config import get_config, GossipCopConfig, WeiboConfig"),
    ("data.dataloaders", "from data.dataloaders import create_dataloader, KEMHADataset"),
    ("models.classifiers", "from models.classifiers import get_model, KEMHANet"),
    ("models.components", "from models.components import CoarseAlignment, KEMHAMoE"),
    ("trainers", "from trainers import set_seed, FocalLoss"),
    ("evaluators", "from evaluators import evaluate_model"),
    ("preprocessing", "from preprocessing import load_clip_model"),
    ("utils", "from utils import load_json_file"),
]

for name, stmt in test_cases:
    try:
        exec(stmt)
        passed.append(name)
    except Exception as e:
        failed.append((name, str(e)[:80]))

print("=" * 60)
print("IMPORT TEST RESULTS")
print("=" * 60)
print(f"\nPassed: {len(passed)}/{len(test_cases)}")
print(f"Failed: {len(failed)}/{len(test_cases)}")

if failed:
    print("\nFailed imports:")
    for name, err in failed:
        print(f"  - {name}: {err}")

if passed:
    print("\nPassed:")
    for name in passed:
        print(f"  + {name}")