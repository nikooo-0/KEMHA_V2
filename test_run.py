"""Quick test to verify KEMHA_V2 code works."""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    print("=" * 60)
    print("Testing KEMHA_V2 Imports")
    print("=" * 60)

    # Test 1: Import config
    print("\n[Test 1] Importing config...")
    try:
        from config import get_config, GossipCopConfig, WeiboConfig
        print("  -> Config imports OK")
    except SyntaxError as e:
        print(f"  -> Config SYNTAX ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"  -> Config import failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 2: Create config
    print("\n[Test 2] Creating GossipCop config...")
    try:
        config = get_config('gossipcop')
        print(f"  -> Config created: {config.root_dir}")
        print(f"  -> Batch size: {config.batch_size}")
    except Exception as e:
        print(f"  -> Config FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 3: Test config device (needs torch)
    print("\n[Test 3] Checking device...")
    try:
        import torch
        print(f"  -> Device: {config.device}")
    except Exception as e:
        print(f"  -> Torch check FAILED: {e}")
        sys.exit(1)

    # Test 4: Test dataloader
    print("\n[Test 4] Testing dataloader...")
    try:
        from data.dataloaders import create_dataloader

        print("  -> Creating small train dataloader...")
        train_loader = create_dataloader(config, mode='train')
        print(f"  -> Train loader created: {len(train_loader.dataset)} samples")
    except Exception as e:
        print(f"  -> Dataloader FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 5: Test getting a batch
    print("\n[Test 5] Testing batch retrieval...")
    try:
        batch = next(iter(train_loader))
        print(f"  -> Got batch:")
        print(f"     - c_text shape: {batch['c_text'].shape}")
        print(f"     - c_image shape: {batch['c_image'].shape}")
        print(f"     - input_ids shape: {batch['input_ids'].shape}")
        print(f"     - label shape: {batch['label'].shape}")
    except Exception as e:
        print(f"  -> Batch retrieval FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 6: Create model
    print("\n[Test 6] Creating model...")
    try:
        from models.classifiers import get_model

        model = get_model('kemha', config)
        print(f"  -> Model created: {type(model).__name__}")
    except Exception as e:
        print(f"  -> Model creation FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 7: Forward pass
    print("\n[Test 7] Testing forward pass...")
    try:
        model.eval()
        with torch.no_grad():
            logits, gate_weights = model(batch)
        print(f"  -> Forward pass OK")
        print(f"     - logits shape: {logits.shape}")
        print(f"     - gate_weights: {gate_weights.shape}")
    except Exception as e:
        print(f"  -> Forward pass FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 8: Training components
    print("\n[Test 8] Testing training components...")
    try:
        from trainers import FocalLoss, set_seed, TENSOR_KEYS

        set_seed(42)
        criterion = FocalLoss()
        print(f"  -> Training components OK")
    except Exception as e:
        print(f"  -> Training components FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 9: Eval components
    print("\n[Test 9] Testing evaluation components...")
    try:
        from evaluators import evaluate_model

        print(f"  -> Eval components loaded OK")
    except Exception as e:
        print(f"  -> Eval components FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == '__main__':
    main()