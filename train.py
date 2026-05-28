"""Training launcher for KEMHA V2."""
import sys
import os

# Add project root to path (this file's directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    print("=" * 60)
    print("KEMHA V2 Training Launcher")
    print("=" * 60)

    # Import here to catch errors early
    from config import get_config
    from trainers import train_gossipcop, train_weibo

    # Default to gossipcop
    dataset = 'gossipcop'

    # Allow command line args
    if len(sys.argv) > 1:
        dataset = sys.argv[1].lower()
    else:
        # Prompt user
        print("\n选择数据集:")
        print("  [1] GossipCop (英文)")
        print("  [2] Weibo (中文)")
        choice = input("\n请输入选择 (1/2) [默认1]: ").strip()
        if choice == '2':
            dataset = 'weibo'

    print(f"\n选择的数据集: {dataset}")

    # Get config
    config = get_config(dataset)

    # Print config info
    print(f"  数据路径: {config.root_dir}")
    print(f"  批次大小: {config.batch_size}")
    print(f"  学习率: {config.learning_rate}")
    print(f"  Epochs: {config.num_epochs}")

    confirm = input("\n确认开始训练? (y/n) [y]: ").strip()
    if confirm.lower() == 'n':
        print("已取消")
        return

    # Start training
    print("\n开始训练...\n")

    if dataset == 'gossipcop':
        train_gossipcop(config)
    else:
        train_weibo(config)


if __name__ == '__main__':
    main()