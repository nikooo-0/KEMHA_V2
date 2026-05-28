import argparse
from encoder_fine_wb_0326 import (
    Know_enhancePipeline,
    build_reasoning_csv_from_ids,
    ALI_API_KEY,
    BOCHA_API_KEY
)

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--ids_csv',
        default=r'C:\code\KEMHA\data\processed\weibo\weibo_val_ids.csv',
        help='如 weibo_val_ids.csv'
    )
    parser.add_argument(
        '--raw_data_root',
        default=r'C:\code\KEMHA\data\raw\weibo',
        help='weibo 原始数据根目录'
    )
    parser.add_argument(
        '--output_csv',
        default=r'C:\code\KEMHA\data\processed\weibo\val_reasoning.csv',
        help='输出 reasoning csv 路径'
    )
    parser.add_argument('--limit', type=int, default=None, help='仅调试前N条')
    parser.add_argument('--overwrite', action='store_true')

    args = parser.parse_args()

    print('开始初始化检索与推理流水线...')
    pipeline = Know_enhancePipeline(ALI_API_KEY, BOCHA_API_KEY)

    print(f'开始生成 reasoning csv，当前仅处理前 {args.limit} 条样本...')
    build_reasoning_csv_from_ids(
        ids_csv_path=args.ids_csv,
        raw_data_root=args.raw_data_root,
        output_csv_path=args.output_csv,
        pipeline=pipeline,
        limit=args.limit,
        overwrite=args.overwrite
    )
    

    print(f'完成，输出文件保存在: {args.output_csv}')


if __name__ == '__main__':
    main()