import pandas as pd
import os
from tqdm import tqdm
import torch

# ==========================================
# 1. 导入你在 encoder_fine_gs.py 中定义的类
# ==========================================
# 确保 encoder_fine_gs.py 在同一目录下
try:
    from encoder_fine_gs import FullDatasetPipeline
    # 同时也导入配置，保持一致
    from encoder_fine_gs import (
        ALI_API_KEY, BOCHA_API_KEY, 
        OUTPUT_CSV_PATH, Save_Top_K
    )
except ImportError:
    print("错误：找不到 encoder_fine_gs.py，请确保此脚本与原脚本在同一目录下。")
    exit()

# ================= 配置 =================
# 输入文件就是上一步生成的包含 failed 的文件

INPUT_FILE  = r"C:\code\KEMHA\data\processed\gossipcop\test_reasoning_top10_bocha.csv"

# 结果保存路径 (建议存个新文件，确认没问题后再覆盖)
OUTPUT_FILE = r"C:\code\KEMHA\data\processed\gossipcop\test_reasoning_refined.csv"
# 输出文件 (建议存个新名，防止覆盖原文件出错)


# ================= 辅助函数：重组证据 =================
def reconstruct_evidence(row, prefix="text_evidence", k=10):
    """
    将 CSV 中的 text_evidence_1...text_evidence_10 
    还原回 pipeline 需要的 [{'content': '...'}, ...] 格式
    """
    evidence_list = []
    for i in range(1, k + 1):
        col_name = f"{prefix}_{i}"
        # 检查列是否存在且内容有效
        if col_name in row and pd.notna(row[col_name]):
            content = str(row[col_name]).strip()
            if len(content) > 5: # 简单的长度过滤
                evidence_list.append({"content": content})
    return evidence_list

# ================= 主逻辑 =================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"未找到数据文件: {INPUT_FILE}")
        return

    print(f"正在读取数据: {INPUT_FILE} ...")
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig', on_bad_lines='skip')

    # 1. 筛选出需要重跑的行
    # 条件：reasoning_summary 为空，或者包含 "Reasoning failed"
    mask = (
        df['reasoning_summary'].isna() | 
        (df['reasoning_summary'] == "") | 
        df['reasoning_summary'].astype(str).str.contains("failed", case=False)
    )
    target_indices = df[mask].index

    print(f"总行数: {len(df)}")
    print(f"需要修复的行数: {len(target_indices)}")

    if len(target_indices) == 0:
        print("没有发现失败的行，无需处理。")
        return

    # 2. 初始化原有的 Pipeline 类
    # 注意：这会加载 LLM 和 CLIP (虽然我们这次不用CLIP，但类初始化时会加载)
    # 如果显存不够，请确保关闭了其他占用显存的程序
    print("正在初始化 Pipeline (加载模型)...")
    pipeline = FullDatasetPipeline(ALI_API_KEY, BOCHA_API_KEY)
    
    # 3. 循环处理失败的行
    print("开始重新推理...")
    success_count = 0
    
    for idx in tqdm(target_indices):
        row = df.loc[idx]
        
        # A. 准备输入数据
        news_text = str(row['post_text'])
        visual_tokens = str(row.get('visual_tokens', ''))
        
        # B. 重组证据列表 (利用已有的 Top-10)
        text_kg = reconstruct_evidence(row, "text_evidence", Save_Top_K)
        img_kg = reconstruct_evidence(row, "image_evidence", Save_Top_K)
        
        # C. 调用 Pipeline 中封装好的推理方法
        # 注意：这里直接复用你写好的 generate_reasoning 逻辑
        new_summary = pipeline.generate_reasoning(
            news_text=news_text,
            visual_tokens=visual_tokens,
            text_kg=text_kg,
            img_kg=img_kg
        )
        
        # D. 更新 DataFrame
        if "failed" not in new_summary:
            df.at[idx, 'reasoning_summary'] = new_summary
            success_count += 1
            
            # 每修复 10 条保存一次，防止白跑
            if success_count % 10 == 0:
                df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

    # 4. 最终保存
    print(f"修复完成！成功修复: {success_count}/{len(target_indices)}")
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
    print(f"结果已保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()