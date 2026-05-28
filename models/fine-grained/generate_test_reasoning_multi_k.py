import pandas as pd
from tqdm import tqdm
import os
import argparse

# 导入你原有的流水线类和 API KEY
from encoder_fine_gs import FullDatasetPipeline, ALI_API_KEY

# ================= 配置区域 =================
# 【重要】请将这里的路径修改为你测试集 (test) 的 top10 CSV 路径
TEST_CSV_PATH = r"C:\code\KEMHA\data\processed\gossipcop\test_reasoning_top10.csv"
# ============================================

def generate_multi_k():
    print("Initializing pipeline (Loading local LLM)...")
    pipeline = FullDatasetPipeline(ALI_API_KEY)
    
    if not os.path.exists(TEST_CSV_PATH):
        print(f"[Error] 找不到测试集文件: {TEST_CSV_PATH}")
        return

    try:
        df = pd.read_csv(TEST_CSV_PATH, encoding='utf-8-sig')
    except Exception as e:
        df = pd.read_csv(TEST_CSV_PATH, encoding='latin1')

    # 主实验是 K=3 (reasoning_summary)，补充生成 1, 5, 7, 10
    k_values = [1, 5, 7, 10] 

    for k in k_values:
        col_name = f"reasoning_summary_k{k}"
        
        # 支持断点续传
        if col_name in df.columns and df[col_name].notna().all():
            print(f"K={k} already fully generated. Skipping...")
            continue
            
        print(f"\n========== Generating reasoning for K={k} ==========")
        if col_name not in df.columns:
            df[col_name] = None
            
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"K={k}"):
            if pd.notna(row.get(col_name)): 
                continue

            # 提取前 K 条文本和图像证据
            text_kg = []
            img_kg = []
            for i in range(k):
                t_key = f'text_evidence_{i+1}'
                i_key = f'image_evidence_{i+1}'
                
                if t_key in row and pd.notna(row[t_key]) and str(row[t_key]).strip():
                    text_kg.append({'content': str(row[t_key])})
                if i_key in row and pd.notna(row[i_key]) and str(row[i_key]).strip():
                    img_kg.append({'content': str(row[i_key])})
            
            # 调用大模型生成摘要
            summary = pipeline.generate_reasoning(
                news_text=str(row['post_text']),
                visual_tokens=str(row.get('visual_tokens', '')),
                text_kg=text_kg,
                img_kg=img_kg
            )
            df.at[idx, col_name] = summary
            
            # 每 20 条保存一次，防止意外中断
            if (idx + 1) % 20 == 0:
                df.to_csv(TEST_CSV_PATH, index=False, encoding='utf-8-sig')

        # 完成当前 K 值后统一保存
        df.to_csv(TEST_CSV_PATH, index=False, encoding='utf-8-sig')
        print(f"Finished K={k}. Saved to CSV.")

if __name__ == "__main__":
    generate_multi_k()