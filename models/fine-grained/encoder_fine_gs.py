
import os
import json
import base64
import time
import random
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForCausalLM, CLIPProcessor, CLIPModel
import csv
import tldextract
# from concurrent.futures import ThreadPoolExecutor
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from duckduckgo_search import DDGS

# ================= 配置区域 (Configuration) =================
# [API Keys]
ALI_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "sk-your-api-key") 
# BOCHA_API_KEY = os.environ.get("BOCHA_API_KEY", "sk-your-bocha-key")
# serper_api_key  = '4f6c8b678a75461105945957e22d51ba9c8801ca'

# [路径设置]
# CSV 输入路径 (GossipCop 训练集)
INPUT_CSV_PATH = r"C:\code\KEMHA\data\processed\gossipcop\train.csv" 
# 图片根目录
IMG_ROOT_DIR = r"C:\code\KEMHA\data\processed\gossipcop"

# 结果输出路径 (保存 Top-10 证据)
OUTPUT_CSV_PATH = r"C:\code\KEMHA\data\processed\gossipcop\train_reasoning_top10.csv"

# 模型路径
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32" 
LOCAL_LLM_PATH = r"C:\code\KEMHA\utils\offline_models\Qwen2.5-3B-Instruct"
RANK_DB_PATH = r"C:\code\KEMHA\utils\top-1m.csv"

# [关键超参数]
Initial_Fetch_K = 15    # Bocha 搜索返回数量
Save_Top_K = 10         # 离线保存的知识数量
Reasoning_Top_K = 3     # 实际送入 LLM 进行推理的数量
Credibility_Threshold = 0.3 

# ----------------------------------------------------------------
# 模块 1: 域名可信度评估 (保持不变)
# ----------------------------------------------------------------
class DomainCredibilityRanker:
    def __init__(self, db_path):
        self.rank_dict = {}
        self.loaded = False
        # 针对 GossipCop 增加娱乐/新闻类白名单
        self.backup_whitelist = {
            'reuters.com', 'apnews.com', 'bbc.com', 'cnn.com', 'npr.org',
            'nytimes.com', 'washingtonpost.com', 'theguardian.com', 'snopes.com',
            'factcheck.org', 'politifact.com', 'afp.com', 'people.com', 
            'usmagazine.com', 'eonline.com', 'tmz.com', 'variety.com'
        }
        if os.path.exists(db_path):
            try:
                with open(db_path, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        try:
                            rank = int(row[0])      
                            domain = row[2].strip() 
                            self.rank_dict[domain] = rank
                        except ValueError: continue 
                self.loaded = True
            except: pass

    def get_credibility_score(self, url):
        if not url: return 0.5 
        extracted = tldextract.extract(url)
        domain = f"{extracted.domain}.{extracted.suffix}"
        
        if "wikipedia.org" in domain:
            return 1.0

        rank = float('inf')
        if self.loaded: rank = self.rank_dict.get(domain, float('inf'))
        else: 
            if domain in self.backup_whitelist: rank = 1
        
        if rank <= 50000: return 1.0       
        elif rank <= 200000: return 0.7    
        elif rank <= 1000000: return 0.3   
        else: return 0.1               

# ----------------------------------------------------------------
# 模块 2: Bocha 检索器 (替换了原有的 GossipSimpleRetriever)
# ----------------------------------------------------------------
# ----------------------------------------------------------------
# 模块 2: 混合检索器 (DuckDuckGo + Wikipedia)
# ----------------------------------------------------------------
# class BochaWebSearchRetriever:
#     def __init__(self, api_key):
#         self.api_key = api_key
#         self.url = "https://api.bochaai.com/v1/web-search"

#     def search_news(self, query):
#         """
#         使用 Bocha API 进行联网检索
#         """
#         headers = {
#             "Authorization": f"Bearer {self.api_key}",
#             "Content-Type": "application/json"
#         }
        
#         payload = {
#             "query": query,
#             "freshness": "noLimit", # 不限制时间，尽可能找全
#             "summary": True,        # 需要摘要
#             "count": Initial_Fetch_K
#         }

#         results = []
#         try:
#             response = requests.post(self.url, headers=headers, json=payload, timeout=10)
            
#             if response.status_code == 200:
#                 data = response.json()
#                 # Bocha 返回结构通常在 data['data']['webPages']['value'] 中
#                 # 注意：具体结构需根据 Bocha 实际返回调整，这里按标准结构处理
#                 if 'data' in data and 'webPages' in data['data']:
#                     items = data['data']['webPages'].get('value', [])
#                     for item in items:
#                         # 格式化为 Pipeline 需要的统一结构
#                         title = item.get('name', '')
#                         snippet = item.get('snippet', '') or item.get('summary', '')
#                         url = item.get('url', '')
                        
#                         results.append({
#                             "name": title,
#                             "summary": snippet,
#                             "url": url,
#                             "site_name": item.get('siteName', 'BochaSource'),
#                             # 拼接全文本用于后续 CLIP 相似度计算
#                             "full_text": f"{title}: {snippet}"
#                         })
#             else:
#                 print(f"    [Bocha API Error] Status: {response.status_code}, Msg: {response.text}")
                
#         except Exception as e:
#             print(f"    [Bocha Request Failed] {e}")

#         return results

# class SerperRetriever:
#     def __init__(self, api_key):
#         self.api_key = api_key
#         self.url = "https://google.serper.dev/search"

#     def search_news(self, query):
#         payload = json.dumps({
#             "q": query,
#             "num": 10,  # 只需要 Top 10，多了浪费
#             "gl": "us", # 【关键】强制地理位置为美国，确保拿到英文一手八卦
#             "hl": "en"  # 【关键】强制语言为英语
#         })
#         headers = {
#             'X-API-KEY': self.api_key,
#             'Content-Type': 'application/json'
#         }

#         results = []
#         try:
#             response = requests.request("POST", self.url, headers=headers, data=payload, timeout=5)
#             data = response.json()
#             candidates = []
#             # Serper 的结果通常在 'organic' 字段里
#             if 'organic' in data:candidates.extend(data['organic'])
#             if 'news' in data: candidates.extend(data['news'])
#             for item in candidates:
#                     title = item.get('title', '')
#                     snippet = item.get('snippet', '')
#                     link = item.get('link', '')
                    
#                     results.append({
#                         "name": title,
#                         "summary": snippet,
#                         "url": link,
#                         "site_name": item.get('source', 'GoogleSource'), # Serper 有时会返回 source
#                         "full_text": f"{title}: {snippet}"
#                     })
#         except Exception as e:
#             print(f"    [Serper Error] {e}")

#         return results

class DuckDuckGoRetriever:
    def __init__(self, max_results=10):
        self.max_results = max_results
        # 注意：DDG 在国内需要系统代理。如果是在服务器运行，请确保 export https_proxy
        
    def search_news(self, query):
        results = []
        try:
            # 实例化 DDGS。
            # 技巧：DDG 免费接口有并发限制。
            # 为了“速度”且不崩，我们在发起请求前做一个极短的随机 sleep (0.1s-0.5s)
            # 这比遇到 429 错误重试要快得多。
            time.sleep(random.uniform(0.1, 0.5))
            
            with DDGS() as ddgs:
                # 使用 text() 接口通常比 news() 更快更稳定，且覆盖面更广
                # region='us-en' 对应你之前的 gl='us', hl='en'
                ddg_results = ddgs.text(
                    keywords=query,
                    region='us-en',
                    safesearch='off',
                    timelimit=None, # 不限制时间以获取更多结果
                    max_results=self.max_results
                )
                
                for item in ddg_results:
                    title = item.get('title', '')
                    snippet = item.get('body', '') # DDG 返回的是 body
                    link = item.get('href', '')
                    
                    results.append({
                        "name": title,
                        "summary": snippet,
                        "url": link,
                        "site_name": "DuckDuckGo", 
                        "full_text": f"{title}: {snippet}"
                    })
                    
        except Exception as e:
            # DDG 可能会偶尔超时，打印错误但不中断流程
            print(f"    [DDG Error] {e}")

        return results
# ----------------------------------------------------------------
# 核心流水线 (无缓存版)
# ----------------------------------------------------------------
class FullDatasetPipeline(nn.Module):
    def __init__(self, ali_api_key):
        super().__init__()
        self.gpu_lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # API 初始化
        self.client = OpenAI(api_key=ali_api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.text_model = "qwen-plus" 
        self.vlm_model = "qwen-vl-max"
        
        # CLIP 初始化
        print(f"    [Init] Loading CLIP ({CLIP_MODEL_NAME})...")
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        # self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device)
        self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to("cpu") 
        self.clip_model.eval()
        

        # RAG & Ranker 初始化 (使用简化版检索器)
        # self.retriever = BochaWebSearchRetriever(BOCHA_API_KEY)
        # self.retriever = SerperRetriever(serper_api_key)
        self.retriever = DuckDuckGoRetriever(max_results=Initial_Fetch_K)
        self.cred_ranker = DomainCredibilityRanker(RANK_DB_PATH)

        # Local LLM 初始化
        print("    [Init] Loading Local Reasoning Model...")
        self.local_tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM_PATH, trust_remote_code=True)
        self.local_llm = AutoModelForCausalLM.from_pretrained(
            LOCAL_LLM_PATH, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        )
        self.local_llm.eval()

    def _local_inference(self, prompt, system_prompt="You are a helpful assistant."):
        # 1. 构建 Prompt
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        text = self.local_tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )

        # 2. Tokenize
        model_inputs = self.local_tokenizer([text], return_tensors="pt").to(self.device)
        
        # 3. 生成 (加锁，防止多线程同时占用 GPU 导致显存爆炸)
        with self.gpu_lock:
            with torch.no_grad():
                generated_ids = self.local_llm.generate(
                    model_inputs.input_ids, 
                    max_new_tokens=512, 
                    temperature=0.3, 
                    top_p=0.9
                )
        
        # 4. 解码
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.local_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return response
    def _encode_text_clip(self, text_list):
        if not text_list: return None
        if isinstance(text_list, str): text_list = [text_list]

        inputs = self.processor(text=text_list, return_tensors="pt", padding=True, truncation=True, max_length=77) # 默认在 CPU
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)
            return text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        
        # # 加锁保护 CLIP 运算
        # with self.gpu_lock:
        #     inputs = self.processor(text=text_list, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        #     with torch.no_grad():
        #         text_features = self.clip_model.get_text_features(**inputs)
        #         return text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    def _encode_image_base64(self, image_path):
        if not os.path.exists(image_path): return None
        with open(image_path, "rb") as f: return base64.b64encode(f.read()).decode('utf-8')
    # --- 逻辑 1: 生成 Query (带缓存逻辑) ---
    def get_text_components(self, content):
        
        parse_prompt = f"""
        【Role】
        You are an entertainment news fact-checker verification expert. You excel at extracting key information from news text to build effective search queries.
        
        【Core Task】
        Analyze the provided entertainment news text to extract core claims and generate a sequence of search queries for a RAG system. The goal is to verify the authenticity of the gossip.
        
        【Extraction Guidelines】
        1. Extract News Elements:
           - Who: Identify celebrities (including nicknames like "J-Lo"), partners, and official reps (e.g., "reps for...", "manager").
           - What :Extract the specific gossip claim (e.g., "secretly married," "caught cheating," "baby bump"). *Ignore sensation words like "Shocking," "Explosive."*
           - Context:Identify specific events (e.g., "Met Gala," "Oscars") or timeframes referenced.
           - *Source Attribution: Note if the text cites an "anonymous insider," "source," or an official statement.
        2. Capture central claims and controversies.
        3. Designed to verify the *veracity* of the news.
        
        【Output Format】
        1.`topice`: Summarize the core claim/topic here "
        2.'search_query_Sequence':Output 5-8 keywords (contain News Elements better )

        【Example Input】
        Text: "Sources say Brad Pitt is furious with Angelina Jolie moving the kids to London during the holidays."
        
        【Expected JSON Output】
        {{
            "topic": " Brad Pitt being angry at Angelina Jolie for moving their children to London",
            "search_query": "Brad_Pitt Angelina_Jolie children London move custody dispute holidays "
        }}

        Now, process this text: "{content}"
        """
        try:
            t_resp = self.client.chat.completions.create(
                model=self.text_model,
                messages=[{"role": "user", "content": parse_prompt}],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            res = json.loads(t_resp.choices[0].message.content.strip())
            query = res.get("search_query", content)
            topic = res.get("topic", content[:20])
            
            # 暂时先不存 knowledge，只存解析结果
            # Knowledge 会在 RAG 步骤存
            return query, topic
        except:
            return content, content

    # --- 逻辑 2: 视觉提取 (带缓存逻辑) ---
    def get_visual_components(self, image_path, b64_img, topic_guidance):
        
        # 2. API 调用
        desc_prompt = f"""
        You are a multimodal fake news forensics expert.
        
        【Context】
        The news claims: "{topic_guidance}"

        【Task】
        Examine the image. Do NOT generate a generic caption.
        Extract objective "Visual Tokens" that can **verify or debunk** the news claim.
        
        Focus on details that might reveal "False Connection" or "False Context":
        1. Who: Famous faces,Person count, uniforms, badges, logos, specific public figures.
        2. Where/When: Landmarks, street signs, weather/season, vegetation,Background context (e.g., "Red_carpet", "Airport", "Selfie", "Movie_scene").
        3. What:Clothing,Physical traits(e.g., "Pregnant", "Holding_hands", "Injured"),Visible text (OCR) on banners/signs, specific actions(wedding).

        【Input】
        **Theme**: "Jennifer Aniston rumored to be secretly married."
**Image shows**: Jennifer Aniston and Justin Theroux on a street, no rings visible.
        【Output】
Jennifer_Aniston Justin_Theroux Street_shot Casual_wear No_wedding_ring Walking Day_time
        """
        try:
            v_resp = self.client.chat.completions.create(
                model=self.vlm_model,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    {"type": "text", "text": desc_prompt}
                ]}]
            )
            vis_tokens = v_resp.choices[0].message.content.strip().replace("\n", " ")
            return vis_tokens
        except: 
            return ""

    # --- 逻辑 3: RAG 核心与缓存 ---
    # --- Step 3: Retrieval & Filtering (直接搜索，不查缓存) ---
    # 【修正】：移除 source_tag 参数，只保留 query
    def retrieve_and_filter(self, query):
        # 1. Search (DDG Only)
        raw_items = self.retriever.search_news(query)
        if not raw_items: return []

        # 2. Similarity Ranking
        q_vec = self._encode_text_clip(query)
        docs_text = [item['full_text'][:250] for item in raw_items]
        d_vecs = self._encode_text_clip(docs_text)
        sims = torch.matmul(q_vec, d_vecs.transpose(0, 1)).squeeze()
        if d_vecs.shape[0] == 1: sims = torch.tensor([sims.item()]).to(self.device)
        
        for i, item in enumerate(raw_items):
            item['sim_score'] = sims[i].item()
        
        # Sort by Similarity
        raw_items.sort(key=lambda x: x['sim_score'], reverse=True)
        
        # 3. Credibility Filtering & Top-K Selection
        final_list = []
        seen = set()
        
        for item in raw_items:
            if len(final_list) >= Save_Top_K: break
            
            cred = self.cred_ranker.get_credibility_score(item['url'])
            item['cred_score'] = cred
            
            if cred >= Credibility_Threshold:
                if item['url'] not in seen:
                    final_list.append({
                        "content": item['full_text'],
                        "sim_score": item['sim_score'],
                        "cred_score": cred
                    })
                    seen.add(item['url'])
            
        return final_list

    # --- 逻辑 4: 推理生成 ---
    def generate_reasoning(self, news_text, visual_tokens, text_kg, img_kg):
        
        def format_evidence(items):
            if not items: return "No relevant search results."
            limit = min(len(items), Reasoning_Top_K)
            return "\n".join([
                f"- [Ev-{i+1}] {item['content'][:150]}..." 
                for i, item in enumerate(items[:limit])
            ])

        text_str = format_evidence(text_kg)
        image_str = format_evidence(img_kg)
        prompt = f"""
        You are a Senior Entertainment Editor and Hoax Debunker. You determine the credibility of a news claim based on retrieved evidence and visual analysis.

        【News to Verify】
        Text: "{news_text}"
        Visual Elements: "{visual_tokens}"

        【External Evidence】
        Text Search Results:
        {text_str}
        
        Image Search Results (May contain noise):
        {image_str}

        【Reasoning Principles】
        Synthesize the inputs to produce a reasoning summary. Use the following logic hierarchy:
1.  **Source Credibility**: Do reliable outlets (e.g., People, E! News, BBC) confirm this? Or do the snippets only come from unverified blogs/forums?
2.  **Cross-Modal Check**: Does the image contradict the text? (e.g., "Photo is clearly from a movie set based on the description, not real life").
3.  **Absence of Proof**: In entertainment news, if a major event (death, divorce, birth) is claimed but no major outlet reports it, it is likely false.

        【Output Requirements】
        1. Combine news elements with valid evidence.
        2. Be objective.
        3. Keep it under 100 words (English).
        4.- **Focus**: Highlight contradictions between the sensational headline and the dry facts/visuals.
         """
        try:
            return self._local_inference(prompt).strip()
        except: return "Reasoning failed."
       

    # ================= Main Process Function =================
    def process_row(self, text, rel_img_path):
        # 1. Text Query
        text_query, topic = self.get_text_components(text)
        
        # 2. Text Evidence
        # 【修复点】单参数调用
        text_kg = self.retrieve_and_filter(text_query)

        # 3. Image
        visual_tokens = ""
        img_kg = []
        full_img_path = os.path.join(IMG_ROOT_DIR, rel_img_path).replace('\\', '/')
        
        if os.path.exists(full_img_path):
            b64 = self._encode_image_base64(full_img_path)
            visual_tokens = self.get_visual_components(full_img_path, b64, topic)
            
            hybrid_query = f"{topic} {visual_tokens}"
            # 【修复点】单参数调用
            img_kg = self.retrieve_and_filter(hybrid_query)
        
        # 4. Reasoning
        reasoning = self.generate_reasoning(text, visual_tokens, text_kg, img_kg)
        
        # 5. Output
        output_data = {
            "search_query": text_query,
            "visual_tokens": visual_tokens,
            "reasoning_summary": reasoning
        }
        
        # 填充 Top-10 文本证据
        for i in range(Save_Top_K):
            key = f"text_evidence_{i+1}"
            output_data[key] = text_kg[i]['content'] if i < len(text_kg) else ""
            
        # 填充 Top-10 图像证据
        for i in range(Save_Top_K):
            key = f"image_evidence_{i+1}"
            output_data[key] = img_kg[i]['content'] if i < len(img_kg) else ""
            
        return output_data

# ================= 运行主程序 =================
if __name__ == "__main__":
    print(f"Loading Dataset from {INPUT_CSV_PATH}...")
    MAX_WORKERS=8
    try:
        df = pd.read_csv(INPUT_CSV_PATH, encoding='utf-8-sig')
    except Exception as e:
        print(f"CSV Read Failed: {e}")
        exit()

    # 初始化 Pipeline
    pipeline = FullDatasetPipeline(ALI_API_KEY)
    
    # 断点检测
    processed_texts = set()
    write_header = True
    if os.path.exists(OUTPUT_CSV_PATH):
        try:
            existing_df = pd.read_csv(OUTPUT_CSV_PATH, encoding='utf-8-sig', on_bad_lines='skip')
            if 'post_text' in existing_df.columns:
                processed_texts = set(existing_df['post_text'].astype(str))
                write_header = False
                print(f"Resuming... {len(processed_texts)} items already processed.")
        except: pass
    
    # 准备表头
    evidence_columns = [f"text_evidence_{i+1}" for i in range(Save_Top_K)] + \
                       [f"image_evidence_{i+1}" for i in range(Save_Top_K)]
    fieldnames = list(df.columns) + ["search_query", "visual_tokens", "reasoning_summary"] + evidence_columns

    print(f"Starting Processing (Multi-threaded, Workers={MAX_WORKERS})...")

    # 定义多线程处理单元
    def process_single_item(row_tuple):
        index, row_data = row_tuple
        p_text = str(row_data['post_text'])
        
        # 跳过已处理
        if p_text in processed_texts: 
            return None

        try:
            out_data = pipeline.process_row(p_text, str(row_data['image_id(s)']))
            full_result = row_data.to_dict()
            full_result.update(out_data)
            return full_result
        except Exception as e:
            print(f"[Error] Idx {index}: {e}")
            return None

    # 打开文件并启动线程池
    with open(OUTPUT_CSV_PATH, mode='a', newline='', encoding='utf-8-sig') as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        if write_header: writer.writeheader()

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交任务
            future_to_idx = {
                executor.submit(process_single_item, (idx, row)): idx 
                for idx, row in df.iterrows()
                if str(row['post_text']) not in processed_texts # 提交前再次过滤，节省资源
            }
            
            counter = 0
            
            # 使用 tqdm 追踪进度
            for future in tqdm(as_completed(future_to_idx), total=len(future_to_idx), desc="Processing"):
                result = future.result()
                if result:
                    writer.writerow(result)
                    counter += 1
                    
                    # 【关键修改】每写入 5 条数据强制刷新一次硬盘
                    # 这样你打开文件就能看到数据增加了，又不会太影响性能
                    if counter % 5 == 0:
                        f_out.flush()
        print("\nProcessing Complete.")