import os
import json
import base64
import re
# from readline import parse_and_bind
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from openai import OpenAI
from transformers import AutoTokenizer, AutoModel,AutoModelForCausalLM,BitsAndBytesConfig
from gensim.models import KeyedVectors
import csv
import tldextract  # 【新增】用于解析URL主域名


# ================= 配置区域 =================
# 【请务必修改】API Keys
ALI_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "sk-your-api-key") 
BOCHA_API_KEY = os.environ.get("BOCHA_API_KEY", "sk-your-bocha-key") 

# 【请务必修改】路径
ROOT_DIR = r"C:\code\KEMHA\data\raw\weibo"
# WIKI_VEC_PATH = r"C:\code\KEMHA\utils\offline_models\zhwiki_20180420_300d.txt" 
LOCAL_CLIP_PATH = r"C:\code\KEMHA\utils\offline_models\chinese_clip"

# 超参数配置
KG_RAW_DIM = 300
CLIP_DIM = 512

TOP_K_KNOWLEDGE = 5  #  保留Top-5知识

# 检索与筛选参数
RETRIEVE_TOP_N = 10         # 初始召回池大小
SIM_THRESHOLD = 0.25        # 相关性阈值 x
CRED_THRESHOLD = 0.3        # 可信度阈值 y
MAX_FINAL_EVIDENCE = 3      # 最终保留条数 M

# 兼容旧变量名
Initial_Top_K = RETRIEVE_TOP_N
Credibility_Threshold = CRED_THRESHOLD
Final_Top_K = MAX_FINAL_EVIDENCE

RANK_DB_PATH = r"C:\code\KEMHA\utils\top-1m.csv"
# ----------------------------------------------------------------
# 模块 1: 可信度评估器 (基于域名/排名) [对应技术文档: 可信度评估]
# ----------------------------------------------------------------
# ----------------------------------------------------------------
# 模块 1: 基于数据库的可信度评估器 (Domain Database Ranker)
# ----------------------------------------------------------------
class DomainCredibilityRanker:
    def __init__(self, db_path):
        self.rank_dict = {}
        self.loaded = False

        # 【修改点1】无论文件存不存在，先定义兜底白名单，防止 AttributeError
        self.backup_whitelist = {
            'xinhuanet.com', 'people.com.cn', 'cctv.com', 'qq.com', 'sina.com.cn',
            'reuters.com', 'bbc.com', 'nytimes.com', 'gov.cn'
        }
        # 尝试加载 CSV 数据库
        if os.path.exists(db_path):
            print(f"    [Init] 正在加载域名排名数据库: {db_path} ...")
            try:
                with open(db_path, 'r', encoding='utf-8') as f:
                    # Tranco/Alexa CSV 格式通常是: 排名,域名 (e.g., "1,google.com")
                    reader = csv.reader(f)
                    next(reader, None)
                    for row in reader:
                        try:
                                # 【修改点2】根据截图：第1列是排名(Index 0)，第3列是域名(Index 2)
                                rank = int(row[0])      # Column A: GlobalRank
                                domain = row[2].strip() # Column C: Domain
                                self.rank_dict[domain] = rank
                        except ValueError:
                                continue # 如果遇到非数字的排名，跳过
                self.loaded = True
                print(f"    [Init] 数据库加载完成，包含 {len(self.rank_dict)} 条数据")
            except Exception as e:
                print(f"    [Init Warning] 数据库加载失败: {e}")
        else:
            print(f"    [Init Warning] 未找到数据库文件 {db_path}，将使用内置简易列表兜底。")
            # 兜底数据 (防止代码运行报错，实际使用请务必下载csv)
            self.backup_whitelist = {
                'xinhuanet.com', 'people.com.cn', 'cctv.com', 'qq.com', 'sina.com.cn',
                'reuters.com', 'bbc.com', 'nytimes.com', 'gov.cn'
            }

    def get_credibility_score(self, url):
        """
        根据域名排名返回可信度分数 (0.1 ~ 1.0)
        逻辑依据：Method 6 图表
        """
        if not url: return 0.5 # 无URL，给予中等置信度或直接丢弃
        
        # 1. 提取主域名 (e.g., news.sina.com.cn -> sina.com.cn)
        extracted = tldextract.extract(url)
        domain = f"{extracted.domain}.{extracted.suffix}"
        
        # 2. 获取排名
        rank = float('inf')
        
        if self.loaded:
            # 查库
            rank = self.rank_dict.get(domain, float('inf'))
        else:
            # 兜底逻辑
            if domain in self.backup_whitelist: rank = 1
        
        # 3. 排名映射分数 (严格按照文档/图片逻辑)
        # Rank < 50k -> +1.0 (Top Authority)
        if rank <= 50000:
            return 1.0
        # Rank < 200k -> +0.7 (High Credibility)
        elif rank <= 200000:
            return 0.7
        # Rank < 1M -> +0.3 (Medium/Low Credibility)
        elif rank <= 1000000:
            return 0.3
        # No Rank / Low Rank -> +0.1 (Unknown/Risk)
        else:
            return 0.1
  
# ----------------------------------------------------------------
# 模块 : RAG 检索器 (Bocha AI)
# ----------------------------------------------------------------
class RAGRetriever:
    def __init__(self, api_key):
        self.api_key = api_key
        self.url = "https://api.bochaai.com/v1/web-search"

    def search_news(self, query, count=RETRIEVE_TOP_N):
        """
        通用检索函数
        """
        if not self.api_key:
            return []

        payload = json.dumps({
            "query": query,
            "freshness": "noLimit",
            "summary": True,
            "count": count
        })
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }

        try:
            response = requests.post(self.url, headers=headers, data=payload, timeout=10)
            data = response.json()
            results = []

            
            if 'data' in data and 'webPages' in data['data']:
                for item in data['data']['webPages']['value']:
                    entry = {
                        "name": item.get('name', '').strip(),
                        "summary": item.get('summary', '').strip(),
                        "url": item.get('url', ''),          # 获取 URL
                        "site_name": item.get('siteName', '') # 获取站点名称
                    }
                    # 拼接完整文本用于语义计算
                    entry["full_text"] = f"{entry['name']}：{entry['summary']}".replace('\n', ' ')
                    results.append(entry)
                
            return results
        except Exception as e:
            print(f"    [RAG Error] Bocha 请求失败: {e}")
            return []

# ----------------------------------------------------------------
# 核心流水线
# ----------------------------------------------------------------
class Know_enhancePipeline(nn.Module):
    def __init__(self, ali_api_key, bocha_api_key):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.client = OpenAI(api_key=ali_api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.vlm_model = "qwen-vl-max"
        self.text_model = "qwen-plus"
        
        print("    [Init] Loading CLIP...")
        self.tokenizer = AutoTokenizer.from_pretrained(LOCAL_CLIP_PATH)
        self.clip_encoder = AutoModel.from_pretrained(LOCAL_CLIP_PATH, use_safetensors=False).to(self.device)
        self.clip_encoder.eval()
        
        # self.kg_loader = KGEmbeddingLoader(WIKI_VEC_PATH, KG_RAW_DIM, CLIP_DIM).to(self.device)
        self.rag_retriever = RAGRetriever(bocha_api_key)
        self.cred_ranker = DomainCredibilityRanker(RANK_DB_PATH)

        # 2. 【新增】加载本地轻量级模型 (仅用于 Step 3 推理)
        # 这里以 Qwen2.5-7B-Instruct 为例，如需 Llama-3-8B 只需替换 model_path
        print("    [Init] Loading Local Reasoning Model (Qwen2.5-3B)...")
        self.local_model_path = r"C:\code\KEMHA\utils\offline_models\Qwen2.5-3B-Instruct"
        
        self.local_tokenizer = AutoTokenizer.from_pretrained(self.local_model_path, trust_remote_code=True)
        self.local_llm = AutoModelForCausalLM.from_pretrained(
            self.local_model_path,
            device_map="auto",          # 自动多卡/单卡分配
            torch_dtype=torch.float16,  # 半精度加载，节省显存
            trust_remote_code=True
            # load_in_4bit=True        # 如果显存不够(8G-12G)，取消此行注释并安装 bitsandbytes
        )
        self.local_llm.eval()

    def _local_inference(self, prompt, system_prompt="You are a helpful assistant."):
        """
        专用：使用本地 Qwen2.5-7B 进行推理
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        # 应用对话模板
        text = self.local_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_inputs = self.local_tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.local_llm.generate(
                model_inputs.input_ids,
                max_new_tokens=512,  # 推理摘要一般不需要太长
                temperature=0.3,     # 低温度保证推理稳定性
                top_p=0.9
            )
        input_len = model_inputs.input_ids.shape[-1]
        
        # 仅提取生成的回复部分
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.local_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
    # ==========================================
    # Step (3): LLM 推理与增强 (Reasoning Summary)
    # 文档来源: 
    # ==========================================
    def generate_reasoning_summary(self, news_text, visual_tokens, text_knowledge, image_knowledge):
        print(f"      [Step 4] 正在进行本地推理 (Local 3B Model)...")
        # 1. 辅助函数：格式化证据，如果没有则标记为None
        def format_evidence(items):
            if not items: return "无相关检索结果"
            # 限制每条长度，防止撑爆小模型的上下文
            return "\n".join([
                f"- [证据{i+1}] (Sim:{item['sim_score']:.2f}): {item['content'][:100]}..." 
                for i, item in enumerate(items)
            ])

        text_str = format_evidence(text_knowledge)
        image_str = format_evidence(image_knowledge)

        # 3. 构建优化后的 Prompt
        reasoning_prompt = f"""
你是一名资深的新闻分析专家。请基于【外部检索证据】对【待核查新闻】进行深度逻辑分析，并生成一段连贯的推理摘要。

【待核查新闻】
文本:"{news_text}"
视觉要素: "{visual_tokens}"

【外部检索证据】
文本搜索结果:{text_str}
图片搜索结果(可能包含不相关的视觉噪声):{image_str}

【推理原则】
1.	区分“恶意造假”与“信息偏差"，不要因为细微的措辞差异就全盘否定。
2.	重点关注：事件是否真实存在？核心诉求是否一致？
3.推理摘要是结合原始文本、原始视觉要素和可靠的外部知识整合得到的，目的是为后续虚假检测任务作准备


【输出要求】
1.结合新闻核心要素,综合有效证据，不要输出多余的解释。
2.字数在100字以内
"""
        print(f"      [Step 4] 正在进行本地推理 (Local LLM)...")
        try:
            # System Prompt 设定为“客观中立”
            sys_p = "你是一个严谨、客观的事实核查助手，不进行过度推测。"
            fr = self._local_inference(reasoning_prompt, system_prompt=sys_p)
            return fr.strip()
        except Exception as e:
            print(f"    [Local Reasoning Error] {e}")
            return "推理生成失败"


    def _encode_text_clip(self, text_list):
        if not text_list: return None
        if isinstance(text_list, str): text_list = [text_list]
        inputs = self.tokenizer(text_list, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        with torch.no_grad():
            base = self.clip_encoder.text_model(**inputs)
            cls = base.last_hidden_state[:, 0, :]
            feats = self.clip_encoder.text_projection(cls)
            return feats / feats.norm(p=2, dim=-1, keepdim=True)

    def _encode_image_base64(self, image_path):
        if not os.path.exists(image_path): return None
        with open(image_path, "rb") as f: return base64.b64encode(f.read()).decode('utf-8')

    # ==========================================
    # Step 1: 提取与筛选
    # ==========================================
    
    def generate_search_query(self, content):

        # 2. LLM 提炼要素 & 生成搜索词
        parse_prompt =f"""
        【角色定义】
你是一个多模态信息提取专家，擅长从新闻文本中提取关键信息并构建有效的知识检索查询，，现在请你以Json格式输出两个任务的对应内容。
【核心任务1】
基于给定的新闻文本，构建一个用于RAG系统的搜索词序列，用空格分割查询词。该序列内容生成必须满足以下要求：
1.	提炼核心新闻要素：
基于新闻要素理论，涵盖以下类别的重要内容：①Who: 包括人物（Person）和组织结构（Organization）②What: 包括专有名词（如事件、产品、项目等的名称）和量化数据（如数字、百分比、金额等）。③To Whom: 目标群体实体，即新闻中提到的受影响或针对的群体。④Hot Events: 包括地理位置（Location/GPE）和时间/事件（Time/Event）。
2.	捕捉文本中心主张和核心争议点
3.	专门用于检索验证新闻真实性所需的外部知识
查询构建原则：
1.	避免单一新闻要素查询，采用“要素组合 ”方式
2.	重点覆盖范围包括核心事实验证、争议点深挖、上下文补充（构建事件完整性查询）
【核心任务2】
基于任务1提炼的新闻核心要素，输出以空格分隔的关键要素组合（3至5个），用于告诉图像分析模型“这张图应该关注什么”。
【示例输入】
文本："S公司宣称名为newer的新产品能将手机电池寿命延长10倍，预计下月上市" 
【期望输出】
{{
"search_query":S公司 newer 手机 电池寿命 延长10倍 上市
"topic: "S公司 newer 手机 电池寿命"
}}
现在，请处理以下新闻文本"{content}"

        """
        try:
            t_resp = self.client.chat.completions.create(
                model=self.text_model,
                messages=[{"role": "user", "content": parse_prompt}],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            raw_content = t_resp.choices[0].message.content.strip()
            result_json = json.loads(raw_content)
            query = result_json.get("search_query", content)
            topic = result_json.get("topic", content[:20])
            
            return query,topic
        except Exception as e:
            print(f"[Query Gen Error] {e}")
            fallback_query = str(text)[:80] if text else ""
            fallback_guidance = "query_generation_failed"
            return fallback_query, fallback_guidance
        
    def generate_guided_visual_tokens(self, base64_img, topic_guidance):
        desc_prompt = f"""
你是一名多模态虚假新闻取证专家。
【已知文本语境】新闻声称中的内容是：
“{topic_guidance}”

【任务】
请仔细检查图片，**不要生成通用的图片描述**。
请基于上述语境，提取图片中能够**验证或反驳**该新闻的“客观新闻要素”，并构建一组搜索关键词序列。

请重点关注以下可能揭示“错误关联(False Connection)”或“错误语境(False Context)”的细节：
1.Who: 包括人物（Person）和组织结构（Organization）
2.What: 包括专有名词（如事件、产品、项目等的名称）和量化数据（如数字、百分比、金额等）。
3.To Whom: 目标群体实体，即新闻中提到的受影响或针对的群体。
4.Hot Events: 包括地理位置（Location/GPE）和时间/事件（Time/Event）。

【输出要求】
仅输出以空格分隔的关键词序列（Visual Tokens）。
示例输出：法国警察制服 埃菲尔铁塔背景 红色横幅 OCR:CGT
"""
        try:
            v_resp = self.client.chat.completions.create(
                model=self.vlm_model,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}},
                    {"type": "text", "text": desc_prompt}
                ]}]
            )
            vis_tokens = v_resp.choices[0].message.content.strip()
            # 简单的清理，防止模型输出"关键词："等前缀
            vis_tokens = vis_tokens.replace("关键词：", "").replace("\n", " ")
            return vis_tokens
        except: 
            return ""  



    # [新] Step 2 & 3: 智能查询 + 动态验证
    # 替代了原来的 step2_3_routing_and_attention
    # ==========================================
    def step3_cognitive_reasoning(self, search_query, source_tag="General"):
        raw_items = self.rag_retriever.search_news(search_query, count=RETRIEVE_TOP_N)
        if not raw_items:
            print(f"      [{source_tag}] 未检索到结果。")
            return [], []

        print(f"\n      >>> 处理流程开始 (Source: {source_tag}) <<<")

        q_vec = self._encode_text_clip(search_query)
        docs_text = [item.get('full_text', '')[:200] for item in raw_items]
        d_vecs = self._encode_text_clip(docs_text)
        sims = torch.matmul(q_vec, d_vecs.transpose(0, 1)).squeeze()
        if d_vecs.shape[0] == 1:
            sims = torch.tensor([sims.item()]).to(self.device)

        for i, item in enumerate(raw_items):
            item['sim_score'] = float(sims[i].item())

        raw_items.sort(key=lambda x: x['sim_score'], reverse=True)
        top_candidates = raw_items[:RETRIEVE_TOP_N]

        if top_candidates:
            print(f"      [Step 1] 初始候选 Top-{len(top_candidates)} 完成 (Sim范围: {top_candidates[0]['sim_score']:.2f} ~ {top_candidates[-1]['sim_score']:.2f})")

        for rank, item in enumerate(top_candidates, start=1):
            cred_score = self.cred_ranker.get_credibility_score(item.get('url', ''))
            item['cred_score'] = float(cred_score)
            item['rank'] = rank
            item['passed_sim'] = item['sim_score'] >= SIM_THRESHOLD
            item['passed_cred'] = item['cred_score'] >= CRED_THRESHOLD

        sim_filtered = [item for item in top_candidates if item['passed_sim']]
        print(f"      [Step 2] 相似度过滤完成: {len(sim_filtered)}/{len(top_candidates)} 通过 (阈值: {SIM_THRESHOLD})")

        cred_filtered = [item for item in sim_filtered if item['passed_cred']]
        print(f"      [Step 3] 可信度过滤完成: {len(cred_filtered)}/{len(sim_filtered)} 通过 (阈值: {CRED_THRESHOLD})")

        unique_evidence = []
        seen_contents = []
        for item in sorted(cred_filtered, key=lambda x: x['sim_score'], reverse=True):
            current_text = item.get('full_text', '')
            if not current_text:
                continue
            is_duplicate = False
            for seen in seen_contents:
                if current_text in seen or seen in current_text or current_text[:30] == seen[:30]:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_evidence.append(item)
                seen_contents.append(current_text)
            else:
                print(f"         ⚠️ 发现重复/包含内容，跳过: {item.get('site_name', '')}")

        final_topm = sorted(unique_evidence, key=lambda x: x['sim_score'], reverse=True)[:MAX_FINAL_EVIDENCE]
        print(f"      [Step 4] 最终输出 Top-{len(final_topm)} 知识片段")

        raw_results = []
        for item in top_candidates:
            raw_results.append({
                "rank": item.get('rank'),
                "content": item.get('full_text', ''),
                "url": item.get('url', ''),
                "site_name": item.get('site_name', ''),
                "sim_score": float(item.get('sim_score', 0.0)),
                "cred_score": float(item.get('cred_score', 0.0)),
                "passed_sim": bool(item.get('passed_sim', False)),
                "passed_cred": bool(item.get('passed_cred', False))
            })

        final_results = []
        for item in final_topm:
            final_results.append({
                "content": item.get('full_text', ''),
                "sim_score": float(item.get('sim_score', 0.0)),
                "cred_score": float(item.get('cred_score', 0.0)),
                "url": item.get('url', ''),
                "site_name": item.get('site_name', '')
            })

        return raw_results, final_results


    # ==========================================
    # Main Forward
    # ==========================================
    def process_sample(self, text, image_path, label=None, sample_id=None):
        b64_img = self._encode_image_base64(image_path)

        print("\n" + "="*20 + " Step 1: 文本分析与要素提取 " + "="*20)
        text_query, topic_guidance = self.generate_search_query(text)
        if text_query is None:
            text_query = str(text)[:80] if text else ""
        if topic_guidance is None:
            topic_guidance = "query_generation_failed"
        print(f"    -> [文本Query] : {text_query}")
        print(f"    -> [图像引导Topic] : {topic_guidance}")

        print("\n" + "="*20 + " Step 2: 文本流 RAG " + "="*20)
        text_candidates_top10, text_knowledge_list = self.step3_cognitive_reasoning(text_query, source_tag="Text")

        image_candidates_top10 = []
        image_knowledge_list = []
        visual_tokens = ""
        hybrid_image_query = ""

        if b64_img:
            print("\n" + "="*20 + " Step 3: 视觉流 RAG (文本引导) " + "="*20)
            visual_tokens = self.generate_guided_visual_tokens(b64_img, topic_guidance)
            print(f"    -> [VLM视觉提取]: {visual_tokens}")
            if visual_tokens:
                hybrid_image_query = f"{topic_guidance} {visual_tokens}".strip()
                print(f"    -> [混合Query] : {hybrid_image_query}")
                image_candidates_top10, image_knowledge_list = self.step3_cognitive_reasoning(hybrid_image_query, source_tag="Image")
            else:
                print("    -> VLM 未提取到有效视觉特征，跳过图像RAG。")
        else:
            print("\n    [!] 无图片输入，跳过视觉流。")

        print("\n" + "="*20 + " Step 4: 最终逻辑推理 " + "="*20)
        final_summary = self.generate_reasoning_summary(
            news_text=text,
            visual_tokens=visual_tokens,
            text_knowledge=text_knowledge_list,
            image_knowledge=image_knowledge_list
        )

        return {
            "id": sample_id if sample_id is not None else "",
            "label": label if label is not None else "",
            "text": text,
            "visual_tokens": visual_tokens,
            "topic_guidance": topic_guidance,
            "text_query": text_query,
            "image_query": hybrid_image_query,
            "text_candidates_top10": text_candidates_top10,
            "image_candidates_top10": image_candidates_top10,
            "text_knowledge": text_knowledge_list,
            "image_knowledge": image_knowledge_list,
            "reasoning": final_summary
        }

    def forward(self, text, image_path):
        result = self.process_sample(text, image_path)
        return result["visual_tokens"], result["text_knowledge"], result["image_knowledge"], result["reasoning"]
         

# ================= 数据加载与测试 =================

def build_reasoning_csv_from_ids(ids_csv_path, raw_data_root, output_csv_path, pipeline=None, limit=None, overwrite=False):
    import pandas as pd
    from weibo_preprocess import WeiboRawDataset

    class MockConfig:
        def __init__(self, root):
            self.data_root = root

    ids_df = pd.read_csv(ids_csv_path, dtype=str)
    if limit is not None:
        ids_df = ids_df.head(limit)

    split_name = 'train'
    base = os.path.basename(ids_csv_path).lower()
    if 'val' in base:
        split_name = 'val'
    elif 'test' in base:
        split_name = 'test'

    raw_dataset = WeiboRawDataset(MockConfig(raw_data_root), split=split_name)
    raw_map = {str(s['id']): s for s in raw_dataset.samples}

    if pipeline is None:
        pipeline = Know_enhancePipeline(ALI_API_KEY, BOCHA_API_KEY)

    output_dir = os.path.dirname(output_csv_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    processed_ids = set()
    columns = None
    existing_rows = 0

    # 1) 处理 overwrite / 断点续跑
    if os.path.exists(output_csv_path):
        if overwrite:
            os.remove(output_csv_path)
            print(f"[Overwrite] 已删除旧文件，准备重新生成: {output_csv_path}")
        else:
            try:
                existing_df = pd.read_csv(output_csv_path, dtype=str)
                if 'id' in existing_df.columns:
                    processed_ids = set(existing_df['id'].astype(str).str.strip())
                columns = list(existing_df.columns)
                existing_rows = len(existing_df)
                print(f"[Resume] 检测到已有文件，已完成 {existing_rows} 条；将跳过已存在 id 并继续追加。")
            except Exception as e:
                print(f"[Resume Warning] 读取已有输出文件失败，将从头覆盖重建。原因: {e}")
                os.remove(output_csv_path)

    newly_written = 0
    failed_count = 0
    skipped_count = 0
    error_csv_path = output_csv_path.replace(".csv", "_errors.csv")

    total = len(ids_df)

    # 2) 逐条处理
    for idx, row in ids_df.iterrows():
        sid = str(row.get('id', '')).strip()

        if not sid:
            print(f"[Warn] ({idx+1}/{total}) 当前行缺少 id，已跳过")
            skipped_count += 1
            continue

        # 已完成样本直接跳过，不重复检索
        if sid in processed_ids:
            print(f"[Skip] ({idx+1}/{total}) id={sid} 已存在于输出文件中，跳过重复检索")
            skipped_count += 1
            continue

        # 原始数据缺失时跳过
        if sid not in raw_map:
            print(f"[Warn] ({idx+1}/{total}) 在原始数据中未找到样本 id={sid}，已跳过")
            skipped_count += 1
            continue

        sample = raw_map[sid]

        # 3) 单样本 try/except：一条失败不影响整批
        try:
            result = pipeline.process_sample(
                text=sample['text'],
                image_path=sample['img_path'],
                label=row.get('label', sample.get('label', '')),
                sample_id=sid
            )

            if result is None:
                raise ValueError("process_sample 返回了 None")

            row_df = pd.DataFrame([result])

            # 首次写入时确定列顺序，后续统一对齐
            if columns is None:
                columns = list(row_df.columns)
            else:
                row_df = row_df.reindex(columns=columns)

            # 4) 一条一写
            write_header = (not os.path.exists(output_csv_path)) or (os.path.getsize(output_csv_path) == 0)
            row_df.to_csv(
                output_csv_path,
                mode='a',
                header=write_header,
                index=False,
                encoding='utf_8_sig'
            )

            newly_written += 1
            processed_ids.add(sid)
            print(f"[Saved] ({idx+1}/{total}) 新增写入第 {newly_written} 条样本 -> id={sid}")

        except Exception as e:
            failed_count += 1
            print(f"[Error] ({idx+1}/{total}) id={sid} 处理失败: {e}")

            # 5) 失败样本单独记录，后面可人工检查
            err_df = pd.DataFrame([{
                "id": sid,
                "label": row.get('label', sample.get('label', '')),
                "error": str(e)
            }])

            write_error_header = (not os.path.exists(error_csv_path)) or (os.path.getsize(error_csv_path) == 0)
            err_df.to_csv(
                error_csv_path,
                mode='a',
                header=write_error_header,
                index=False,
                encoding='utf_8_sig'
            )
            continue

    total_rows = existing_rows + newly_written

    if total_rows == 0:
        print(f"[Warn] 未写入任何样本，输出文件未生成: {output_csv_path}")
        return pd.DataFrame()

    print("=" * 60)
    print(f"[Done] 本次新增 {newly_written} 条；跳过 {skipped_count} 条；失败 {failed_count} 条")
    print(f"[Done] 输出文件当前共 {total_rows} 条: {output_csv_path}")

    return pd.read_csv(output_csv_path, dtype=str)
def get_test_samples(root_dir, limit=1):
    samples = []
    filename = "tweets/train_nonrumor.txt" 
    img_folder = "nonrumor_images"
    file_path = os.path.join(root_dir, filename)
    if not os.path.exists(file_path): return []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f: lines = f.readlines()
    i = 0
    while i + 2 < len(lines) and len(samples) < limit:
        url_line = lines[i+1].strip()
        text_line = lines[i+2].strip()
        img_path = None
        try:
            parts = url_line.split('|')
            if parts and 'http' in parts[0]:
                img_name = parts[0].split('/')[-1]
                p = os.path.join(root_dir, img_folder, img_name)
                if os.path.exists(p): 
                    img_path = p
        except: pass
        if img_path and text_line:
            clean_text = re.sub(r'https?://[^\s]+', '', text_line).strip()
            # 简单的去重检查（防止重复添加完全一样的文本）
            if clean_text and not any(s[0] == clean_text for s in samples):
                samples.append((clean_text, img_path))
        i += 3
    return samples

if __name__ == "__main__":
    print(f"正在加载测试数据 (Limit=5)...")
    samples = get_test_samples(ROOT_DIR, limit=3)
    
    if not samples:
        print("未找到测试样本，请检查路径。")
    else:
        pipeline = Know_enhancePipeline(ALI_API_KEY, BOCHA_API_KEY)
        
        for i, (text, img_path) in enumerate(samples):
            print(f"\n{'='*30} 测试样本 {i+1} {'='*30}")
            print(f"文本: {text}...")
            # 建议修改为
            vis_tokens, text_kg, img_kg,reasoning = pipeline.forward(text, img_path)
            print("\n------ 最终 Text Knowledge ------")
            if text_kg:
                for k in text_kg: 
                    if k: print(f"- {k['content'][:40]}... (Sim:{k['sim_score']:.2f})")
            else:
                print("无文本知识。")
            
            print("\n------ 最终 Image Knowledge (Visual Focus) ------")
            if img_kg:
                for k in img_kg: 
                    if k: print(f"- {k['content'][:40]}... (Sim:{k['sim_score']:.2f})")
            else:
                print("无图像知识。")

            print("\n" + "#"*40)
            print("本地模型推理摘要 (Local LLM Reasoning):")
            print("#"*40)
            print(reasoning)
            print("#"*40)  