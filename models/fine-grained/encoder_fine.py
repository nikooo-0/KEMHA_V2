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

# 筛选逻辑参数 (严格对应文档)
Initial_Top_K = 10      # 第一步：初筛保留相似度最高的10条
Credibility_Threshold = 0.3 # 第二步：可信度阈值 (低于此分数的来源直接剔除)
Final_Top_K = 3        # 第三步：最终保留5条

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

    def search_news(self, query):
        """
        通用检索函数
        """
        if not self.api_key:
            return []

        # 【改进 3】Query 由外部构建，这里只负责发请求
        payload = json.dumps({
            "query": query, 
            "freshness": "noLimit",
            "summary": True,
            "count": 10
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
            print(f"    [Query Gen Error] {e}")
        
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
        # 1. 检索 (RAG)
        raw_items = self.rag_retriever.search_news(search_query)
        if not raw_items:
            print(f"      [{source_tag}] 未检索到结果。")
            return None, []

        print(f"\n      >>> 处理流程开始 (Source: {source_tag}) <<<")
        
        # 2. 计算相似度 (Compute Similarity)
        #    并记录每条知识对应的相似度数据 
        q_vec = self._encode_text_clip(search_query)
        docs_text = [item['full_text'][:200] for item in raw_items]
        d_vecs = self._encode_text_clip(docs_text)
        
        sims = torch.matmul(q_vec, d_vecs.transpose(0, 1)).squeeze()
        if d_vecs.shape[0] == 1: sims = torch.tensor([sims.item()]).to(self.device)
        
        # 将相似度写入 item
        for i, item in enumerate(raw_items):
            item['sim_score'] = sims[i].item()

        # 3. 步骤一：保留 Top-10 候选证据 (Top-10 Candidates)
        #    按相似度降序排列
        raw_items.sort(key=lambda x: x['sim_score'], reverse=True)
        top10_candidates = raw_items[:Initial_Top_K]
        print(f"      [Step 1] 初筛 Top-10 完成 (Sim范围: {top10_candidates[0]['sim_score']:.2f} ~ {top10_candidates[-1]['sim_score']:.2f})")

        # 4. 步骤二：可信度评估 (Credibility Assessment) 
        #    验证来源真实性，设置阈值，提取可信证据集
        credible_evidence_set = []
        print(f"      [Step 2] 正在进行可信度验证 (阈值: {Credibility_Threshold})...")
        
        for item in top10_candidates:
            # 查库获取分数
            cred_score = self.cred_ranker.get_credibility_score(item['url'])
            item['cred_score'] = cred_score
            
            domain_name = tldextract.extract(item['url']).domain
            
            # 阈值过滤
            if cred_score >= Credibility_Threshold:
                credible_evidence_set.append(item)
                print(f"         ✅ 保留: {domain_name:<15} | Rank分: {cred_score:.1f} | Sim: {item['sim_score']:.2f}")
            else:
                print(f"         ❌ 剔除: {domain_name:<15} | Rank分: {cred_score:.1f} (不可信来源)")

        # =======================================================
        unique_evidence = []
        seen_contents = [] # 用于存储已收录的文本内容

        for item in credible_evidence_set:
            # 如果已经凑够了 Final_Top_K (3条)，直接停止，节省计算
            if len(unique_evidence) >= Final_Top_K:
                break

            current_text = item['full_text']
            is_duplicate = False

            # 简单的去重策略：检查包含关系
            # 1. 如果当前文本完全包含在已有的某条文本中（或者是其子集），视为重复
            # 2. 如果已有的文本包含在当前文本中（反向包含），通常保留更长的，但在RAG中为了排序稳定，我们简单跳过当前条目
            for seen in seen_contents:
                # 逻辑：如果重合度过高（这里用简单的子串包含代替复杂的Jaccard）
                if current_text in seen or seen in current_text:
                    is_duplicate = True
                    break
                # 也可以增加：前30个字符完全相同视为重复
                if current_text[:30] == seen[:30]:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_evidence.append(item)
                seen_contents.append(current_text)
            else:
                print(f"         ⚠️ 发现重复/包含内容，跳过: {item['site_name']}")
        # 5. 步骤三：基于相关性分数筛选前 5 条 (Filter Top-5 by Relevance) 
        #    注意：是在“可信证据集”里再次按相似度取 Top-5
        #    (由于前面已经按相似度排过序，这里直接截取即可，除非想加权重排)
        final_top3 = unique_evidence  # 因为上面循环里已经做了截断
        print(f"      [Step 3] 最终输出 Top-{len(final_top3)} 知识片段")
        for i, item in enumerate(final_top3):
            # 截取前60个字符打印，方便查看
            snippet = item['full_text'][:60].replace('\n', '') 
            print(f"         💎 [Top-{i+1}] 内容: {snippet}... | Sim: {item['sim_score']:.2f} | Cred: {item['cred_score']}")
        
      
        
        # 格式化输出
        final_results = []
        for item in final_top3:
            if not item.get('full_text'): continue
            final_results.append({
                "content": item['full_text'],
                "sim_score": item['sim_score'],
                "cred_score": item['cred_score']
            })
            
        return None, final_results
  
  
     
    # ==========================================
    # Main Forward
    # ==========================================
    def forward(self, text, image_path):
        b64_img = self._encode_image_base64(image_path)    
           
        print("\n" + "="*20 + " Step 1: 文本分析与要素提取 " + "="*20)
        # 关键修改：同时获取 query 和 topic
        text_query, topic_guidance = self.generate_search_query(text)
        print(f"    -> [文本Query] : {text_query}")
        print(f"    -> [图像引导Topic] : {topic_guidance}")

            # --- 2. 文本流检索与过滤 ---
        print("\n" + "="*20 + " Step 2: 文本流 RAG " + "="*20)
        _,text_knowledge_list = self.step3_cognitive_reasoning(text_query, source_tag="Text")
        
        # --- 3. 视觉流处理：引导提取 + 混合检索 ---
        image_knowledge_list = []
        visual_tokens = ""
        
        if b64_img:
            print("\n" + "="*20 + " Step 3: 视觉流 RAG (文本引导) " + "="*20)
            # A. 引导 VLM 提取视觉 Token (不再是通用的描述)
            visual_tokens = self.generate_guided_visual_tokens(b64_img, topic_guidance)
            print(f"    -> [VLM视觉提取]: {visual_tokens}")
            
            # B. 构建混合 Query (Topic + Visual Evidence)
            if visual_tokens:
                # 将文本的“主题”和图片的“证据”结合，形成最强的检索词
                hybrid_image_query = f"{topic_guidance}{visual_tokens}"
                print(f"    -> [混合Query] : {hybrid_image_query}")
                
                # C. 图像流检索与过滤
                _,image_knowledge_list = self.step3_cognitive_reasoning(hybrid_image_query, source_tag="Image")
            else:
                print("    -> VLM 未提取到有效视觉特征，跳过图像RAG。")
        else:
            print("\n    [!] 无图片输入，跳过视觉流。")
        
        # --- [新增] Step 4: 调用本地模型生成推理摘要 ---
        print("\n" + "="*20 + " Step 4: 最终逻辑推理 " + "="*20)
        final_summary = self.generate_reasoning_summary(
            news_text=text,
            visual_tokens=visual_tokens,
            text_knowledge=text_knowledge_list,
            image_knowledge=image_knowledge_list
        )
        # 返回: 图片描述 + 文本知识列表
        return visual_tokens, text_knowledge_list, image_knowledge_list,final_summary
         

# ================= 数据加载与测试 =================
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