import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 添加国内镜像方便下载
import transformers
import torch
import random
from datasets import load_dataset
import requests

# ========== infer.py ==========
# 本脚本实现了一个"推理+搜索"循环的推理流程：
# 1. 加载一个经过 RL 训练的 LLM（SearchR1），该模型学会了在推理过程中主动发起搜索请求
# 2. 模型生成文本，遇到 </search> 标签时暂停生成
# 3. 解析出搜索查询，调用本地搜索引擎获取检索结果
# 4. 将搜索结果拼回 prompt，继续让模型推理
# 5. 重复上述过程，直到模型不再需要搜索，输出 <answer> 答案 </answer>
# 整体是一个"思考-搜索-再思考"的多轮推理循环
# ==============================

question = "Mike Barnett negotiated many contracts including which player that went on to become general manager of CSKA Moscow of the Kontinental Hockey League?"

# Model ID and device setup
model_id = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- 风险：如果机器上没有 GPU，会自动回退到 CPU，7B 模型在 CPU 上推理极慢，几乎不可用 ----
# 建议：显式检查并警告用户，或直接报错退出

question = question.strip()
if question[-1] != '?':
    question += '?'
curr_eos = [151645, 151643] # for Qwen2.5 series models — Qwen2.5 的特殊终止 token ID
curr_search_template = '\n\n{output_text}<information>{search_results}</information>\n\n' # 搜索结果注入模板，将搜索结果包裹在 <information> 标签中

# Prepare the message — 系统提示词，指示模型先推理，必要时调用搜索，最后输出答案
prompt = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""

# Initialize the tokenizer and model
# ---- 风险：从 HuggingFace 下载模型，需要稳定的网络连接；国内可能需要设置 HF 镜像 ----
# ---- 风险：模型文件较大（约14GB），磁盘空间不足会失败；无 try/except，异常直接崩溃 ----
tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
model = transformers.AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

# Define the custom stopping criterion
# ---- 自定义停止条件：当生成的 token 序列匹配 </search> 时暂停生成 ----
# 这样模型可以在生成搜索标签后立即被截断，无需等待完整的 max_new_tokens
class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer):
        # Encode the string so we have the exact token-IDs pattern
        # 将目标字符串编码为 token ID 列表，用于逐 token 精确匹配
        self.target_ids = [tokenizer.encode(target_sequence, add_special_tokens=False) for target_sequence in target_sequences]
        self.target_lengths = [len(target_id) for target_id in self.target_ids]
        self._tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        # Make sure the target IDs are on the same device
        targets = [torch.as_tensor(target_id, device=input_ids.device) for target_id in self.target_ids]

        if input_ids.shape[1] < min(self.target_lengths):
            return False

        # Compare the tail of input_ids with our target_ids
        # 检查生成序列的末尾是否匹配任意一个目标序列
        for i, target in enumerate(targets):
            if torch.equal(input_ids[0, -self.target_lengths[i]:], target):
                return True

        return False

def get_query(text):
    # 从完整文本中提取 <search>query</search> 标签内的搜索查询
    import re
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return matches[-1] # 取最后一次搜索查询（模型可能在一次生成中写了多个 <search> 标签）
    else:
        return None

def search(query: str):
    # ---- 风险点：调用本地搜索引擎 API ----
    # ---- 风险 1：服务地址硬编码为 http://127.0.0.1:8000/retrieve，如果搜索引擎未启动或端口不对，直接 ConnectionError 崩溃 ----
    # ---- 风险 2：没有设置 timeout 参数，如果搜索引擎挂起，requests.post 会无限期阻塞 ----
    # ---- 风险 3：没有 try/except 异常处理，网络错误会导致整个推理流程中断 ----
    # ---- 风险 4：假设返回的 JSON 有 ['result'][0] 结构，格式不符则 KeyError/IndexError 崩溃 ----
    # 建议：添加 timeout=30, try/except, 重试逻辑
    payload = {
            "queries": [query],
            "topk": 3,
            "return_scores": True
        }
    results = requests.post("http://127.0.0.1:8000/retrieve", json=payload).json()['result']

    def _passages2string(retrieval_result):
        # 将检索结果格式化为可读文本：Doc N(Title: xxx) body text
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):

            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        return format_reference

    return _passages2string(results[0]) # results[0] 对应第一个（也是唯一一个）query 的检索结果


# Initialize the stopping criteria
# 匹配多种 </search> 的变体（带空格、带换行），确保无论模型怎么生成都能被正确截断
target_sequences = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(target_sequences, tokenizer)])

cnt = 0 # 搜索轮次计数器

# 如果 tokenizer 有 chat_template（Qwen2.5 有），则用 apply_chat_template 包装 prompt
# 这样模型能正确理解角色分工（system/user/assistant）
if tokenizer.chat_template:
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)

print('\n\n################# [Start Reasoning + Searching] ##################\n\n')
print(prompt)
# Encode the chat-formatted prompt and move it to the correct device
# ---- 主循环：推理-搜索-再推理的多轮循环 ----
# ---- 风险：while True 没有最大迭代次数限制，如果模型一直要求搜索（死循环），会无限消耗资源 ----
# ---- 建议：设置 max_search_rounds，如 cnt >= 10 则强制终止 ----
while True:
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    attention_mask = torch.ones_like(input_ids)

    # Generate text with the stopping criteria
    # do_sample=True + temperature=0.7：使用采样生成，每次结果不同（非确定性）
    outputs = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=1024,
        stopping_criteria=stopping_criteria,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        temperature=0.7
    )

    # 检查生成是否以 Qwen2.5 的 EOS token 结束
    # 如果是 EOS 结束 → 模型认为推理完成，输出最终答案并退出循环
    if outputs[0][-1].item() in curr_eos:
        generated_tokens = outputs[0][input_ids.shape[1]:]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        print(output_text)
        break

    # 否则 → 模型生成了 </search> 标签（被 stopping_criteria 截断），需要执行搜索
    generated_tokens = outputs[0][input_ids.shape[1]:]
    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # 从完整 token 序列（不只本次生成，而是包含历史）中提取搜索查询
    tmp_query = get_query(tokenizer.decode(outputs[0], skip_special_tokens=True))
    if tmp_query:
        # print(f'searching "{tmp_query}"...')
        search_results = search(tmp_query) # 调用本地搜索引擎
    else:
        search_results = '' # 理论上不会走到这，因为 stopping_criteria 已匹配 </search>

    # 将本次生成的文本 + 搜索结果拼入 prompt，形成新的上下文供下一轮推理使用
    search_text = curr_search_template.format(output_text=output_text, search_results=search_results)
    prompt += search_text
    cnt += 1
    print(search_text)
