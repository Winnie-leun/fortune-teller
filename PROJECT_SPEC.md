# Project Spec — Fortune Teller (IERG4320 / IEMS5726)

> 本文档是给 Cursor（或任何 AI 编程助手）的**唯一权威说明**。写代码前先读这里，
> 尤其是「第 1 节 硬性要求」，任何实现都不能违反。

---

## 0. 一句话任务

实现一个**英文占卜师（Fortune Teller）Web 应用**：
用户先填一个表单（姓名/性别/出生日期/关注领域），系统据此生成"占星师人设 + 用户画像"，
之后进入一个**自由对话**窗口；用户随意提问，一个 **LoRA fine-tune 过的 LLM**
以占星师口吻、基于用户的星座和关注领域来回答。

对应课程 Project Idea 示例：
`(Natural Language) Fortune telling — Input: Form object → Output: Natural language or more`

---

## 1. 课程硬性要求（不可改动，必须严格遵守）

### 1.1 组队
- 最多 **2 人一组**；单人做也必须完成 2 人组的工作量。
- 最后一讲前注册小组，否则按个人组处理。
- **至少一名成员在 VeriGuide 回执上签名**（同一份报告只提交一次，勿重复提交）。

### 1.2 提交物（提交到 Blackboard > Content > Course Project）
| 提交物 | 格式 | 说明 |
|---|---|---|
| 源码 | **ZIP/RAR** | 内含 `source_code` 和 `application` 两个文件夹 |
| 报告 | **PDF** | 必须包含下面 1.4 的 6 个部分 |
| 演示视频 | **MP4 / M4A** | 不超过 10 分钟 |
- 同组所有成员连到同一个 submission box；deadline 前**只以最后一次提交为准**。
- **Deadline：2026-12-17（周四）**。

### 1.3 源码结构（硬性）
- 必须恰好有这两个文件夹：
  - `source_code/` —— 数据科学 pipeline 相关的**全部源码**。
  - `application/` —— **部署**代码 + 训练好模型的**下载链接**。
- **禁止把训练好的模型文件本身放进提交**（只放链接）。
- **禁止把演示视频放进 ZIP**。

### 1.4 报告（PDF）必须包含的 6 部分（顺序、名字照抄）
1. **Problem Definition** — 应用解决什么问题。
2. **Data Science Pipeline** — 数据科学问题的步骤与细节 + 主要挑战（**带截图**）。
3. **System Architecture and UI/UX** — 用图说明应用如何工作。
4. **Challenges** — 已解决的挑战，**最多 4 点**。
5. **References** — 用到的第三方库列表。
6. **Signed VeriGuide Receipt** — 签名的 VeriGuide 回执。

### 1.5 演示视频（≤10 分钟）
- 建议结构：① Problem Definition ② Data Science Pipeline ③ Demonstration ④ Challenges。
- **一半以上时间必须是实际演示**，不是念报告/念 slides。
- 命名：`GroupXX.mp4`（如 `Group01.mp4`）。

### 1.6 评分比例（据此决定工作重点）
| 项 | 占比 |
|---|---|
| Problem definition | 10% |
| Data science pipeline（收集/预处理/表示 15% + 建模 15% + 可视化 15%） | 45% |
| Deployment（系统架构 10% + UI/UX 5%） | 15% |
| Challenges | 10% |
| Demonstration video | 10% |
| Source code + Report submission | 10% |
- 项目占课程总分 **20%**；**不提交 = 直接不及格**。

### 1.7 老师明确的态度（写代码时体现）
- 展示**实际可运行的作品**，不是 slide 讲解。
- 做**有趣/新颖**的问题，不要交 sklearn/PyTorch 标准教程。
- 要有**有效应用深度学习模型**的证据（本项目 = LoRA 微调 LLM）。

---

## 2. 我们做什么（项目定义与技术方案）

### 2.1 应用行为
1. 打开网页 → 看到一张**表单**：Name / Gender / Birth date / What's on your mind（下拉：General / Love / Career / Money / Health / Family）。
2. 提交表单 → 后端用这些信息生成 **system prompt**（占星师人设 + 用户星座 + 关注领域），建立一个会话，并返回一句开场白。
3. 页面切换到**聊天窗口**，用户和"占星师"多轮自由对话；后端保留会话历史。

### 2.2 数据科学问题拆解（报告里要写清）
1. **数据收集与表示**：把 Kaggle horoscope 语料转成指令微调（chat）格式。
2. **深度建模**：对预训练 LLM 做 **LoRA/QLoRA 指令微调（SFT）**（对应课程 Lecture 5/10 的"用预训练胚胎，别从零训"）。
3. **（可选）RLHF-lite**：SFT 之后做 **DPO** 偏好对齐（对应 Lecture 7/10）。
4. **部署**：FastAPI 提供 `/start`、`/chat` 接口 + 表单/聊天前端（对应 Lecture 1B）。

### 2.3 技术栈（固定）
- 训练：Python 3.10/3.11 · PyTorch · `transformers` · `peft` · `trl` · `bitsandbytes` · `datasets`
- 基座模型：`Qwen/Qwen2.5-7B-Instruct`（备选 `meta-llama/Llama-3.1-8B-Instruct`）
- 数据集：Kaggle `shahp7575/horoscopes`（~12k 条英文星座运势，5 类）
- 部署：FastAPI · Uvicorn · Jinja2 · 原生 HTML/CSS/JS（不要引入重前端框架）
- 硬件：AutoDL RTX 4090，CUDA 12.x

---

## 3. 目录结构（已生成骨架，在此基础改，勿改名）

```
fortune-teller/
├── README.md                       # 总说明
├── PROJECT_SPEC.md                 # 本文档
├── source_code/                    # 数据科学 pipeline（训练侧）
│   ├── build_sft_data.py           # Kaggle CSV -> chat 格式 JSONL
│   ├── train_sft.py                # LoRA/QLoRA SFT
│   ├── train_dpo.py                # 可选 DPO
│   ├── merge_lora.py               # 合并 LoRA -> 单模型目录
│   └── requirements.txt
└── application/                    # 部署侧
    ├── main.py                     # FastAPI（表单 + 会话 + 推理）
    ├── templates/index.html        # 表单 + 聊天前端
    ├── static/style.css
    └── requirements.txt
```

> 注意：最终提交的 ZIP 里**只保留 `source_code/` 和 `application/` 两个文件夹**；
> README/PROJECT_SPEC 可保留在仓库里，但提交时按课程要求打包两个文件夹。

---

## 4. 各文件职责（Cursor 要实现/检查的内容）

### 4.1 `source_code/build_sft_data.py`
- 读入 Kaggle horoscope CSV（列名可能是 `sign` / `category` / `horoscope`，需**自动探测 + 支持手动 COL_MAP**）。
- 清洗文本（去多余空白、过滤空/过短 <40 字符）。
- 转成 chat 格式，每行：
  `{"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant",...}]}`
  - system = 占星师人设 + `sign` + `category`
  - user = 一句 category 相关提问（用多样化模板）
  - assistant = 原 horoscope 文本
- 划分 train/val，输出 `data/sft_train.jsonl`、`data/sft_val.jsonl`。

### 4.2 `source_code/train_sft.py`
- 用 `transformers + peft + trl` 的 `SFTTrainer`。
- 4-bit QLoRA（`BitsAndBytesConfig(load_in_4bit=True, nf4)`）。
- LoRA：`r=16, lora_alpha=32, dropout=0.05, target=["q_proj","k_proj","v_proj","o_proj"]`。
- 用 `tokenizer.apply_chat_template` 把 messages 转成 text 训练。
- 保存 LoRA adapter + tokenizer。

### 4.3 `source_code/merge_lora.py`
- `PeftModel.from_pretrained` → `merge_and_unload()` → 保存为可直接加载的完整模型目录。

### 4.4 `source_code/train_dpo.py`（可选，有时间再做）
- 输入 `data/dpo.jsonl`（每行 `{prompt, chosen, rejected}`）。
- 用 `trl.DPOTrainer` + LoRA 做偏好对齐。

### 4.5 `application/main.py`
- FastAPI 应用，挂载 `/static`、Jinja2 模板。
- 接口：
  - `GET /` → 渲染表单页。
  - `POST /start` → 接收 `{name, gender, birth, concern}`，建会话（session_id），生成 system prompt，返回 `{session_id, reply}`。
  - `POST /chat` → 接收 `{sid, message}`，追加历史，生成回复，返回 `{reply}`。
- 会话历史用内存 dict（demo 够用，可换 SQLite）。
- **模型路径从环境变量 `FORTUNE_MODEL_PATH` 读取**；未设置时进入 "demo mode"（返回固定话术），保证没模型也能测 UI。
- 推理用 `model.generate(do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=256)`。

### 4.6 `application/templates/index.html` + `static/style.css`
- 单页：先表单，提交后切换到聊天区。
- 用原生 `fetch` 调 `/start` 和 `/chat`；显示用户/助手气泡。
- 加"生成中…"加载态、回车发送。

---

## 5. 数据流（给 Cursor 的端到端理解）

```
浏览器表单 ──POST /start──▶ FastAPI
                              │ 生成 system prompt（占星师人设 + 用户信息）
                              │ 新建 sessions[sid]
                              ▼
                         LLM 生成开场白 ◀── fine-tuned model
                              │
浏览器聊天 ──POST /chat(sid,msg)──▶ 追加 user 消息
                              │ 取历史 messages
                              ▼
                         LLM 生成回复
                              │
                        返回 {reply}，追加 assistant 消息
```

---

## 6. Cursor 的任务清单（可勾选）

- [ ] 核对并修正 `build_sft_data.py` 的列名映射（拿到真实 CSV 后）。
- [ ] 确保 `train_sft.py` / `train_dpo.py` / `merge_lora.py` 在 PyTorch+CUDA12 环境可跑通。
- [ ] 确保 `main.py` 的会话管理、demo mode、模型懒加载正确。
- [ ] 前端多轮对话 + 加载态 + 错误处理（后端报错时前端提示）。
- [ ] 新增 `source_code/visualize.py`：语料词云、类别分布、训练 loss 曲线、SFT 前后输出对比（覆盖"可视化 15%"）。
- [ ] 新增 `source_code/evaluate.py`：生成质量指标（perplexity / distinct-n / 人工评分表）。
- [ ] 所有代码加清晰注释 + README 里的复现步骤保持同步。

---

## 7. 报告 / 演示的映射（Cursor 不需要写，但代码要能支撑这些）

| 评分项 | 代码/产物支撑 |
|---|---|
| Problem definition (10%) | README + 报告第 1 节 |
| 收集/预处理/表示 (15%) | `build_sft_data.py` 的清洗、chat 模板化 |
| 建模 (15%) | `train_sft.py`（SFT）+ `train_dpo.py`（可选）|
| 可视化 (15%) | `visualize.py` 产出图（贴进报告）|
| Deployment (15%) | `application/main.py` + 前端 + 架构图 |
| Challenges (10%) | 报告第 4 节（≤4 点）|
| Demo (10%) | 录屏走一遍表单→对话 |
| Source+Report (10%) | 按 1.3/1.4 打包 |
