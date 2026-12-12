# Fortune Teller（Lyra）

英文占卜师网页。用户填写姓名、性别、出生日期和关注领域，后端据此算出太阳星座并写成 system prompt，然后用 **QLoRA 微调过的 Qwen2.5-7B-Instruct** 做多轮对话。

课程：IERG4320 / IEMS5726，2026-27。截止日期 **2026-12-17**。

这个目录是独立项目。上一级 `IEMS_system` 里的采购 Agent 不是这次作业。

## 目录

```
source_code/          数据科学流水线（进提交压缩包）
  build_sft_data.py   CSV → chat JSONL
  train_sft.py        4-bit QLoRA SFT
  train_dpo.py        可选 DPO
  merge_lora.py       合并 LoRA
  visualize.py        分布、词云、loss、微调前后对照
  evaluate.py         distinct-n、困惑度、人工评分表
  run_train.sh        AutoDL 上一键训练
application/          部署（进提交压缩包）
  main.py             FastAPI：/ 、/start 、/chat
  templates/          表单和聊天页
  static/             样式和前端脚本
  MODEL_LINK.md       训练好的模型下载链接（不要放权重文件）
  run_server.sh       启动网页
```

## 本地先看界面

没有 GPU 也能打开网页。这时是 **demo mode**：回复是固定话术，页面上会写 `Demo mode · no model loaded`。演示视频里如果还是这个标记，说明微调模型没有加载。

```bash
cd fortune-teller
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi "uvicorn[standard]" jinja2
cd application
PORT=8000 HOST=127.0.0.1 bash run_server.sh
```

浏览器打开 http://127.0.0.1:8000 。填表后进入聊天，回车发送。

只检查数据脚本（不画图）：

```bash
cd source_code
python3 test_build.py
python3 ../application/zodiac.py
```

画语料图需要再装 `matplotlib` 和 `wordcloud`。正式的图要用 Kaggle 全量数据在 AutoDL 上重画，样例 CSV 只有二十来条，不能放进报告。

## 数据

训练集是 Kaggle [`shahp7575/horoscopes`](https://www.kaggle.com/datasets/shahp7575/horoscopes)（约 1.2 万条英文运势）。`data/sample_horoscopes.csv` 是自己写的冒烟样本，`run_train.sh` 会拒绝用它训练。

在 AutoDL 上下载：

```bash
pip install kaggle -i https://pypi.tuna.tsinghua.edu.cn/simple
mkdir -p ~/.kaggle source_code/data/raw
# 把 Kaggle 账号里下载的 kaggle.json 上传到 ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d shahp7575/horoscopes -p source_code/data/raw --unzip
```

`kaggle.json` 不要提交，也不要推进 GitHub。

列名会自动探测。对不上时，改 `source_code/build_sft_data.py` 顶部的 `COL_MAP`，或：

```bash
python build_sft_data.py --csv data/raw/xxx.csv --out-dir data \
  --col-sign 你的星座列 --col-category 你的类别列 --col-horoscope 你的正文列 --write-dpo
```

跑完看终端里的 `kept`。全量数据应该接近一万多。如果接近 0，就是列名没对上。

### 出生日期和类别怎么表示

- 出生日期在网页里变成太阳星座、元素（火土风水）和模式（开创/固定/变动），写进 system prompt。
- 语料类别和网页下拉框不是同一套词：`wellness → Health`，`birthday → Family`。`Money` 在这份 Kaggle 数据里没有稳定标签，推理时靠 system prompt 指定话题，基座模型负责扣题，LoRA 负责占星师口吻。

## 在 AutoDL 上训练

实例选 PyTorch + CUDA 12、RTX 4090。下面的脚本把模型和缓存放到 `/root/autodl-tmp`，避免系统盘被 7B 权重写满。国内默认走 `https://hf-mirror.com`。

```bash
cd /root/autodl-tmp
git clone https://github.com/YOUR_NAME/fortune-teller.git
cd fortune-teller/source_code
# 先按上一节放好 CSV
bash run_train.sh
```

冒烟（只跑几步，确认能载入模型）：

```bash
MAX_STEPS=5 bash run_train.sh
```

正式训练默认 1 个 epoch。loss 曲线在 `source_code/figures/loss_curve.png`。如果末尾还在明显下降，把已经满意的模型目录拷走，再执行 `EPOCHS=2 bash run_train.sh`。

微调前后对照（会再加载一遍基座，比较慢）：

```bash
COMPARE=1 bash run_train.sh
```

可选 DPO。SFT 已经是课程要求的深度学习部分；时间不够可以不做。

```bash
python train_dpo.py --adapter /root/autodl-tmp/fortune/lora --output /root/autodl-tmp/fortune/lora-dpo
```

训练结束后把合并目录上传到 Hugging Face 或 ModelScope，把链接写进 `application/MODEL_LINK.md`。压缩包里不要放 `.safetensors`。

## 启动微调后的模型

和训练用同一台机器时：

```bash
cd /root/autodl-tmp/fortune-teller/application
FORTUNE_MODEL_PATH=/root/autodl-tmp/fortune/merged bash run_server.sh
```

AutoDL 自定义服务看 **6006** 端口。页面药丸应该变成 `Fine-tuned model`。

只保留了 LoRA、还没合并时，把 `FORTUNE_MODEL_PATH` 指到 adapter 目录。显存紧可以加 `FORTUNE_LOAD_4BIT=1`。基座名和训练机不一致时设置 `FORTUNE_BASE_MODEL`。

采样参数：`do_sample=True`，`temperature=0.7`，`top_p=0.9`，`max_new_tokens=256`。

## 用 GitHub 和 AutoDL 同步

本地改完代码后：

```bash
git add -A
git commit -m "说明这次改了什么"
git push
```

AutoDL 上：

```bash
cd /root/autodl-tmp/fortune-teller
git pull
```

私有仓库需要在 AutoDL 上配置只读 Deploy key，或者使用 GitHub personal access token。不要把 token 写进仓库。

在 GitHub 接通之前，也可以把整个 `fortune-teller` 文件夹用 AutoDL 的文件上传放到 `/root/autodl-tmp`。

## 可视化和评估

| 文件 | 用途 |
|---|---|
| `figures/category_distribution.png` | 关注领域分布 |
| `figures/sign_distribution.png` | 星座分布 |
| `figures/length_histogram.png` | 运势词数 |
| `figures/sign_category_heatmap.png` | 星座 × 领域 |
| `figures/top_tokens.png` / `wordcloud.png` | 用词 |
| `figures/loss_curve.png` | 训练 loss |
| `figures/before_after.png` | 微调前后对照 |
| `figures/eval_report.json` | distinct-n 和困惑度 |
| `figures/human_rating_sheet.csv` | 人工 1–5 分，报告里可以抽几行 |

这些图放进 PDF，不要把演示视频打进源码压缩包。

## 打包提交

```bash
bash pack_submission.sh
```

得到 `fortune-teller-submit.zip`，里面只有 `source_code/` 和 `application/`。权重、`kaggle.json`、视频都不在里面。

Blackboard 还要另交：

- 报告 PDF，六节标题按课程要求原文：Problem Definition、Data Science Pipeline、System Architecture and UI/UX、Challenges、References、Signed VeriGuide Receipt
- 视频 `GroupXX.mp4`，10 分钟以内，一半以上是实际操作
- VeriGuide 只交一次，至少一人在回执上签名
- 截止前在课程系统注册小组

## 第三方库

训练：PyTorch、Transformers、PEFT、TRL、bitsandbytes、Datasets、Accelerate、Matplotlib、WordCloud。

部署：FastAPI、Uvicorn、Jinja2。基座模型是 `Qwen/Qwen2.5-7B-Instruct`。

## 写报告时可以展开的点

1. 7B 全参数微调放不进 24GB，所以用 4-bit QLoRA，再合并成可直接加载的模型。
2. 网页的六个关注领域和 Kaggle 的五类运势对不齐，`Money` 没有独立标签。
3. 语料是独白式运势，不是多轮对话；SFT 学的是口吻，对话能力主要来自 Instruct 基座。
4. AutoDL 系统盘很小，模型和 Hugging Face 缓存必须放在数据盘，并且国内需要镜像站。
