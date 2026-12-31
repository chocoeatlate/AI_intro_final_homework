# 人工智能导论期末小论文

复现 LLM2CLIP 在 Flickr30K 和 Urban1K 上的零样本双向检索，并在 Urban1K 上比较完整图注与截断图注。实验采用公开权重。对应论文为 [LLM2CLIP，AAAI 2026](https://doi.org/10.1609/aaai.v40i7.37427)。

## 目录

| 路径 | 内容 |
|---|---|
| `scripts/` | 数据整理、GPU 编码、检索评分和截断对照 |
| `requirements.txt` | Linux、Python 3.11 的推理依赖 |
| `results/` | 汇总指标和截断对照结果 |

原始数据、模型与特征缓存分别放在 `data/`、`models/`、`features/`。

## 复现命令

使用一张支持 BF16 的 CUDA 显卡。按下表将文件放入对应目录，模型目录保留模型卡所附的配置、分词器、模型实现与 Safetensors 权重。

| 位置 | 来源 |
|---|---|
| `data/raw/flickr30k_test.json` | [作者评测所用标注](https://storage.googleapis.com/sfr-vision-language-research/datasets/flickr30k_test.json) |
| `data/raw/flickr30k_test.parquet` | [AnyModal/flickr30k 的测试图片](https://huggingface.co/datasets/AnyModal/flickr30k/resolve/4e67dafc9f603fe99c42776c9c3e199d993c7872/data/test-00000-of-00001.parquet) |
| `data/raw/Urban1k.zip` | [Urban1K](https://huggingface.co/datasets/BeichenZhang/Urban1k/tree/953fcf1d1a3bde031d9424a91a0154e594b5a586) |
| `models/clip/` | [OpenAI CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) |
| `models/llm2clip/` | [微软 LLM2CLIP ViT-L/14 公开权重](https://huggingface.co/microsoft/LLM2CLIP-Openai-L-14-224/tree/6b8a11a94ff380fa220dfefe73ac9293d2677575) |
| `models/llama/` | [微软 Llama 3-8B-CC](https://huggingface.co/microsoft/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned/tree/97f7d164a1eb89a79e344b21c7a1be7eee265d2e)，另保存 [attn_mask_utils.py](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/blob/1af5f3140c42ae4f708ee1cb2f87b3d036ebfe5f/attn_mask_utils.py) 到同一目录 |

```bash
python3.11 -m venv .runtime/venv
source .runtime/venv/bin/activate
python -m pip install --no-deps -r requirements.txt
export CUDA_VISIBLE_DEVICES='<GPU UUID>'
export HF_HOME="$PWD/.runtime/huggingface"
mkdir -p .runtime/tmp
export TMPDIR="$PWD/.runtime/tmp"
python scripts/prepare_data.py
python scripts/evaluate.py check
python scripts/evaluate.py clip
python scripts/evaluate.py llama
python scripts/evaluate.py llm2clip
python scripts/evaluate.py summarize
```
