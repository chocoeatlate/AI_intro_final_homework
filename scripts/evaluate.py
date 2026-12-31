"""Run the two published retrieval evaluations and the caption-length control."""

import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer, CLIPImageProcessor, CLIPModel


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"flickr30k": (1000, 5), "urban1k": (1000, 1)}
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def examples(dataset):
    rows = json.loads((ROOT / "data" / f"{dataset}.json").read_text(encoding="utf-8"))
    images, captions = DATASETS[dataset]
    if len(rows) != images or len({row["id"] for row in rows}) != images:
        raise ValueError(f"Unexpected image manifest for {dataset}")
    if any(len(row["captions"]) != captions for row in rows):
        raise ValueError(f"Unexpected number of captions per image for {dataset}")
    return rows


def captions_for(rows):
    return [caption for row in rows for caption in row["captions"]]


def candidate_matches(scores, owner, direction, k=1):
    """Return candidate indices and per-query hits at rank k."""
    image_indices = torch.arange(scores.shape[1], device=scores.device)
    if direction == "t2i":
        ranked = scores.topk(k, dim=1).indices
        return ranked, ranked.eq(owner[:, None]).any(dim=1)
    if direction != "i2t":
        raise ValueError(f"Invalid direction {direction}")
    ranked = scores.T.topk(k, dim=1).indices
    return ranked, owner[ranked].eq(image_indices[:, None]).any(dim=1)


def check_scoring():
    scores = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.95, 0.6]])
    owner = torch.tensor([0, 0, 1, 1])
    t2i = candidate_matches(scores, owner, "t2i")[1]
    i2t = candidate_matches(scores, owner, "i2t")[1]
    assert t2i.tolist() == [True, False, True, False]
    assert i2t.tolist() == [False, False]
    assert candidate_matches(scores, owner, "i2t", 2)[1].tolist() == [True, True]

    reference = ROOT / ".runtime" / "upstream_retrieval.py"
    if reference.exists():
        # Use the pinned upstream metric without importing its training stack.
        functions = ast.parse(reference.read_text(encoding="utf-8"))
        definition = next(node for node in functions.body if isinstance(node, ast.FunctionDef) and node.name == "recall_at_k")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(reference), "exec"), namespace)
        positives = owner[:, None].eq(torch.arange(scores.shape[1]))
        for k in (1, 2):
            reference_t2i = namespace["recall_at_k"](scores, positives, k) > 0
            reference_i2t = namespace["recall_at_k"](scores.T, positives.T, k) > 0
            assert torch.equal(reference_t2i, candidate_matches(scores, owner, "t2i", k)[1])
            assert torch.equal(reference_i2t, candidate_matches(scores, owner, "i2t", k)[1])
        print("One-image/multiple-caption checks match the upstream implementation.", flush=True)


def pack_scores(text, images):
    if images.ndim != 2 or text.ndim != 2 or images.shape[1] != text.shape[1]:
        raise ValueError(f"Incompatible feature shapes {text.shape}, {images.shape}")
    text = text.to("cuda", torch.float32)
    images = images.to("cuda", torch.float32)
    for features in (text, images):
        if not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
            raise ValueError("Nonfinite or zero feature")
    return normalize(text, dim=1) @ normalize(images, dim=1).T


def clip_prefix(tokenizer, text):
    ends = [match.end() for match in re.finditer(r"\S+", text)]
    length = len(tokenizer(text, truncation=False, verbose=False)["input_ids"])
    if length <= 77:
        return text, length
    prefixes = [text[:end] for end in ends]
    sequences = tokenizer(prefixes, truncation=False, verbose=False)["input_ids"]
    return next((p for p, ids in zip(reversed(prefixes), reversed(sequences)) if len(ids) <= 77), ""), length


def prefixed(tokenizer, rows):
    pairs = [clip_prefix(tokenizer, row["captions"][0]) for row in rows]
    return [item[0] for item in pairs], [item[1] for item in pairs]


def feature_file(model, dataset, modality):
    return FEATURES / f"{model}-{dataset}-{modality}.pt"


def save_features(path, features):
    temporary = path.with_suffix(".part")
    torch.save(features.cpu().contiguous(), temporary)
    temporary.replace(path)


def load_features(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def encode_images(model, processor, rows, label, batch_size):
    parts = []
    for start in tqdm(range(0, len(rows), batch_size), desc=label, mininterval=12):
        pictures = []
        for row in rows[start:start + batch_size]:
            with Image.open(ROOT / "data" / row["image"]) as image:
                pictures.append(image.convert("RGB"))
        values = processor(images=pictures, return_tensors="pt").pixel_values
        parts.append(model.get_image_features(values.to("cuda", dtype=model.dtype)).cpu())
    return torch.cat(parts)


@torch.inference_mode()
def encode_clip_text(model, tokenizer, captions, batch_size):
    features = []
    for start in tqdm(range(0, len(captions), batch_size), desc="CLIP text", mininterval=12):
        inputs = tokenizer(captions[start:start + batch_size], return_tensors="pt",
                           padding=True, truncation=True, max_length=77).to("cuda")
        features.append(model.get_text_features(**inputs).cpu())
    return torch.cat(features)


@torch.inference_mode()
def encode_llama(tokenizer, batch_size):
    from llm2vec import LLM2Vec

    base = ROOT / "models" / "llama"
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    # The published weights ship the historical encoder, but auto_map points
    # at an independently updated upstream repository. Resolve the encoder locally.
    config.auto_map["AutoModel"] = "modeling_llama_encoder.LlamaEncoderModel"
    config.use_cache = False
    model = AutoModel.from_pretrained(base, config=config, local_files_only=True, trust_remote_code=True,
                                     torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                     attn_implementation="sdpa").to("cuda").eval()
    model.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    llama_tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    wrapper = LLM2Vec(model, llama_tokenizer, pooling_mode="mean", max_length=512, doc_max_length=512)

    def encode(name, texts):
        print(f"{name}: {len(texts)} captions on {torch.cuda.get_device_name()}", flush=True)
        parts = []
        # Keep the official LLM2Vec formatting and pooling. Save each dataset
        # once complete so interrupted runs can resume at dataset boundaries.
        for start in range(0, len(texts), 128):
            parts.append(wrapper.encode(texts[start:start + 128], batch_size=batch_size,
                                        show_progress_bar=False, convert_to_tensor=True, device="cuda"))
            if start % 512 == 0:
                print(f"{name}: {min(start + 128, len(texts))}/{len(texts)}", flush=True)
        return torch.cat(parts)

    for dataset in DATASETS:
        rows = examples(dataset)
        captions = captions_for(rows)
        file = feature_file("llama", dataset, "text")
        if not file.exists():
            save_features(file, encode(dataset, captions))
        if dataset == "urban1k":
            prefix, clip_lengths = prefixed(tokenizer, rows)
            changed = [i for i, (short, full) in enumerate(zip(prefix, captions)) if short != full]
            text_file = feature_file("llama", dataset, "prefix")
            if not text_file.exists():
                encoded = load_features(file).clone()
                if changed:
                    encoded[changed] = encode("urban1k prefixes", [prefix[i] for i in changed])
                save_features(text_file, encoded)
            full_lengths = [len(ids) for ids in llama_tokenizer([
                wrapper.prepare_for_tokenization(text) for text in captions
            ], truncation=False, verbose=False)["input_ids"]]
            write_json(FEATURES / "urban1k-lengths.json", {"clip_lengths": clip_lengths,
                       "llama_lengths": full_lengths, "changed": changed})


def load_towers(name):
    openai = ROOT / "models" / "clip"
    processor = CLIPImageProcessor.from_pretrained(openai, local_files_only=True)
    if name == "clip":
        model = CLIPModel.from_pretrained(openai, local_files_only=True, torch_dtype=torch.float32)
    else:
        external = ROOT / "models" / "llm2clip"
        # This published version imports configuration_clip as a top-level module.
        # Keep the pinned package local and avoid fetching Python code at inference time.
        sys.path.insert(0, str(external))
        from configuration_clip import CLIPConfig
        from modeling_clip import LLM2CLIPModel

        config = CLIPConfig.from_pretrained(external, local_files_only=True)
        model = LLM2CLIPModel.from_pretrained(external, config=config, local_files_only=True, torch_dtype=torch.bfloat16)
    return model.to("cuda").eval(), processor


def evaluate(name, tokenizer, image_batch):
    model, processor = load_towers(name)
    for dataset in DATASETS:
        rows = examples(dataset)
        captions = captions_for(rows)
        captions_per_image = DATASETS[dataset][1]
        owner = torch.arange(len(rows), device="cuda").repeat_interleave(captions_per_image)
        image_features = encode_images(model, processor, rows, f"{name} {dataset} images", image_batch)
        if name == "clip":
            text = encode_clip_text(model, tokenizer, captions, 128)
        else:
            with torch.inference_mode():
                raw = load_features(feature_file("llama", dataset, "text"))
                text = torch.cat([model.get_text_features(x.to("cuda", dtype=model.dtype)).cpu()
                                  for x in raw.split(128)])
        scores = pack_scores(text, image_features)
        metrics, predictions = {}, {}
        for direction in ("i2t", "t2i"):
            ranked, hit = candidate_matches(scores, owner, direction, 10)
            indices = ranked[:, 0].tolist()
            per_query = hit.tolist()
            metrics[direction] = {}
            for k in (1, 5, 10):
                outcome = per_query if k == 10 else candidate_matches(scores, owner, direction, k)[1].tolist()
                metrics[direction][f"r{k}"] = {"hits": sum(outcome), "total": len(outcome)}
            predictions[direction] = {"top1_indices": indices, "hit": candidate_matches(scores, owner, direction)[1].tolist()}
        metadata = {
            "n_images": len(rows), "n_captions": len(captions), "feature_dim": text.shape[1],
            "clip_text_over_77": sum(len(ids) > 77 for ids in tokenizer(captions, truncation=False, verbose=False)["input_ids"]),
        }
        write_json(RESULTS / f"{dataset}-{name}.json", {"counts": metrics, "predictions": predictions, "metadata": metadata})
        print(name, dataset, metrics, flush=True)
        if name == "llm2clip" and dataset == "urban1k":
            truncation_control(model, rows, owner, image_features, predictions["t2i"])


def truncation_control(model, rows, owner, images, full_predictions):
    length_record = json.loads((FEATURES / "urban1k-lengths.json").read_text(encoding="utf-8"))
    changed = np.array(length_record["changed"], dtype=int)
    prefix = load_features(feature_file("llama", "urban1k", "prefix"))
    with torch.inference_mode():
        text = torch.cat([model.get_text_features(x.to("cuda", dtype=model.dtype)).cpu()
                          for x in prefix.split(128)])
    matrix = pack_scores(text, images)
    ranked, hit = candidate_matches(matrix, owner, "t2i")
    prefix_hits = np.array(hit.tolist(), dtype=int)
    full_hits = np.array(full_predictions["hit"], dtype=int)
    prefix_ranks = ranked[:, 0].tolist()
    full_ranks = full_predictions["top1_indices"]
    stable = np.ones(len(rows), dtype=bool)
    stable[changed] = False
    if stable.any():
        assert np.array_equal(prefix_hits[stable], full_hits[stable])
        assert np.array_equal(np.array(prefix_ranks)[stable], np.array(full_ranks)[stable])
    diff = (full_hits - prefix_hits)[changed]
    bootstrap = np.random.default_rng(2026)
    samples = bootstrap.choice(diff, (2000, len(diff)), replace=True).mean(axis=1) if len(diff) else None
    cases = {}
    for label, delta in (("gained", 1), ("lost", -1)):
        for query in changed:
            if full_hits[query] - prefix_hits[query] == delta:
                cases[label] = {
                    "query_id": rows[query]["id"],
                    "prefix_top1_image_id": rows[prefix_ranks[query]]["id"],
                    "full_top1_image_id": rows[full_ranks[query]]["id"],
                }
                break
    record = {
        "effective_queries": int(len(changed)),
        "full_over_512_tokens": sum(length > 512 for length in length_record["llama_lengths"]),
        "unshortened_queries": int(stable.sum()),
        "unchanged_top1_for_unshortened": True if stable.any() else None,
        "prefix_hits": int(prefix_hits[changed].sum()),
        "full_hits": int(full_hits[changed].sum()),
        "paired_outcomes": dict(sorted(Counter({str(i): int((diff == i).sum()) for i in (-1, 0, 1)}).items())),
        "gain_percentage_points": float(diff.mean() * 100) if len(diff) else None,
        "bootstrap_95_percent_interval_pp": (np.quantile(samples, [0.025, 0.975]) * 100).tolist() if len(diff) else None,
        "examples": cases,
    }
    write_json(RESULTS / "urban1k-truncation.json", record)
    with (RESULTS / "urban1k-truncation-pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["query_image_id", "clip_full_tokens", "llama_full_tokens", "shortened",
                      "prefix_top1_image_id", "full_top1_image_id", "prefix_hit", "full_hit"])
        for index, row in enumerate(rows):
            out.writerow([row["id"], length_record["clip_lengths"][index], length_record["llama_lengths"][index],
                          int(not stable[index]), rows[prefix_ranks[index]]["id"], rows[full_ranks[index]]["id"],
                          prefix_hits[index], full_hits[index]])
    print("Truncation control:", record, flush=True)


def summarize():
    paper = {"flickr30k": {"clip": (85.2, 65.0), "llm2clip": (93.0, 83.5)},
             "urban1k": {"clip": (68.3, 55.6), "llm2clip": (91.5, 94.1)}}
    with (RESULTS / "retrieval.csv").open("w", encoding="utf-8", newline="") as output:
        out = csv.writer(output, lineterminator="\n")
        out.writerow(["dataset", "direction", "clip_hits", "llm2clip_hits", "queries", "clip_r1_percent",
                      "llm2clip_r1_percent", "gain_pp", "paper_clip_r1_percent", "paper_llm2clip_15m_r1_percent"])
        for dataset in DATASETS:
            clip = json.loads((RESULTS / f"{dataset}-clip.json").read_text(encoding="utf-8"))
            llm = json.loads((RESULTS / f"{dataset}-llm2clip.json").read_text(encoding="utf-8"))
            for i, direction in enumerate(("i2t", "t2i")):
                a = clip["counts"][direction]["r1"]
                b = llm["counts"][direction]["r1"]
                assert a["total"] == b["total"]
                pa = a["hits"] * 100 / a["total"]
                pb = b["hits"] * 100 / b["total"]
                out.writerow([dataset, direction.upper(), a["hits"], b["hits"], a["total"], f"{pa:.2f}",
                              f"{pb:.2f}", f"{pb - pa:.2f}", paper[dataset]["clip"][i], paper[dataset]["llm2clip"][i]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "clip", "llama", "llm2clip", "summarize"))
    parser.add_argument("--image-batch", type=int, default=32)
    parser.add_argument("--text-batch", type=int, default=4)
    arguments = parser.parse_args()
    FEATURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if arguments.stage == "check":
        check_scoring()
        return
    if arguments.stage == "summarize":
        summarize()
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the UUID of one available GPU.")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models" / "clip", local_files_only=True)
    print("GPU", torch.cuda.get_device_name(), "torch", torch.__version__, "CUDA", torch.version.cuda, flush=True)
    if arguments.stage == "llama":
        encode_llama(tokenizer, arguments.text_batch)
    else:
        evaluate(arguments.stage, tokenizer, arguments.image_batch)
    print("Peak CUDA allocated MiB", round(torch.cuda.max_memory_allocated() / 2**20, 1), flush=True)


if __name__ == "__main__":
    main()
