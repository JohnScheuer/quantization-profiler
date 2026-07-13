"""
quantization-profiler
Measures throughput, latency, memory, and perplexity across
FP32, FP16, INT8, and INT4 quantization levels,
with batch size sweep to measure system capacity impact.
"""

import gc
import json
import math
import os
import time
from datetime import UTC, datetime

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

NATURAL_TEXT = (
    "In a long technical discussion, researchers analyze language models, "
    "attention patterns, memory behavior, token generation, and inference efficiency. "
    "They compare latency, throughput, cache policies, and routing effects across "
    "different workloads while carefully measuring the contribution of each token "
    "position to the final output distribution. "
)

QUANTIZATION_CONFIGS = [
    {
        "name": "FP32",
        "dtype": torch.float32,
        "load_in_8bit": False,
        "load_in_4bit": False,
        "device_map": None,
    },
    {
        "name": "FP16",
        "dtype": torch.float16,
        "load_in_8bit": False,
        "load_in_4bit": False,
        "device_map": None,
    },
    {
        "name": "INT8",
        "dtype": torch.float16,
        "load_in_8bit": True,
        "load_in_4bit": False,
        "device_map": "auto",
    },
    {
        "name": "INT4",
        "dtype": torch.float16,
        "load_in_8bit": False,
        "load_in_4bit": True,
        "device_map": "auto",
    },
]


def build_ids(tokenizer, seq_len, batch_size=1):
    chunk = tokenizer(
        NATURAL_TEXT,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[0]
    parts = []
    total = 0
    while total < seq_len:
        parts.append(chunk)
        total += chunk.numel()
    ids = torch.cat(parts)[:seq_len].unsqueeze(0)
    if batch_size > 1:
        ids = ids.repeat(batch_size, 1)
    return ids


def load_model(model_name, quant_config):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token

    # FP32 / FP16 path
    if not quant_config["load_in_8bit"] and not quant_config["load_in_4bit"]:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=quant_config["dtype"],
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=quant_config["dtype"],
            )
        model.eval().to(DEVICE)
        return tokenizer, model

    # bitsandbytes quantized path
    from transformers import BitsAndBytesConfig

    if quant_config["load_in_8bit"]:
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=quant_config["device_map"],
            torch_dtype=torch.float16,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=quant_config["device_map"],
            dtype=torch.float16,
        )

    model.eval()
    return tokenizer, model


def get_input_device(model):
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        first_device = list(model.hf_device_map.values())[0]
        return first_device
    return DEVICE


def measure_model_memory_gb(model):
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total / (1024 ** 3)


def measure_throughput(model, tokenizer, seq_len, batch_size, decode_steps, warmup_steps):
    input_device = get_input_device(model)
    input_ids = build_ids(tokenizer, seq_len, batch_size).to(input_device)

    fixed_token = tokenizer.eos_token_id or 0
    next_ids = torch.full(
        (batch_size, 1), fixed_token, dtype=torch.long, device=input_device,
    )

    # Warmup
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        for _ in range(warmup_steps):
            out = model(
                input_ids=next_ids,
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            pkv = out.past_key_values

    del out, pkv
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # TTFT — timed prefill
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    # Decode loop
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    decode_start = time.perf_counter()
    cur = next_token
    with torch.inference_mode():
        for _ in range(decode_steps):
            out = model(
                input_ids=cur,
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            pkv = out.past_key_values
            cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    decode_total_ms = (time.perf_counter() - decode_start) * 1000.0

    decode_step_ms = decode_total_ms / decode_steps
    total_tokens = batch_size * decode_steps
    total_throughput = total_tokens / (decode_total_ms / 1000.0)
    per_request_throughput = total_throughput / batch_size

    del out, pkv, cur, next_token, input_ids, next_ids
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "ttft_ms": ttft_ms,
        "decode_step_ms": decode_step_ms,
        "decode_total_ms": decode_total_ms,
        "total_throughput_tok_s": total_throughput,
        "per_request_tok_s": per_request_throughput,
    }


def measure_perplexity(model, tokenizer, seq_len=512):
    input_device = get_input_device(model)
    input_ids = build_ids(tokenizer, seq_len, batch_size=1).to(input_device)

    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False, return_dict=True)
        logits = out.logits.float()

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    loss = torch.nn.CrossEntropyLoss()(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    return math.exp(loss.item())


def measure_peak_memory_gb():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    return 0.0


def run_profile(model_name, seq_lens, batch_sizes, decode_steps, warmup_steps):
    rows = []
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")

    for quant in QUANTIZATION_CONFIGS:
        qname = quant["name"]
        print(f"\n--- {qname} ---")

        try:
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            t_load = time.perf_counter()
            tokenizer, model = load_model(model_name, quant)
            load_time_s = time.perf_counter() - t_load

            model_mem_gb = measure_model_memory_gb(model)
            print(f"  model memory: {model_mem_gb:.3f} GB  load: {load_time_s:.1f}s")

            # Perplexity (once per quantization)
            ppl = measure_perplexity(model, tokenizer, seq_len=512)
            print(f"  perplexity (seq=512): {ppl:.4f}")

            # Sweep: seq_len x batch_size
            oom_for_seq = {}

            for seq_len in seq_lens:
                for batch_size in batch_sizes:
                    # Skip if OOM already hit for this seq_len
                    if oom_for_seq.get(seq_len, False):
                        rows.append({
                            "model": model_name,
                            "quantization": qname,
                            "seq_len": seq_len,
                            "batch_size": batch_size,
                            "decode_steps": decode_steps,
                            "model_memory_gb": round(model_mem_gb, 4),
                            "peak_memory_gb": None,
                            "ttft_ms": None,
                            "decode_step_ms": None,
                            "total_throughput_tok_s": None,
                            "per_request_tok_s": None,
                            "perplexity": round(ppl, 4),
                            "status": "skipped_oom",
                            "error": "Skipped after OOM",
                        })
                        continue

                    try:
                        if DEVICE == "cuda":
                            torch.cuda.reset_peak_memory_stats()

                        metrics = measure_throughput(
                            model, tokenizer, seq_len, batch_size,
                            decode_steps, warmup_steps,
                        )
                        peak_mem = measure_peak_memory_gb()

                        row = {
                            "model": model_name,
                            "quantization": qname,
                            "seq_len": seq_len,
                            "batch_size": batch_size,
                            "decode_steps": decode_steps,
                            "model_memory_gb": round(model_mem_gb, 4),
                            "peak_memory_gb": round(peak_mem, 4),
                            "ttft_ms": round(metrics["ttft_ms"], 3),
                            "decode_step_ms": round(metrics["decode_step_ms"], 3),
                            "total_throughput_tok_s": round(metrics["total_throughput_tok_s"], 2),
                            "per_request_tok_s": round(metrics["per_request_tok_s"], 2),
                            "perplexity": round(ppl, 4),
                            "status": "ok",
                            "error": "",
                        }
                        rows.append(row)

                        print(
                            f"  seq={seq_len} bs={batch_size}: "
                            f"tput={metrics['total_throughput_tok_s']:.1f} tok/s  "
                            f"step={metrics['decode_step_ms']:.2f} ms  "
                            f"peak={peak_mem:.2f} GB"
                        )

                    except RuntimeError as e:
                        msg = str(e)
                        is_oom = "out of memory" in msg.lower()
                        print(f"  seq={seq_len} bs={batch_size}: {'OOM' if is_oom else 'FAIL'}")

                        rows.append({
                            "model": model_name,
                            "quantization": qname,
                            "seq_len": seq_len,
                            "batch_size": batch_size,
                            "decode_steps": decode_steps,
                            "model_memory_gb": round(model_mem_gb, 4),
                            "peak_memory_gb": None,
                            "ttft_ms": None,
                            "decode_step_ms": None,
                            "total_throughput_tok_s": None,
                            "per_request_tok_s": None,
                            "perplexity": round(ppl, 4),
                            "status": "oom" if is_oom else "fail",
                            "error": msg[:200],
                        })

                        gc.collect()
                        if DEVICE == "cuda":
                            torch.cuda.empty_cache()

                        if is_oom:
                            oom_for_seq[seq_len] = True

        except Exception as e:
            print(f"  LOAD FAIL: {e}")
            for seq_len in seq_lens:
                for batch_size in batch_sizes:
                    rows.append({
                        "model": model_name,
                        "quantization": qname,
                        "seq_len": seq_len,
                        "batch_size": batch_size,
                        "decode_steps": decode_steps,
                        "model_memory_gb": None,
                        "peak_memory_gb": None,
                        "ttft_ms": None,
                        "decode_step_ms": None,
                        "total_throughput_tok_s": None,
                        "per_request_tok_s": None,
                        "perplexity": None,
                        "status": "load_fail",
                        "error": str(e)[:200],
                    })
        finally:
            try:
                del model, tokenizer
            except Exception:
                pass
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    return rows


def main():
    models = ["gpt2", "gpt2-medium"]
    seq_lens = [128, 512]
    batch_sizes = [1, 2, 4, 8, 16]
    decode_steps = 32
    warmup_steps = 8

    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "models": models,
        "seq_lens": seq_lens,
        "batch_sizes": batch_sizes,
        "decode_steps": decode_steps,
        "warmup_steps": warmup_steps,
        "quantizations": [q["name"] for q in QUANTIZATION_CONFIGS],
    }

    print(json.dumps(metadata, indent=2))

    all_rows = []
    for model_name in models:
        rows = run_profile(model_name, seq_lens, batch_sizes, decode_steps, warmup_steps)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    out = os.path.join(RESULTS_DIR, "quantization_results.csv")
    df.to_csv(out, index=False)

    with open(os.path.join(RESULTS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    ok = df[df["status"] == "ok"]
    if len(ok) > 0:
        summary = ok.groupby(["model", "quantization"]).agg({
            "model_memory_gb": "first",
            "perplexity": "first",
            "total_throughput_tok_s": "max",
            "peak_memory_gb": "max",
        }).reset_index()
        summary.columns = [
            "model", "quantization", "model_mem_gb",
            "perplexity", "peak_throughput", "peak_memory_gb",
        ]
        print(summary.to_string(index=False))

    print(f"\nSaved: {out}")
    print(f"Total rows: {len(df)} ({len(ok)} ok)")


if __name__ == "__main__":
    main()
