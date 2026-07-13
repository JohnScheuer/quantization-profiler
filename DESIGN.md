# Design — quantization-profiler

For findings and usage, see [README.md](README.md).

---

## Objective

Measure the real tradeoffs of quantization in LLM inference:

- throughput
- decode step latency
- model memory
- peak memory
- perplexity

The goal is to determine whether lower precision actually improves
serving performance on consumer GPU hardware.

---

## Architecture

    ┌────────────────────────────────────────────┐
    │              Model Loading                  │
    │  GPT-2 / GPT-2-medium                       │
    │  FP32 / FP16 / INT8 / INT4                 │
    └───────────────────┬────────────────────────┘
                        │
                        ▼
    ┌────────────────────────────────────────────┐
    │         Perplexity Measurement              │
    │  Full forward pass at seq_len=512           │
    │  Cross-entropy over shifted logits          │
    └───────────────────┬────────────────────────┘
                        │
                        ▼
    ┌────────────────────────────────────────────┐
    │         Throughput Benchmark                │
    │  KV-cache decode loop                       │
    │  batch sizes: 1, 2, 4, 8, 16               │
    │  seq lens: 128, 512                        │
    │  decode steps: 32                           │
    └───────────────────┬────────────────────────┘
                        │
                        ▼
    ┌────────────────────────────────────────────┐
    │         Results Collection                  │
    │  ttft_ms, decode_step_ms                    │
    │  total_throughput_tok_s                     │
    │  per_request_tok_s                          │
    │  model_memory_gb                            │
    │  peak_memory_gb                             │
    │  perplexity                                 │
    └───────────────────┬────────────────────────┘
                        │
                        ▼
    ┌────────────────────────────────────────────┐
    │         Plot Generation                     │
    │  throughput scaling                         │
    │  memory/perplexity summary                  │
    │  tradeoff plots vs FP32                     │
    └────────────────────────────────────────────┘

---

## Quantization Modes

### FP32
Reference baseline.
Highest memory usage, numerically most stable.

### FP16
Half precision.
Expected to:
- reduce memory by ~50%
- improve throughput via tensor core use

### INT8
bitsandbytes 8-bit quantization.
Expected to reduce memory substantially.
Throughput depends heavily on kernel efficiency and hardware generation.

### INT4
bitsandbytes NF4 quantization with double quantization.
Expected to minimize memory while preserving perplexity reasonably well.

---

## Key Design Decisions

### Why KV-cache decode benchmark?
Real inference serving uses KV-cache during decode.
Benchmarking without KV-cache would exaggerate compute costs and not represent production serving.

### Why include batch size sweep?
Quantization may not help **single-stream latency** but can still improve **system capacity**
by reducing memory enough to allow larger batch sizes. The batch sweep captures that effect.

### Why use perplexity instead of task accuracy?
Perplexity is:
- model-agnostic
- cheap to compute
- sensitive to quantization damage

It provides a fast quality proxy without needing downstream task datasets.

### Why GPT-2 and GPT-2-medium?
- fit comfortably on RTX 2070
- cover small and medium model scales
- are widely supported by bitsandbytes
- fast enough to benchmark across many configurations

### Why seq_len = 128 and 512?
These cover:
- short-context serving
- medium-context serving

Enough to expose memory and throughput tradeoffs without making the sweep too slow.

---

## Metrics

### model_memory_gb
Raw model parameter + buffer footprint in memory.

### peak_memory_gb
Peak allocated memory during benchmark, including temporary activations and KV-cache.

### ttft_ms
Time-to-first-token: prompt prefill + first decode token.

### decode_step_ms
Average time per decode step.

### total_throughput_tok_s
Total tokens per second across the whole batch:

    batch_size × decode_steps / decode_total_seconds

### per_request_tok_s
Throughput experienced by one request:

    total_throughput_tok_s / batch_size

### perplexity
Computed from shifted logits over a sequence of length 512.

---

## Expected vs Observed Behavior

### Expected
- FP16 faster than FP32
- INT8/INT4 smaller than FP16
- INT8/INT4 maybe faster if memory bound

### Observed on RTX 2070
- FP16 faster than FP32: yes
- INT8/INT4 lower memory: yes
- INT8/INT4 faster: no
- INT8 throughput particularly poor

This indicates that quantization kernel overhead dominates on this hardware/model regime.

---

## File Structure

    quantization-profiler/
    ├── quantization_profiler.py     # Main sweep
    ├── plot_quantization.py         # Visualization
    ├── README.md
    ├── DESIGN.md
    ├── LICENSE
    ├── requirements.txt
    ├── results/
    │   ├── quantization_results.csv
    │   ├── quantization_summary.csv
    │   └── metadata.json
    └── plots/
        ├── gpt2_throughput_vs_batch.png
        ├── gpt2-medium_throughput_vs_batch.png
        ├── quantization_summary.png
        └── quantization_tradeoffs.png
