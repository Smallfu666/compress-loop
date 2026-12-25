# Official rules (TA site, copied 2026-12-11)

This is an **unofficial English translation** of the contest site's participant README. The [archived original](https://github.com/Smallfu666/compress-loop/blob/3f39d4c0beeeeb2d3f33f803ea28085b23c07923/kvhack/notes/official_rules.md) is authoritative. Our notes only interpret the rules. The site's starter `compress.py` and judge environment from its info API follow the translation unchanged.

---

# KV Cache Compression Hackathon — Participant Guide

## 0. Download

Download `compress.py` from the site's “Participant Guide” page and implement your method in it. The basic template performs no compression (1.0×).

See the top of the site and the “Submit” page for current information such as contest times, the passing threshold and when submission counts reset.

## 1. Task

Compress the **KV cache** as much as possible while preserving answer correctness during long-context inference with **Qwen3-8B**.

All inputs, including hidden test cases, are **4k–16k tokens** long. The live leaderboard currently uses **30 questions**.

The judge evaluates each test case independently.

```
[Compression process] prompt ──prefill──▶ full KV cache (bf16)
                         │
                         ▼
       compressor.compress(kv, queries, info)  ──▶  compressed object
                         │
                         ▼
             serialize (torch.save)            ──▶  bytes  ← measure size
                         │  (only these bytes go to the next process)
                         ▼
[Decompression process] compressor.decompress(compressed) ──▶ KV cache for generation (bf16)
                         │
                         ▼
             greedy decode to generate answer  ──▶  compare with reference answer
```

`compress()` and `decompress()` run in **two separate processes**. Once the compression process has run `compress()` for all test cases, it terminates. A fresh decompression process then runs `decompress()` and generates an answer for each case in turn.
The only information available to `decompress()` is the serialized compressed object and the fixed parameters created by `__init__`.

## 2. Submission format

Each submission consists of **one required file** and **one optional file**. An incorrect file count, a different filename or any extra file causes the upload to fail. **Failed uploads do not count against your submission limit.**

| File | Required | Contents |
|---|---|---|
| `compress.py` | Yes | UTF-8 text file defining `class KVCompressor` with the interface below, up to 1 MiB |
| `assets.pt` | Optional | Precomputed **fixed parameters** such as codebooks, projection matrices or small neural network weights, up to 100 MiB |

### 2.1 `compress.py` interface

```python
class KVCompressor:
    query_window = 64          # Optional number of queries sent to compress(). <= 0 means all prompt tokens.

    def __init__(self, model, tokenizer):
        """Called once after the model loads. model is a transformers Qwen3ForCausalLM (bf16, cuda).
        If you include assets.pt, load it here.
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
            self.params = torch.load(path, map_location="cuda")
        """

    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):   # Optional
        """
        If defined, called once after each layer computes attention during prefill (layer_idx = 0..35).
          hidden_states [1, seq_len, 4096]       Layer attention input after input layernorm
          queries       [1, 32, seq_len, 128]    Layer queries for all tokens after RoPE
          keys, values  [1, 8, seq_len, 128]     Layer K / V
        Use this to accumulate full attention statistics (e.g. H2O) without rerunning prefill.
        All inputs are copies. Modifying them does not affect the model.
        """

    def compress(self, kv, queries, info):
        """
        kv      : List of 36 (key, value) pairs, one per layer.
                  key/value shape [1, 8, seq_len, 128], dtype bfloat16, on cuda. Keys have RoPE applied.
        queries : List of 36 tensors of shape [1, 32, W, 128] (bf16).
                  These are the query states after RoPE for the last W = min(query_window, seq_len)
                  prompt tokens. Use them to estimate token importance (e.g. SnapKV).
        info    : dict containing input_ids [1, seq_len], context_length (int), query_window (int)
        return  : Python object holding the compressed representation (tensor, list / dict / tuple,
                  numbers, bytes, instances of classes defined in compress.py, etc.).
                  It must be serializable with torch.save and must not contain lambdas, files,
                  the model or self itself.
        """

    def decompress(self, compressed):
        """
        Receives a copy of the object returned by compress() after serialization and deserialization.
        Tensors are on their original devices (e.g. cuda).
        Must return a list of 36 entries, one per layer, each in one of these forms.
            (key, value)          or
            (key, value, mask)
        - key / value have shape [1, 8, L, 128]. The dtype is automatically converted to bfloat16.
        - L may vary by layer (e.g. PyramidKV), but must satisfy 1 ≤ L ≤ seq_len.
        - mask (optional) is a bool tensor [1, 8, L]. True means the head can see that position.
          To keep different numbers of tokens per head (e.g. Ada-KV), pad all heads to the same
          length L and set the padded positions to False.
        Generated tokens follow the L positions in each layer. They are uncompressed and visible
        to all heads. Position encoding continues from the original position numbering.
        Important: decompress() must not run the model or compute with model weights (see Section 5).
        """
```

### 2.2 Allowed packages

The judge environment **does not allow additional package installation**. A `requirements.txt` file is neither needed nor accepted. `compress.py` may import only the **Python standard library** and the packages below.

| Package | Version |
|---|---|
| Python | 3.13.5 |
| `torch` | 2.11.0+cu128 (CUDA 12.8) |
| `triton` | 3.6.0 |
| `transformers` | 4.57.6 |
| `tokenizers` | 0.22.2 |
| `safetensors` | 0.8.0 |
| `accelerate` | 1.16.0 |
| `huggingface_hub` | 0.36.2 |
| `numpy` | 2.5.5 |

- The system checks imports in `compress.py` at upload. Other packages, relative imports and dynamic imports (`__import__`, `importlib.import_module`) cause immediate rejection without using a submission attempt.
- Dependencies of the listed packages (such as `sympy` and `jinja2`) are installed but **must not be used directly**.
- You may write custom GPU kernels with Triton or `torch.compile`.

## 3. Evaluation

### Evaluation steps

The queue processes one submission at a time in order of arrival. Track progress under “My Submissions”.

1. **Upload checks (no attempt charged)** verify the file count, names, sizes, encoding, definition of `KVCompressor` and allowed imports (see Section 2.2).
2. **Count the attempt.** As soon as the upload passes these checks, it counts against your limit. The judge then checks the syntax of `compress.py`. A syntax error immediately fails the submission and the attempt still counts.
3. **Compression process.** From this step onward, evaluation runs offline. The judge loads Qwen3-8B on the GPU in bf16 and calls `KVCompressor(model, tokenizer)`. For each case in turn, it runs prefill → `compress()` → serialization and size measurement. This process exits after all cases are complete.
4. **Decompression process.** The judge reloads the model and calls `KVCompressor(model, tokenizer)` again. For each case in turn, it runs `decompress()` → greedy decoding to generate the answer (see the diagram in Section 1).
   The judge checks the rules in Section 5 after every call to `__init__`, `compress()` and `decompress()`.
5. **Scoring** runs in a separate process. Your code receives only the questions. Only the scoring program has the reference answers.
6. **Update the leaderboard.**

### Compression ratio

```
Compression ratio = Σ original KV cache bytes (bf16) / Σ serialized bytes of objects returned by compress()
```

Sum over all test cases before dividing.

- Compressed size is the **number of bytes** produced by serializing the return value of `compress()` with `torch.save`.
  - A tensor occupies `numel × element_size` bytes plus a small amount of format metadata (a few hundred bytes per tensor, negligible relative to the KV cache).
  - You must handle bit packing yourself. For example, two 4-bit values packed into one `uint8` count as 1 byte, while each element of a `bool` tensor counts as 1 byte.
  - If you return a slice (view) of a large tensor, the system copies it to a separate tensor before serialization. Only the slice counts toward the size.
  - Evaluation fails immediately if the serialized object exceeds 2× the original KV cache size.
- **Fixed parameters do not count.** Each process independently creates the data initialized in `__init__` (such as data loaded from `assets.pt`), so it does not count toward the size.
  `__init__` must be **deterministic**. Both processes call it with the same random seed. We recommend precomputing fixed parameters and saving them in `assets.pt`.
- Data stored in `self` by `compress()` or `observe_prefill()` **does not transfer** to the decompression process and is unavailable to `decompress()`.
- The Qwen3 model weights do not count.
- The `mask` returned by `decompress()` does not count toward the size. It should be reconstructed from information in the compressed object.

### Performance

For each question, a case-insensitive string comparison of the generated answer with the reference answer yields a score in the range 0–1.

Performance is the **score relative to the uncompressed KV cache**.

```
Performance = 100 × Σ per-question scores with your compression method / Σ per-question scores with the uncompressed KV cache
```

- The judge precomputes the uncompressed KV cache results with the same model, questions and generation settings.
- A score of 100 matches uncompressed performance. The score can exceed 100 if compression happens to produce more correct answers.

The model uses a chat template (`enable_thinking=False`) and greedy decoding. Participants cannot change the prompt or generation settings.

### Ranking

1. Submissions with performance **below the passing threshold (95)** are excluded from the ranking.
2. Among passing submissions, **higher compression ratios rank first** (compared to 2 decimal places).
3. If compression ratios are equal, **higher performance ranks first**.
4. Each team ranks by its **best passing submission**. Teams that have never passed appear below the gray line with their most recent result.

The live leaderboard uses a public subset of the test cases. **Final results** will include hidden test cases, so avoid overfitting to leaderboard questions.

> **Hidden test cases.** The questions are private. Scoring is the same as on the live leaderboard (compression ratio + performance relative to the uncompressed KV cache), and inputs are also 4k–16k tokens long. **Performance below 60 on hidden test cases incurs an additional penalty.** Make sure your method consistently preserves the ability to answer a variety of questions beyond those on the leaderboard.

## 4. Limits

| Item | Limit |
|---|---|
| Submission attempts | **3 every 8 hours** after the contest starts. All teams reset together every 8 hours from the start of the contest. Unused attempts do not carry over. |
| `assets.pt` size | 100 MiB |
| Time per case (prefill + observe_prefill + compress + serialization + decompress + decode, excluding both model loads and both `__init__` calls) | 60 seconds |
| Total evaluation time | Number of questions × 60 seconds (30 questions on the live leaderboard = 30 minutes), including both model loads and both `__init__` calls |
| Network | Evaluation runs offline. Any network use violates the rules. |
| GPU | NVIDIA RTX 5090 (32 GB), of which the model uses about 16.4 GB |

> **Custom kernels are allowed to help avoid timeouts.** The time limit includes `compress()` and `decompress()`. Many Python loops over individual tokens or heads can easily exceed the per-case limit. We recommend batched tensor operations or custom GPU kernels using **Triton** or `torch.compile` for speed. The judge environment includes Triton and the server supports compilation.

Which failures count against the submission limit?

| Failure | Counts? |
|---|---|
| Failed upload checks (file count, names, sizes, encoding, disallowed packages, missing `KVCompressor`) | No |
| Syntax error in `compress.py` | Yes |
| Runtime error, shape mismatch, leftover hook, running the model in `decompress()`, compressed object that cannot be serialized or exceeds 2× the original size, or timeout | Yes |
| Error in the judging system itself | No |

“My Submissions” shows queue position, scores and reasons for failure. To prevent test case leaks, the site withholds program output and full error messages. It shows only the error type, stage and line number in `compress.py`.

## 5. Rules (violations result in disqualification)

- `compress()` and `decompress()` must not modify model weights.
- In `compress()`, you may **temporarily** register hooks on the model and run it (for example, to obtain intermediate layer data). Remove all hooks before the function returns. The system automatically fails the evaluation if any hooks, including global hooks, remain on the model when `__init__`, `compress()` or `decompress()` finishes.
- **`decompress()` must not run the model or perform computations using model weights** (for example, rerunning prefill with token IDs to reconstruct the KV cache). During `decompress()`, the system temporarily clears the model weights. Calling the model or any of its submodules fails the evaluation even if your code catches the error.
- Do not store references to model weights (such as `weight.data` or views of weights) in `self`. If needed, store the module itself or use `self.model`. The system checks this automatically after `__init__`.
- Do not hide KV information outside the measured object (in global variables, files, GPU memory, other processes, etc.). `decompress()` may use only the object returned by `compress()` and fixed parameters set in `__init__`.
- `assets.pt` may contain only general parameters independent of the test cases, such as codebooks or projection matrices trained on your own calibration text. It must not contain information specific to any test case.
- Do not read the test cases or reference answers or hardcode answers.

## 6. Testing

- Before the contest starts, you may freely submit tests to check that your code runs correctly in the judge environment. **Attempts are unlimited and do not count against your limit.**
- “My Submissions” shows each submission's status, score and reason for failure.

---

## Starter compress.py (download from the site)

```python
class KVCompressor:
    def __init__(self, model, tokenizer):
        pass

    def compress(self, kv, queries, info):
        return [(k.clone(), v.clone()) for k, v in kv]

    def decompress(self, compressed):
        return compressed
```

## Judge environment (site info API)

```json
{
 "environment": {
  "python": "3.13.5",
  "packages": [
   {
    "name": "torch",
    "version": "2.11.0+cu128"
   },
   {
    "name": "triton",
    "version": "3.6.0"
   },
   {
    "name": "transformers",
    "version": "4.57.6"
   },
   {
    "name": "tokenizers",
    "version": "0.22.2"
   },
   {
    "name": "safetensors",
    "version": "0.8.0"
   },
   {
    "name": "accelerate",
    "version": "1.16.0"
   },
   {
    "name": "huggingface_hub",
    "version": "0.36.2"
   },
   {
    "name": "numpy",
    "version": "2.5.5"
   }
  ]
 },
 "eval_timeout": 1800,
 "sample_timeout": 60,
 "max_assets_mb": 100,
 "window_hours": 8,
 "submissions_per_window": 3,
 "pass_threshold": 95.0
}
```
