# Phase 4 baseline

Measured on 2026-12-02, after the real-model test. These are the first
real numbers for FALCON; earlier reports carried no benchmarks because
no GGUF file existed on the machine.

## Setup

- Machine: this VM, AMD EPYC 9D25, 4 vCPUs, 7.7 GiB RAM, no GPU,
  Ubuntu 24.04.5 LTS. Not the target ThinkPad; treat the numbers as a
  VM baseline, not a ThinkPad promise.
- Build: debug (`cargo build -p falcon-cli`), binary run directly, not
  through `cargo run`.
- Model: Qwen/Qwen2.5-0.5B-Instruct-GGUF,
  `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491,400,032 bytes (468.64 MiB),
  GGUF v3, architecture qwen2, file type 15 (Q4_K_M), context 32768.
- Prompt: "The capital of France is", default sampling, context 4096.
- Method: wall time with `time.monotonic()` around the process; peak
  RSS from `getrusage(RUSAGE_CHILDREN)`. Generation time is total run
  time minus load-only time. Tokens/s is checked two ways: the
  16-token to 64-token delta and the 64-token run alone. Both runs
  ended mid-sentence, so both generated their full token budget and
  stopped on `max_tokens`, not on EOS.

## Numbers

| What | Measured |
| --- | --- |
| Model load (`falcon models load`, incl. unload) | 0.62 s wall |
| Prompt + 16 tokens (`falcon run`, total) | 1.86 s wall |
| Prompt + 64 tokens (`falcon run`, total) | 5.67 s wall |
| Generation, 16 tokens (total minus load) | 1.24 s |
| Generation, 64 tokens (total minus load) | 5.05 s |
| Throughput, 16 -> 64 token delta | 12.6 tokens/s |
| Throughput, 64-token run | 12.7 tokens/s |
| Peak RSS, load | 560 MiB |
| Peak RSS, run | 605 MiB |

## What the model actually said

With 32 tokens: " Paris. It is located in the center of the country,
in the eastern part of the region of Burgundy. The capital of France
is a city-state and" (cut off at the token limit).

With 64 tokens: " Paris. It is a city in the heart of the French
countryside, surrounded by the Seine River on three sides and a
mountain range on the east side. Paris has been a capital since 915 AD
when Charles Martel decided to establish it as the capital of his new
kingdom. In 862" (cut off at the token limit).

Coherent English, wrong facts (a 0.5B model guessing). The text is
real model output, not a template.

## Limits of these numbers

- Debug build. A release build will be faster; re-measure before
  quoting these anywhere.
- One model, one prompt, one machine. No prompt-processing split
  (the prompt is 6 tokens, so it barely matters here).
- RAM was not tight on this VM (605 MiB peak against ~2 GiB
  available). The 16 GiB ThinkPad has far more headroom, but its CPU
  is slower per core than this EPYC, so tokens/s there will differ.
- The `falcon models load` time above is the one-shot CLI load;
  persistent serving (Phase 9) loads once and reuses the model.
