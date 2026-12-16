# FALCON.rs - FLOOR_TIER

The floor tier is the weakest machine FALCON promises to serve:
4 GB RAM, dual-core, no GPU, CPU only. This file records the
repeatable harness that checks that promise and the numbers it
produced. Nothing here is estimated: every number comes from
the run listed below, on the machine listed below, under the
limits listed below.

## The harness

`scripts/floor-tier.sh` runs one greedy generation with the
real binary and the real 0.5B model, under floor limits, and
prints `floor_*` key=value lines a ledger can record:

- Limits, best available first, always labelled in the output:
  `systemd-run --user --scope` with `MemoryMax=3584M` and
  `CPUQuota=200%` (real cgroup caps) plus `taskset` pinning
  when present. Where there is no user systemd bus, it falls
  back to `taskset` pinning for CPU and a `prlimit --as`
  virtual-memory guard, and says plainly that memory is
  measured, not cgroup-enforced. With neither tool it runs on
  thread flags alone and says so.
- The model file is read-only. All state (config, registry,
  run history) goes to a throwaway directory that is deleted
  on exit: `FALCON_DATA_DIR`, a throwaway `HOME`, and throwaway
  XDG dirs, because older binaries ignore the env var and
  write history under `~/.local/share/falcon` directly. Live
  registry and live run history are never the target.
- It records exit code, wall time, peak RSS (the process
  `VmHWM`, sampled while it runs), load time, time to first
  token, and tokens/s from the binary's own `--timing` block.
  Exit is nonzero, with stderr shown, when the binary or model
  is missing, the run fails, no text comes out, or timing is
  absent. It never downloads a model.
- Defaults: context 2048, 64 generated tokens, 2 inference
  threads and 2 batch threads, GPU layers 0, greedy sampling,
  prompt "The capital of France is". Every knob has an
  environment override (`FALCON_FLOOR_*`); see the script
  header.

## First recorded run (2026-12-15, VM proxy)

Labelled honestly: this is the build VM under caps, not floor
hardware. The VM has 4 vCPUs and about 8 GiB RAM, other work
was running on it, and there is no user systemd bus in this
environment, so the fallback path was used. CPU was pinned to
2 cores for real; memory was measured under a 3584 MiB
virtual-memory guard, not enforced by a cgroup. Disk is the
VM's, not an HDD. Treat the numbers as "the floor shape fits
and runs", not as floor performance.

- Binary: `target/release/falcon`, falcon 0.1.0, built
  2026-12-11. Model: `qwen2.5-0.5b-instruct-q4_k_m.gguf`,
  491,400,032 bytes, read-only from the live models dir.
- Mode: fallback, `taskset 0-1` plus `prlimit --as=3584M`.
  Memory enforced: no. CPU enforced: yes, pinning.
- Result: pass, real text out ("Paris. It is the largest
  city in Europe..."), exit 0.
- Peak RSS: 589,924 KiB (about 576 MiB). That is the number
  that matters for the 4 GB promise: the 0.5B model at 2048
  context, 2 threads, sits well inside it, with room for the
  OS and the GUI beside it. It is one sample, not a ceiling.
- Load time: 2.93 s. Time to first token: 0.79 s.
- Generation: 3.7 tokens/s over 64 tokens, wall 21.6 s.
  Slow, and the shared VM is part of that story; a quiet
  dual-core machine may do better or worse. Do not quote
  3.7 tokens/s as a floor-tier figure.
- Live state check: registry and run history checksums were
  identical before and after this run.

One disclosure from building the harness: the first attempt
redirected state with `FALCON_DATA_DIR` and the config file
only, and the 2026-12-11 binary ignored both for run history,
so one floor run record (64 tokens, completed) was appended
to the live `runs.jsonl`. The throwaway `HOME` redirect above
is the fix, verified by checksum on the recorded run. The
stray record was left in place rather than edited out of live
history to hide it.

## What this proves, and what it does not

Proves: the current binary loads and generates with the 0.5B
model when pinned to 2 cores and 2 threads, at about 576 MiB
peak RSS, and the harness is repeatable per version.

Does not prove: cgroup `MemoryMax` behaviour (no user bus
here; needs a session with one, or the ThinkPad), planner
refusal or swap behaviour under a real memory cap, HDD load
times, GUI frame cost under the cap, or anything about a real
4 GB dual-core machine. Those stay open until run on hardware
that matches, and this file gets a new row when they are.

## Re-running

```sh
scripts/floor-tier.sh                 # defaults above
FALCON_FLOOR_MEM_MB=3072 scripts/floor-tier.sh
scripts/floor-tier.sh ./target/release/falcon /path/to/model.gguf
```

Record the `floor_*` lines in the version ledger next to the
mode line. A run whose mode says memory was not enforced must
never be recorded as a memory-cap pass.
