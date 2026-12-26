# Apple Silicon compile tradeoff

## Why

mflux wraps `Flux2Klein._predict` (and Z-Image's `_predict`, behind the same
chip check) in `mx.compile(predict)` on **most** Apple Silicon chips. The exact gate (`mflux/utils/apple_silicon.py` +
`mflux/models/flux2/variants/txt2img/flux2_klein.py:278-281`):

```python
if AppleSiliconUtil.is_m1_or_m2():   # base + Pro M1/M2 (not Max/Ultra)
    return predict                    # eager
return mx.compile(predict)            # compiled
```

`is_m1_or_m2()` returns True when the chip brand-string is "Apple M1" or
"Apple M2" *and* contains neither "Max" nor "Ultra". So M1 Pro and M2 Pro
both fall on the eager side:

| Chip | Vanilla mflux `_predict` |
|---|---|
| Apple M1 (base), Apple M2 (base) | **eager** |
| M1 Pro, M2 Pro | **eager** |
| M1 Max / Ultra, M2 Max / Ultra | compiled |
| All M3* / M4* / M5* | compiled |

`mx.compile` traces the Python function once; subsequent calls reuse the compiled
graph. This means Python-side gating logic in our predict closure would NOT run
after step 1.

To keep TeaCache's gating live, `mlx-teacache` replaces `flux._predict` with an
**uncompiled** eager-Python closure. Base and Pro M1/M2 already run mflux's
eager path, so nothing changes there. On M1/M2 Max and Ultra and on every M3
and newer chip, mflux compiles `_predict` and the wrapper gives that up.

On an M1 Max the measured cost of giving it up is nil. The v0.12.0 bench
reports for the 50-step CFG recipes time the wrapper with its gate turned off
against vanilla mflux (`compile_avoidance_ratio` in
`_artifacts/v0.12.0_bench_klein_base_4b.json` and
`_artifacts/v0.12.0_bench_klein_base_9b.json`): 1.01× on Klein base 4B, which
is noise, and a small 1.02× on Klein base 9B. The eager path was no slower, and
nearly all of the speedup on those recipes comes from skipped steps. Reports
from the current script call this field `vanilla_over_nogate_ratio`. Both
records are clean-tree runs at ec4d110 with no date field and no MLX version
(MLX 0.31.2 per the lock file at ec4d110; the date comes from their chunk
timestamps). M3 and
newer chips have not been measured here.

For FLUX.2 Klein at the distilled 4-8 step defaults the gate does not fire at
all, so Klein 4B/9B with mlx-teacache is roughly neutral against vanilla. On
base and Pro M1/M2 it adds only the gate's per-step overhead; on the other
chips any difference comes from running eager instead of compiled.

## M5 specifically: Neural Accelerators

The M5 generation (October 2025+) adds dedicated matrix-multiplication hardware
("Neural Accelerators") to each GPU core, analogous to NVIDIA's tensor cores.
MLX dispatches onto them through Metal 4 `TensorOps`. **Neural Accelerators are
only available via the compiled (TensorOps) path** — our eager wrapper falls
back to MLX's general matmul kernels. Combined with Apple's claimed 4× AI compute
boost on M5 vs M4, the compile-loss tax may be large enough on M5 that the net
speedup approaches 1.0× (i.e., no speedup vs vanilla). Output correctness is
preserved on M5 — only value proposition shrinks. Requires macOS 26.2+ for MLX
to use Neural Accelerators.

References: [Apple ML Research — Exploring LLMs with MLX and the M5 GPU](https://machinelearning.apple.com/research/exploring-llms-mlx-m5), Apple M5 announcement (Oct 2025).

## What to measure on your hardware

```python
import time
import mlx.core as mx
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mflux.models.common.config.model_config import ModelConfig
from mlx_teacache import apply_teacache

flux = Flux2Klein(quantize=4, model_config=ModelConfig.flux2_klein_4b())

ARGS = dict(seed=42, prompt="a red apple",
            num_inference_steps=25, height=512, width=512, guidance=1.0)

def time_it():
    start = time.perf_counter()
    flux.generate_image(**ARGS)
    mx.eval(mx.zeros(1))
    return time.perf_counter() - start

vanilla = time_it()
with apply_teacache(flux, rel_l1_thresh=0.25):
    teacache = time_it()
print(f"vanilla: {vanilla:.2f}s  teacache: {teacache:.2f}s  speedup: {vanilla/teacache:.2f}×")
```

If `vanilla/teacache > 1.0` on your hardware, mlx-teacache helps. Otherwise file an
issue with your timings.

The snippet above is a quick single-shot sanity check, not a submission-quality
measurement — it runs one vanilla and one wrapped generation back to back in the
same process, with no warmup and no repetition. For timings you want to report
in an issue or a PR, follow the protocol below.

## Benchmark protocol for community numbers

This is the standard we ask for when a submitted number is going to be compared
against the numbers already on the [benchmarks page](benchmarks.md) or in `COMPARISON.md`. It applies
whether you use `scripts/bench_speedup.py` or your own timing harness.

- Report the environment: chip (`sysctl -n machdep.cpu.brand_string`), macOS
  version, Python version, and the installed `mlx`, `mflux`, and `mlx-teacache`
  versions, plus the dtype and quantization bits used for the run.
- Isolate each condition in its own process. Run vanilla and wrapped
  generations as separate process invocations, not back to back in one
  interpreter, so a compiled graph or a warm allocator from one condition
  cannot bias the other's timing.
- Discard a warmup repetition. The first generation in a process pays for
  Metal shader compilation and disk-cache population; discard its timing and
  measure only the repetitions after it.
- Time at least 3 repetitions per condition and report the median and the
  minimum. A single timing is noise: the median reflects the typical case,
  the minimum is the least affected by background load on the host.
- Record computed vs. skipped step counts alongside the timing, so a reader
  can tell whether an improvement comes from step-skipping or from
  `mx.compile` avoidance (see "Why" above); the two mechanisms are separate
  and a submitted number should attribute to the right one.
- Use one shared recipe across every condition being compared: identical
  prompt, seed, step count, guidance, and image dimensions. Changing any of
  these between the vanilla and wrapped runs invalidates the comparison.
- Run on mains power with a charger that can out-supply the GPU load, and
  start with the battery near full. A low-wattage brick (a 35 W adapter, say)
  lets the battery drain under a sustained generation load, and macOS starts
  throttling as it drops; timings taken on a draining battery are not
  comparable to timings taken on a fully powered machine. Check
  `pmset -g ac` for the adapter wattage and `pmset -g batt` before a run, and
  discard any repetition during which the battery fell into low-power
  territory.

`scripts/bench_speedup.py` in this repo follows much of this protocol. Every
(variant, condition, repetition) triple runs in its own subprocess, which
generates a discarded 4-step image before the timed one. Its report lists each
repetition's seconds and skip counts, the per-condition median, the chip, the
OS, and the `mlx`, `mflux` and `mlx-teacache` versions. It does not report the
minimum or the Python version, and it does not check the power supply. Its
seconds are not comparable with the published ones, which were timed
[another way](benchmarks.md#reproduce-a-row). Use it, or match its methodology,
when submitting a number for a variant already in this repo.

## Future: compile-friendly gating

Investigate splitting `_predict` so the body-only computation can stay compiled
while gating runs in eager Python. It adds complexity and is not yet
implemented. On M5 specifically this is the only realistic path to keep the
Neural Accelerator fast path engaged — see ROADMAP.md "Compile-friendly gating"
for the design sketch.
