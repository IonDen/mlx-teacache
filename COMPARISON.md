# Side-by-side: TeaCache off and on

Every picture on this page is the same scene: a woman mid-swing on a tennis court at sunset, one seed, one model at a time. Column A is plain mflux. Column B is the same model wrapped with mlx-teacache. Look at the finished image first, then open a model's page for the step-by-step preview sheets that show which steps got skipped.

Each pair comes from one cold generation per condition, run in its own process, with the model weights and the prompt already loaded before the clock starts. A small preview decoder renders every step so you can watch the image form, and that decoding time is counted in both A's and B's numbers below (each block also shows the speedup with the preview time left out). These are single-run timings, not averages: every model links its own multi-run bench report for the steadier number. The single-run figures come from the run report, `_artifacts/comparison/report.json`, which records MLX 0.32.2, mflux 0.20.0 and the commit of each run but not whether each working tree was clean.

## Test machine

<!-- COMPARISON:machine START -->
Apple M1 Max, 32 GB unified memory, macOS 27.0, Python 3.12.12.
<!-- COMPARISON:machine END -->

Every model draws the same scene with seed 42. The exact prompt each one ran with, and its settings, are on that model's page. Qwen-Image adds its vendor's suggested suffix, `, Ultra HD, 4K, cinematic composition.`, to the prompt. Z-Image is the one model with its own wording: from the shared prompt it drew "flushed cheeks" and "a light sheen of sweat" as red patches and white specks on her face, and TeaCache made them worse. Its prompt asks for a soft warm glow instead, and a negative prompt names those defects.

FLUX.1 [dev] and FLUX.1 Krea [dev] render at 768×1024. FLUX.2 [klein] base 4B and Z-Image render at 864×1152, about one megapixel, in 8-bit weights. FLUX.2 [klein] base 9B runs 8-bit too, but at 576×768: at 864×1152 its first step ran past the limit macOS puts on a single GPU job while the screen is in use, and at 768×1024 its three-step memory probe failed the harness's 20 % host-free check, with other apps open on the Mac at the time. Qwen-Image renders at 672×896, the size its memory probe allowed.

These pairs were rendered before 0.12.0. The run report gives the version string 0.11.1 for FLUX.1 [dev] and Krea, 0.11.2.dev1+g992128837.d20260925 for Klein base 4B, Klein base 9B and Z-Image, and 0.11.2.dev14+gbcaac6f1c.d20260925 for Qwen-Image. A version string is fixed when the package is installed, and its `.d` date suffix marks uncommitted changes at install time. In 0.12.0 the gate stopped pricing an input change smaller than anything in its calibration as almost no change. That only touches the FLUX.2 [klein] base, Z-Image and Qwen-Image B columns, and only on steps whose change falls outside that range: for the Klein base 4B run below, a replay of its gate predicts 10 skipped steps instead of 11. The Z-Image, Klein base 9B and Qwen-Image runs were not traced.

## FLUX.1 [dev]

<!-- COMPARISON:flux1-dev:summary START -->
|  | A: TeaCache off | B: TeaCache on |
|---|---|---|
| Image | ![A: TeaCache off](_artifacts/comparison/flux1-dev/a.jpg) | ![B: TeaCache on](_artifacts/comparison/flux1-dev/b.jpg) |
| Generation | 237.9 s · peak 14.7 GiB | 190.7 s · peak 15.4 GiB · 5 of 25 steps skipped |

On this run: 1.25× faster (1.25× with preview decoding left out) · SSIM 0.84 · multi-run measurement: [bench report](_artifacts/v0.18.0_bench_flux1_dev.json) · [More details →](docs/comparison/flux1-dev.md)
<!-- COMPARISON:flux1-dev:summary END -->

The multi-run bench ([footnote ⁶](docs/benchmarks.md#benchmarks)) measured this variant at 1.30× on mflux 0.24.0 and MLX 0.32.2, all from 6 of 25 skipped steps ([bench report](_artifacts/v0.18.0_bench_flux1_dev.json)). That is under its 1.32× limit (footnote ⁶ has the arithmetic). The wrapper alone gains nothing there: the no-gate run, which computes every step, took the same time as plain mflux (89.46 s both). FLUX.1 has no compiled prediction step, so there's no compile effect to separate out. An older 1.57× from mflux 0.18.0 is above that limit and is kept only as history in the footnote (record `_artifacts/v0.10.0_bench_flux1_dev.json`: no commit or dirty field, no date and no MLX version; its install-time version string names commit 90fca33).

## FLUX.1 Krea [dev]

<!-- COMPARISON:flux1-krea-dev:summary START -->
|  | A: TeaCache off | B: TeaCache on |
|---|---|---|
| Image | ![A: TeaCache off](_artifacts/comparison/flux1-krea-dev/a.jpg) | ![B: TeaCache on](_artifacts/comparison/flux1-krea-dev/b.jpg) |
| Generation | 263.4 s · peak 15.4 GiB | 162.2 s · peak 15.4 GiB · 11 of 28 steps skipped |

On this run: 1.62× faster (1.64× with preview decoding left out) · SSIM 0.87 · multi-run measurement: [bench report](_artifacts/v0.11.0_bench_krea_dev.json) · [More details →](docs/comparison/flux1-krea-dev.md)
<!-- COMPARISON:flux1-krea-dev:summary END -->

[Footnote ⁷](docs/benchmarks.md#benchmarks) gives this variant's multi-run speedup as 1.62×. The 1.62× and the gated run's 1.57× over the no-gate run are both above its 1.56× limit (footnote ⁷), and the record does not say why. The no-gate wrapper's 1.03× over plain mflux is within the rep-to-rep range, and FLUX.1 has no compiled prediction step to avoid. The record, `_artifacts/v0.11.0_bench_krea_dev.json`, notes uncommitted changes (no file list) and has no MLX version or date field; MLX 0.31.2 per the lock file at 040056a. mflux 0.22.0 restored a bias in the model's last layer, which changes FLUX.1's images slightly, so the figure holds for mflux 0.18.0. Footnote ⁷ has the spread of the three TeaCache reps. The single run above skipped 11 of 28 steps, which allows at most about 1.65× (28/17); its 1.62× is under that.

## FLUX.2 [klein] base 4B

<!-- COMPARISON:klein-base-4b:summary START -->
|  | A: TeaCache off | B: TeaCache on |
|---|---|---|
| Image | ![A: TeaCache off](_artifacts/comparison/klein-base-4b/a.jpg) | ![B: TeaCache on](_artifacts/comparison/klein-base-4b/b.jpg) |
| Generation | 612.6 s · peak 14.7 GiB | 483.9 s · peak 12.5 GiB · 11 of 50 steps skipped |

On this run: 1.27× faster (1.27× with preview decoding left out) · SSIM 0.94 · multi-run measurement: [bench report](_artifacts/v0.12.0_bench_klein_base_4b.json) · [More details →](docs/comparison/klein-base-4b.md)
<!-- COMPARISON:klein-base-4b:summary END -->

At its matching 512² recipe, [footnote ³](docs/benchmarks.md#benchmarks) splits this variant's 1.20× multi-run speedup (measured with 0.12.0) into 1.18× from skipped steps and a noise-level 1.01× from avoiding a compiled step (each factor is rounded on its own, so they need not multiply to the 1.20×; skipped steps alone allow 1.19×). The timings hold for mflux 0.18.0, because mflux 0.24.0 changed the default image decode. Plain mflux runs FLUX.2 Klein's prediction step compiled; the wrapper runs it eagerly instead. The record is `_artifacts/v0.12.0_bench_klein_base_4b.json`: clean tree at ec4d110, no date field and no MLX version (MLX 0.31.2 per the lock file at ec4d110; the date comes from its chunk timestamps).

## Z-Image

<!-- COMPARISON:z-image-base:summary START -->
|  | A: TeaCache off | B: TeaCache on |
|---|---|---|
| Image | ![A: TeaCache off](_artifacts/comparison/z-image-base/a.jpg) | ![B: TeaCache on](_artifacts/comparison/z-image-base/b.jpg) |
| Generation | 1024.5 s · peak 14.7 GiB | 767.3 s · peak 14.7 GiB · 14 of 50 steps skipped |

On this run: 1.34× faster (1.34× with preview decoding left out) · SSIM 0.85 · multi-run measurement: [bench report](_artifacts/v0.10.0_bench_z_image.json) · [More details →](docs/comparison/z-image-base.md)
<!-- COMPARISON:z-image-base:summary END -->

[Footnote ⁵](docs/benchmarks.md#benchmarks) measured this variant's 1.31× multi-run speedup as entirely step-skipping: running with the gate off timed at vanilla speed. That multi-run bench, at 512² with the weights loaded lazily, also reports a peak-memory drop from running eagerly instead of compiled. It doesn't show up on this run, where the weights are evaluated before generation starts, so A and B both peak at 14.7 GiB here. The bench record is `_artifacts/v0.10.0_bench_z_image.json`; it has no commit or dirty field, no date and no MLX version, and its install-time version string names commit 90fca33 (MLX 0.31.2 per the lock file at c33e8d5). The multi-run figures were measured on mflux 0.18.0. mflux 0.22.0 moved Z-Image's transformer to bfloat16, which changes its speed and images, and mflux 0.24.0 changed the default image decode, so the speedup and the memory peaks hold for mflux 0.18.0.

## FLUX.2 [klein] base 9B

<!-- COMPARISON:klein-base-9b:summary START -->
|  | A: TeaCache off | B: TeaCache on |
|---|---|---|
| Image | ![A: TeaCache off](_artifacts/comparison/klein-base-9b/a.jpg) | ![B: TeaCache on](_artifacts/comparison/klein-base-9b/b.jpg) |
| Generation | 612.9 s · peak 11.5 GiB | 461.3 s · peak 11.6 GiB · 13 of 50 steps skipped |

On this run: 1.33× faster (1.33× with preview decoding left out) · SSIM 0.95 · multi-run measurement: [bench report](_artifacts/v0.12.0_bench_klein_base_9b.json) · [More details →](docs/comparison/klein-base-9b.md)
<!-- COMPARISON:klein-base-9b:summary END -->

At its matching 512² recipe, [footnote ²](docs/benchmarks.md#benchmarks) splits this variant's 1.37× multi-run speedup into 1.35× from skipped steps and a small 1.02× from avoiding a compiled step (each factor is rounded on its own, so they need not multiply to the 1.37×; skipped steps alone allow 1.35×). The timings hold for mflux 0.18.0, because mflux 0.24.0 changed the default image decode. Plain mflux runs this model's prediction step compiled; the wrapper runs it eagerly instead. That same footnote also reports a peak-memory drop from about 22 GiB to 9.8 GiB at that recipe; it doesn't show up on this run, where the weights are evaluated before generation and the text encoder is freed once the prompt is encoded, so A and B peak within about a gigabyte of each other here (11.5 GiB vs 11.6 GiB). The bench record is `_artifacts/v0.12.0_bench_klein_base_9b.json`: clean tree at ec4d110, no date field and no MLX version (MLX 0.31.2 per the lock file at ec4d110).

## Qwen-Image

<!-- COMPARISON:qwen-image:summary START -->
|  | A: TeaCache off | B: TeaCache on |
|---|---|---|
| Image | ![A: TeaCache off](_artifacts/comparison/qwen-image/a.jpg) | ![B: TeaCache on](_artifacts/comparison/qwen-image/b.jpg) |
| Generation | 693.6 s · peak 17.6 GiB | 336.7 s · peak 17.6 GiB · 26 of 50 steps skipped |

On this run: 2.06× faster (2.10× with preview decoding left out) · SSIM 0.92 · multi-run measurement: [bench report](_artifacts/v0.11.0_bench_qwen_image.json) · [More details →](docs/comparison/qwen-image.md)
<!-- COMPARISON:qwen-image:summary END -->

[Footnote ¹](docs/benchmarks.md#benchmarks) says what the record behind this variant's 2.68× multi-run speedup shows and does not show, and which mflux version it holds for. The record is `_artifacts/v0.11.0_bench_qwen_image.json`: uncommitted changes (no file list), no MLX version (MLX 0.31.2 per the lock file at 1536f28), no date field and no threshold or checkpoint field. mflux doesn't compile Qwen's prediction step, and almost all of the speedup there is step-skipping.

## Distilled Klein vs Base Klein

Base Klein with TeaCache is not a substitute for the distilled model on speed alone, but it is the model to reach for when you need guidance, negative prompts, or a fine-tune the distilled model cannot run. The [distilled-vs-base study](docs/comparison/klein-distilled-vs-base.md) runs all three side by side, distilled, base, and base with TeaCache, and has the numbers.

## What is excluded and why

This page skips two kinds of runs. `flux1-schnell` and the distilled FLUX.2 Klein variants (4B and 9B) finish in four to eight steps. On distilled Klein the estimated change is above the threshold on every step. TeaCache buys nothing on these models and only adds its own small per-step check. FLUX.2 Klein base without guidance (`guidance=1.0`) is a similar non-case: the base model needs classifier-free guidance to look right, so a no-guidance run is a misuse of the model, not a fair comparison.

## Reproduce

Every run on this page used mflux 0.20.0, MLX 0.32.2 and mlx-taef 0.8.3 in a Python 3.12 environment. The repository's `test-mflux` group includes scikit-image, so build the environment from the lock, then pin those three versions; the lock moves with dependency updates and may resolve newer ones:

```bash
uv sync --locked --group test-mflux --python 3.12
uv pip install "mflux==0.20.0" "mlx==0.32.2" "mlx-taef==0.8.3"
```

Run every command below with `--no-sync` so uv leaves that environment as it is.

The worker subprocesses run offline, so download every checkpoint first — `hf download black-forest-labs/FLUX.1-dev`, `hf download black-forest-labs/FLUX.1-Krea-dev`, `hf download black-forest-labs/FLUX.2-klein-base-4B`, `hf download Tongyi-MAI/Z-Image`, `hf download black-forest-labs/FLUX.2-klein-base-9B`, and `hf download Qwen/Qwen-Image`. Three of those sit behind the FLUX Non-Commercial click-through — FLUX.1 [dev], FLUX.1 Krea [dev], and FLUX.2 [klein] base 9B — so accept the license on each model's Hugging Face page before downloading it.

Each model takes one command to check memory where its recipe needs it, two more to run condition A and then B, one to merge the pair into a report entry and export its JPGs, and a last one to regenerate this page and the model's own page from that report:

```bash
uv run --no-sync python scripts/bench_comparison.py --probe --only <slug>            # only for slugs with a memory fallback
uv run --no-sync python scripts/bench_comparison.py --probe --fallback --only <slug> # only if the probe above fails
uv run --no-sync python scripts/bench_comparison.py --only <slug> --max-workers 1    # runs once for A, again for B
uv run --no-sync python scripts/bench_comparison.py --only <slug> --max-workers 1
uv run --no-sync python scripts/bench_comparison.py --only <slug> --finalize --export-jpg  # SSIM, contact sheets, report entry, JPGs
uv run --no-sync python docs/_generate_comparison.py --write                               # regenerate this page and the model's page
```

Replace `<slug>` with one of `flux1-dev`, `flux1-krea-dev`, `klein-base-4b`, `z-image-base`, `klein-base-9b`, `qwen-image`; only `klein-base-9b` and `qwen-image` carry a memory fallback, so the probe lines only apply to those two. On this machine the A-plus-B pair took roughly 7 minutes for either FLUX.1 model, 15 minutes for klein-base-4b or z-image-base, 17 minutes for qwen-image, and half an hour for klein-base-9b, almost all of it generation time. Each model's own page has the exact seconds.

The worker subprocesses write their raw PNGs and preview frames to this repository's ignored test-artifacts folder, not tracked in git; `--finalize --export-jpg` converts the four PNGs a finished run leaves there into the JPGs this page links. The published JPGs went through an additional image optimiser after that step, so a reproduction's JPGs will differ in size from the committed ones even though they show the same pixels. SSIM was measured on the lossless PNGs before either compression step, not on what you're looking at here.

---

By Denis Ineshin · [ineshin.space](https://ineshin.space)
