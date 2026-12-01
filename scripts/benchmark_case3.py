#!/usr/bin/env python3
"""
Resource benchmark for cases 3 and 4: training the coder through model B.

In cases 3 and 4 the coder reads model A at one depth, its reconstruction is
fed into model B at the same depth, and the loss is taken at B's output. Case 3
matches B's own output distribution, case 4 the true labels. Compared with case
2, every step now also runs B's remaining layers forward and backward, and the
batching unit is the image, since the loss is per image.

Measures, at each depth, on the current GPU:

  1. Direct step. A full training step from images through the merged model
     built by ``stitch.models.stitch``: A's upper half, the coder, B's lower
     half forward and backward, the optimiser step. For case 3 also B's full
     forward for the soft target. Case 4 is the same step without it.
  2. Cached step. The same step with A's activation and B's output already in
     memory, so only the coder and B's lower half run. Reported with what a
     cache costs per image and the disk rate needed to keep the step fed.
  3. Auxiliary loss. The direct case 3 step with and without the auxiliary
     term, where the dead features fit the gradient of the task loss with
     respect to the reconstruction.
  4. Data loader. Images per second from the real training loader. The direct
     step can go no faster than this.
  5. Projection. Wall clock per run and per grid at a given token budget.

Usage:
    python scripts/benchmark_case3.py
    python scripts/benchmark_case3.py --quick
    python scripts/benchmark_case3.py --blocks add_12 --batch-sizes 32 64
    python scripts/benchmark_case3.py --no-loader


IMPLEMENTATION NOTES
--------------------

Nothing in the package is changed. The backbones, the cut, the merge and the
coder are the package's own, imported and used as they are, so what is timed is
the code a case 3 run would execute. The one piece written here is the small
module between the two halves, which flattens the tokens, scales them the way
the coder expects, runs the coder and undoes the scaling. It mirrors what
``substitution_accuracy`` does around the coder at evaluation.

Weights. Random by default. The arithmetic is identical to the pretrained
weights and nothing has to be downloaded. ``--pretrained`` loads them.

Scales. The activation scalars change the values the coder sees and not the
cost of seeing them, so they are 1.0 here.

Freezing. Both backbones have every parameter frozen before the merge, and the
merged model's trainable parameters are checked to be the coder's alone before
anything is timed. A missing freeze would time a fine-tune.

Precision. As in training: float32 parameters, float16 arithmetic under
autocast, a gradient scaler, the decoder gradient projected and clipped before
the step and the dictionary renormalised after it.

The auxiliary term. Its exact form is settled in principle and not yet written:
the dead features are fitted to the gradient of the task loss with respect to
the reconstruction. What is timed is the arithmetic that any version of it
needs. The gradient at the reconstruction is kept from the main backward pass,
which computes it anyway on its way from B's output through B's lower half, so
B is not run backward a second time. The dead features chosen from the
pre-activations, as ``auxiliary_latents`` already does, are decoded and fitted
to that gradient, and that term is backpropagated through the coder alone. The
dead mask is fixed at half the dictionary, which sets how many candidates the
selection ranks and nothing else.

Out of memory. A batch size that does not fit is recorded as such and the
larger sizes at that depth are skipped.

Output. Timestamped JSON and Markdown under --out, tagged _case3, and _quick
when --quick was passed.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Run from the project root, as every other script is.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stitch.coder import SparseCoder, auxiliary_latents  # noqa: E402
from stitch.config import load_config  # noqa: E402
from stitch.models import (  # noqa: E402
    downstream, load_backbone, stitch, trace, trainable_parameters, upstream,
)


# ----------------------------------------------------------------------
# environment
# ----------------------------------------------------------------------

def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    info = {
        "available": True,
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1024**3, 2),
        "capability": f"{props.major}.{props.minor}",
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10)
        info["driver"] = out.strip().splitlines()[0]
    except Exception:
        pass
    return info


def env_info() -> dict:
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu_info(),
    }


def reset_peak() -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3


def timed(fn, warmup: int, iters: int) -> float:
    """Mean seconds per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


# ----------------------------------------------------------------------
# the module between the two halves
# ----------------------------------------------------------------------

class Connector(nn.Module):
    """The coder as a module that takes and returns token activations.

    Keeps the reconstruction and the pre-activations of the last call, which
    is what the auxiliary term needs, so the coder is never run twice.
    """

    def __init__(self, coder: SparseCoder, scale_in: float = 1.0,
                 scale_out: float = 1.0):
        super().__init__()
        self.coder = coder
        self.scale_in = scale_in
        self.scale_out = scale_out
        self.reconstruction = None
        self.pre_activations = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        raw = x.reshape(-1, shape[-1])
        reconstruction, _, pre = self.coder(raw * self.scale_in,
                                            return_pre_activations=True)
        self.reconstruction = reconstruction
        self.pre_activations = pre
        if reconstruction.requires_grad:
            reconstruction.retain_grad()
        restored = reconstruction / self.scale_out
        return restored.reshape(*shape[:-1], restored.shape[-1])


def build_coder_from(cfg, d_in: int, d_out: int) -> SparseCoder:
    sparsity = cfg.coder.sparsity
    k = sparsity.k if sparsity.k is not None else max(1, round(sparsity.k_frac * d_in))
    return SparseCoder(
        d_in=d_in, d_out=d_out, expansion=cfg.coder.expansion,
        sparsity=sparsity.mode, k=k,
        normalize_decoder=sparsity.normalize_decoder,
        tie_init=cfg.coder.tie_decoder_init,
    )


def freeze(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module.eval()


# ----------------------------------------------------------------------
# one training step
# ----------------------------------------------------------------------

class Step:
    """One optimiser step, in the form a case 3 or case 4 run would take it."""

    def __init__(self, cfg, connector: Connector, forward, device,
                 aux: bool, aux_k: int):
        self.cfg = cfg
        self.connector = connector
        self.coder = connector.coder
        self.forward = forward
        self.aux = aux
        self.aux_k = aux_k
        self.aux_coeff = cfg.coder.dead_features.aux_loss_coeff
        self.clip = cfg.train.grad_clip

        self.optimiser = torch.optim.Adam(self.coder.parameters(), lr=cfg.train.lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        dead = torch.zeros(self.coder.d_latent, dtype=torch.bool, device=device)
        dead[: self.coder.d_latent // 2] = True
        self.dead = dead

    def __call__(self, inputs, target, soft: bool) -> None:
        self.optimiser.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = self.forward(inputs)
            if soft:
                loss = -(target * F.log_softmax(logits.float(), dim=-1)).sum(-1).mean()
            else:
                loss = F.cross_entropy(logits.float(), target)

        # The main backward keeps the graph alive so the auxiliary term can
        # run through the coder afterwards without B being run again.
        self.scaler.scale(loss).backward(retain_graph=self.aux)

        if self.aux:
            reconstruction = self.connector.reconstruction
            gradient = (reconstruction.grad / self.scaler.get_scale()).detach()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                selected = auxiliary_latents(self.connector.pre_activations,
                                             self.dead, self.aux_k)
                aux_loss = F.mse_loss(self.coder.decode_centred(selected).float(),
                                      -gradient.float())
            self.scaler.scale(self.aux_coeff * aux_loss).backward()

        self.scaler.unscale_(self.optimiser)
        self.coder.project_decoder_gradient()
        if self.clip:
            torch.nn.utils.clip_grad_norm_(self.coder.parameters(), self.clip)
        self.scaler.step(self.optimiser)
        self.scaler.update()
        self.coder.normalize_decoder_columns()

        self.connector.reconstruction = None
        self.connector.pre_activations = None


# ----------------------------------------------------------------------
# one depth
# ----------------------------------------------------------------------

def bench_depth(cfg, raw_a: nn.Module, raw_b: nn.Module, block: str,
                batch_sizes: list[int], warmup: int, iters: int,
                device: torch.device) -> dict:
    """Every step variant at every batch size, at one depth."""
    # Traced afresh at every depth: merging inserts a node into B's graph.
    gm_a, gm_b = trace(raw_a), trace(raw_b)
    gm_b_lower = trace(raw_b)

    probe = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        upper_a = upstream(gm_a, block).to(device)
        activation = upper_a(probe)
    tokens_per_image = int(activation.shape[1])
    d_in = int(activation.shape[-1])
    d_out = d_in

    coder = build_coder_from(cfg, d_in, d_out).to(device)
    connector = Connector(coder).to(device)
    aux_k = max(1, round(cfg.coder.dead_features.aux_k_frac * coder.d_latent))

    merged = stitch(gm_a, block, connector, gm_b, block).to(device)
    trainable = trainable_parameters(merged)
    stray = [name for name in trainable if not name.startswith("connector")]
    if stray:
        raise RuntimeError(f"backbone parameters left trainable at {block}: {stray[:5]}")

    lower_b = downstream(gm_b_lower, block).to(device)
    reference_b = raw_b.to(device)

    result = {
        "block": block,
        "tokens_per_image": tokens_per_image,
        "d_in": d_in,
        "d_latent": coder.d_latent,
        "k": coder.k,
        "aux_k": aux_k,
        "trainable_parameters": len(trainable),
        "sizes": [],
    }

    variants = {
        "direct_case3": dict(aux=True, cached=False, soft=True),
        "direct_case4": dict(aux=True, cached=False, soft=False),
        "direct_case3_no_aux": dict(aux=False, cached=False, soft=True),
        "cached": dict(aux=True, cached=True, soft=True),
    }

    for size in batch_sizes:
        row = {"images": size, "tokens": size * tokens_per_image}
        try:
            images = torch.randn(size, 3, 224, 224, device=device)
            labels = torch.randint(0, 1000, (size,), device=device)

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                cached_activation = upper_a(images)
                cached_target = F.softmax(reference_b(images).float(), dim=-1)

            for name, spec in variants.items():
                if spec["cached"]:
                    forward = lambda x: lower_b(connector(x))
                else:
                    forward = merged
                step = Step(cfg, connector, forward, device, spec["aux"], aux_k)

                if spec["cached"]:
                    call = lambda: step(cached_activation, cached_target, soft=True)
                elif spec["soft"]:
                    def call():
                        with torch.no_grad(), torch.autocast(device_type="cuda",
                                                             dtype=torch.float16):
                            target = F.softmax(reference_b(images).float(), dim=-1)
                        step(images, target, soft=True)
                else:
                    call = lambda: step(images, labels, soft=False)

                reset_peak()
                seconds = timed(call, warmup, iters)
                row[name] = {
                    "seconds_per_step": seconds,
                    "images_per_second": size / seconds,
                    "tokens_per_second": size * tokens_per_image / seconds,
                    "peak_gb": round(peak_gb(), 3),
                }
                del step

        except torch.cuda.OutOfMemoryError:
            row["out_of_memory"] = True
            result["sizes"].append(row)
            torch.cuda.empty_cache()
            break

        result["sizes"].append(row)
        del images, labels, cached_activation, cached_target
        torch.cuda.empty_cache()

    del merged, lower_b, upper_a, connector, coder
    torch.cuda.empty_cache()
    return result


# ----------------------------------------------------------------------
# the data loader
# ----------------------------------------------------------------------

def bench_loader(cfg, model: nn.Module, batch_size: int, batches: int) -> dict:
    """Images per second from the training loader, after a short warmup."""
    from stitch.data import build_dataset, build_loader, build_transform

    transform = build_transform(model)
    dataset = build_dataset(cfg, cfg.dataset.split, transform)
    loader = build_loader(cfg, dataset, batch_size, shuffle=True)

    iterator = iter(loader)
    for _ in range(3):
        next(iterator)
    start = time.perf_counter()
    seen = 0
    for _ in range(batches):
        images, _ = next(iterator)
        seen += images.shape[0]
    seconds = time.perf_counter() - start

    return {
        "batch_size": batch_size,
        "workers": cfg.dataset.num_workers,
        "images_per_second": seen / seconds,
        "dataset_images": len(dataset),
    }


# ----------------------------------------------------------------------
# projection
# ----------------------------------------------------------------------

BYTES_PER_HALF = 2


def best(rows: list[dict], name: str) -> dict | None:
    fitted = [row[name] | {"images": row["images"]} for row in rows if name in row]
    return max(fitted, key=lambda entry: entry["images_per_second"]) if fitted else None


def project(depths: list[dict], loader: dict | None, tokens: int,
            runs_per_depth: int, n_images: int | None) -> dict:
    out = {"tokens": tokens, "runs_per_depth": runs_per_depth, "depths": {}}
    grid_direct = grid_cached = 0.0

    for depth in depths:
        per_image = depth["tokens_per_image"]
        images_per_run = tokens / per_image
        direct = best(depth["sizes"], "direct_case3")
        cached = best(depth["sizes"], "cached")
        entry = {"images_per_run": images_per_run}

        if direct:
            rate = direct["images_per_second"]
            if loader:
                rate = min(rate, loader["images_per_second"])
            entry["direct_images_per_second"] = rate
            entry["direct_hours_per_run"] = images_per_run / rate / 3600
            grid_direct += entry["direct_hours_per_run"] * runs_per_depth

        if cached:
            rate = cached["images_per_second"]
            bytes_per_image = per_image * depth["d_in"] * BYTES_PER_HALF + 1000 * BYTES_PER_HALF
            entry["cached_images_per_second"] = rate
            entry["cached_hours_per_run"] = images_per_run / rate / 3600
            entry["cache_bytes_per_image"] = bytes_per_image
            entry["disk_read_gb_per_second_needed"] = rate * bytes_per_image / 1e9
            if n_images:
                entry["cache_gb"] = n_images * bytes_per_image / 1e9
            grid_cached += entry["cached_hours_per_run"] * runs_per_depth

        out["depths"][depth["block"]] = entry

    out["grid_hours_direct"] = grid_direct
    out["grid_hours_cached"] = grid_cached
    return out


# ----------------------------------------------------------------------
# report
# ----------------------------------------------------------------------

def render(env: dict, depths: list[dict], loader: dict | None, projection: dict,
           args) -> str:
    lines = ["# Case 3 and 4 benchmark", ""]
    gpu = env["gpu"]
    lines.append(f"{gpu.get('name', 'no GPU')}, {gpu.get('total_memory_gb', '?')} GB, "
                 f"torch {env['torch']}, CUDA {env['cuda']}, {env['time']}")
    lines.append(f"Weights: {'pretrained' if args.pretrained else 'random'}. "
                 f"{args.warmup} warmup and {args.iters} timed steps per entry.")
    lines.append("")

    names = ["direct_case3", "direct_case4", "direct_case3_no_aux", "cached"]
    for depth in depths:
        lines.append(f"## `{depth['block']}`")
        lines.append("")
        lines.append(f"{depth['tokens_per_image']} tokens per image, "
                     f"{depth['d_latent']} features, k = {depth['k']}, "
                     f"aux_k = {depth['aux_k']}, "
                     f"{depth['trainable_parameters']} trainable parameters, all the coder's.")
        lines.append("")
        lines.append("| images | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for row in depth["sizes"]:
            if row.get("out_of_memory"):
                lines.append(f"| {row['images']} | out of memory |" + " |" * (len(names) - 1))
                continue
            cells = [f"{row[n]['images_per_second']:.1f} img/s, "
                     f"{row[n]['peak_gb']:.1f} GB" for n in names]
            lines.append(f"| {row['images']} | " + " | ".join(cells) + " |")
        lines.append("")

    if loader:
        lines.append("## Data loader")
        lines.append("")
        lines.append(f"{loader['images_per_second']:.1f} images per second at batch "
                     f"{loader['batch_size']} with {loader['workers']} workers, "
                     f"over a split of {loader['dataset_images']:,} images.")
        lines.append("")

    lines.append("## Projection")
    lines.append("")
    lines.append(f"{projection['tokens']:,} tokens per run, "
                 f"{projection['runs_per_depth']} runs per depth. Direct rates "
                 f"are capped at the loader's rate when it was measured.")
    lines.append("")
    lines.append("| depth | direct h/run | cached h/run | cache GB | disk GB/s needed |")
    lines.append("|---|---|---|---|---|")
    for block, entry in projection["depths"].items():
        lines.append(
            f"| `{block}` | {entry.get('direct_hours_per_run', float('nan')):.2f} | "
            f"{entry.get('cached_hours_per_run', float('nan')):.2f} | "
            f"{entry.get('cache_gb', float('nan')):.1f} | "
            f"{entry.get('disk_read_gb_per_second_needed', float('nan')):.2f} |")
    lines.append("")
    lines.append(f"Grid: {projection['grid_hours_direct']:.1f} hours direct, "
                 f"{projection['grid_hours_cached']:.1f} hours cached, on one GPU.")
    lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/case2_main.yaml",
                        help="supplies the models, the coder and the training settings")
    parser.add_argument("--blocks", nargs="+",
                        default=["add_4", "add_12", "add_20", "add_24"])
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[16, 32, 64, 128, 256])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=400_000_000,
                        help="token budget per run for the projection")
    parser.add_argument("--runs-per-depth", type=int, default=10,
                        help="two objectives times five seeds")
    parser.add_argument("--loader-batch", type=int, default=128)
    parser.add_argument("--loader-batches", type=int, default=50)
    parser.add_argument("--no-loader", action="store_true")
    parser.add_argument("--n-images", type=int, default=None,
                        help="training split size, for the cache size. Read from "
                             "the loader when it runs")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--out", default="benchmarks")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.blocks = ["add_12"]
        args.batch_sizes = [16, 64]
        args.iters = 5
        args.loader_batches = 10

    if not torch.cuda.is_available():
        raise SystemExit("this benchmark needs a GPU")
    device = torch.device("cuda")

    cfg = load_config(args.config)
    env = env_info()

    raw_a = freeze(load_backbone(cfg.models.a.name, pretrained=args.pretrained,
                                 source=cfg.models.a.source))
    raw_b = freeze(load_backbone(cfg.models.b.name, pretrained=args.pretrained,
                                 source=cfg.models.b.source))

    depths = []
    for block in args.blocks:
        print(f"=== {block}", flush=True)
        depths.append(bench_depth(cfg, raw_a, raw_b, block, args.batch_sizes,
                                  args.warmup, args.iters, device))

    loader = None
    if not args.no_loader:
        print("=== loader", flush=True)
        loader = bench_loader(cfg, raw_a, args.loader_batch, args.loader_batches)

    n_images = args.n_images or (loader["dataset_images"] if loader else None)
    projection = project(depths, loader, args.tokens, args.runs_per_depth, n_images)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{stamp}_case3" + ("_quick" if args.quick else "")

    record = {"env": env, "args": vars(args), "depths": depths,
              "loader": loader, "projection": projection}
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    report = render(env, depths, loader, projection, args)
    (out / f"{name}.md").write_text(report)
    print(report)
    print(f"written to {out / name}.json and .md")


if __name__ == "__main__":
    main()