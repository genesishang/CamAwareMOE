"""Generate the images listed in manifest.jsonl with FLUX (schnell by default) on one CUDA GPU.

Resumable: images that already exist (in images/ or, after filtering, rejected/) are
skipped, so just re-run the same command after a crash or restart.

Memory plan for a 32 GB card: the FLUX transformer (~24 GB bf16) and its T5-XXL text
encoder (~9.5 GB) don't fit together. The work is done in chunks: T5 encodes a chunk of
prompts, moves back to CPU, then the transformer moves to the GPU and renders that chunk
in batches. The small CLIP text encoder and the VAE stay on the GPU. The whole pipeline is
held in system RAM between moves (~34 GB), so the machine needs roughly 48 GB+ of RAM.

Batching keeps per-image reproducibility: each image gets its own seeded generator, so its
starting noise is the same as if it were generated alone.

img2img configs (mode: img2img) use FluxImg2ImgPipeline: each image starts from its source
photo (see sources.py), noised to the row's strength. Within each chunk, rows are grouped by
strength (and size/steps/guidance) so batches stay full; the order only affects which images
finish first, not what they look like.

    python -m camawaremoe.generation.generate --pilot
    python -m camawaremoe.generation.generate                 # full run
    python -m camawaremoe.generation.generate --dry-run       # show what would run, no model load
"""

import argparse
import json
import logging
import os
import platform
import shutil
import sys
import time

from ..utils.io import read_jsonl
from .common import is_img2img, load_generation_config, locate, run_dir, sources_dir
from .progress import ConsoleFilter, Progress, TqdmHandler

log = logging.getLogger("generate")


def setup_logging(out):
    """Messages go to generate.log and the console (printed above the progress bar)."""
    fmt = logging.Formatter("%(asctime)s %(message)s")
    console = TqdmHandler()
    console.addFilter(ConsoleFilter())
    file = logging.FileHandler(out / "generate.log")
    for h in (console, file):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False


def pending(rows, out):
    """Manifest rows whose image doesn't exist yet in images/ or rejected/."""
    return [r for r in rows if locate(out, r)[0] is None]


def _batch_key(r):
    return r["width"], r["height"], r["steps"], r["guidance"], r.get("strength") or 0.0


def batches(rows, size):
    """Consecutive rows in groups of `size` that share size/steps/guidance/strength (one pipe call each)."""
    key = _batch_key
    batch = []
    for r in rows:
        if batch and (len(batch) == size or key(r) != key(batch[0])):
            yield batch
            batch = []
        batch.append(r)
    if batch:
        yield batch


def write_run_config(cfg, out, model_sha):
    import diffusers
    import torch
    import transformers

    info = {
        "config": cfg,
        "model_sha": model_sha,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
        },
        "gpu": torch.cuda.get_device_name(0),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if is_img2img(cfg):
        import hashlib
        info["sources_sha256"] = hashlib.sha256((sources_dir(cfg) / "sources.jsonl").read_bytes()).hexdigest()
    path = out / "generation_config.json"
    history = json.loads(path.read_text()) if path.exists() else []
    history.append(info)  # one entry per (re)start, so resumed runs are traceable
    path.write_text(json.dumps(history, indent=1))


def resolve_model_sha(cfg):
    try:
        from huggingface_hub import model_info
        return model_info(cfg["model_id"], revision=cfg["model_revision"]).sha
    except Exception as e:  # offline or gated without token: not fatal, just unrecorded
        log.warning(f"Could not resolve model revision: {e}")
        return cfg["model_revision"]


def load_pipeline(cfg, model_sha):
    import torch
    from diffusers import FluxImg2ImgPipeline, FluxPipeline

    cls = FluxImg2ImgPipeline if is_img2img(cfg) else FluxPipeline
    pipe = cls.from_pretrained(
        cfg["model_id"], revision=model_sha, torch_dtype=torch.bfloat16
    )
    pipe.set_progress_bar_config(disable=True)
    # Small parts live on the GPU permanently. The VAE being on the GPU also makes
    # pipe._execution_device resolve to cuda.
    pipe.vae.to("cuda")
    pipe.text_encoder.to("cuda")
    if cfg.get("compile"):
        # Compiles lazily on the first batch (a minute or two), and once more for a
        # smaller final batch. Set "compile: false" in the config if it causes trouble.
        pipe.transformer.compile()
    return pipe


def encode_chunk(pipe, prompts, cfg):
    """Encode prompts with CLIP + T5 on the GPU, returning embeddings on the CPU."""
    import torch

    pipe.transformer.to("cpu")
    pipe.text_encoder_2.to("cuda")
    torch.cuda.empty_cache()
    embeds, pooled = [], []
    bs = cfg["encode_batch_size"]
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            batch = prompts[i:i + bs]
            pe, ppe, _ = pipe.encode_prompt(
                prompt=batch, prompt_2=batch, device="cuda",
                num_images_per_prompt=1, max_sequence_length=cfg["max_sequence_length"],
            )
            embeds.append(pe.cpu())
            pooled.append(ppe.cpu())
    pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()
    pipe.transformer.to("cuda")
    return torch.cat(embeds), torch.cat(pooled)


def render(pipe, rows, prompt_embeds, pooled_embeds, cfg):
    """Render a batch of rows that share size/steps/guidance/strength."""
    import torch

    r0 = rows[0]
    extra = {}
    if is_img2img(cfg):
        from PIL import Image

        extra["image"] = [Image.open(sources_dir(cfg) / r["source_image"]).convert("RGB") for r in rows]
        extra["strength"] = r0["strength"]
    return pipe(
        **extra,
        prompt_embeds=prompt_embeds.to("cuda"),
        pooled_prompt_embeds=pooled_embeds.to("cuda"),
        width=r0["width"],
        height=r0["height"],
        num_inference_steps=r0["steps"],
        guidance_scale=r0["guidance"],
        max_sequence_length=cfg["max_sequence_length"],
        generator=[torch.Generator("cpu").manual_seed(r["seed"]) for r in rows],
    ).images


def save_atomic(image, path, quality):
    """Write to a temp file and rename, so a crash never leaves a half-written image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.jpg")
    image.save(tmp, format="JPEG", quality=quality)
    os.replace(tmp, path)


def generate_all(pipe, todo, out, cfg, progress):
    """Encode prompts chunk by chunk, render in batches, save each image atomically."""
    import torch

    chunk = cfg["encode_chunk_size"]
    with open(out / "generation_log.jsonl", "a") as gen_log:
        for c0 in range(0, len(todo), chunk):
            rows_c = sorted(todo[c0:c0 + chunk], key=_batch_key)  # stable: full batches per setting
            embeds, pooled = encode_chunk(pipe, [r["prompt"] for r in rows_c], cfg)
            offset = 0
            for batch in batches(rows_c, cfg.get("batch_size", 1)):
                t0 = time.time()
                n = len(batch)
                images = render(pipe, batch, embeds[offset:offset + n], pooled[offset:offset + n], cfg)
                offset += n
                for row, image in zip(batch, images, strict=True):
                    save_atomic(image, out / row["image_path"], cfg["jpeg_quality"])
                secs = (time.time() - t0) / n
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                for row in batch:
                    gen_log.write(json.dumps({"id": row["id"], "seconds": round(secs, 3), "finished": stamp}) + "\n")
                gen_log.flush()
                progress.update(n, peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config (default: configs/generate/schnell.yaml)")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--limit", type=int, help="generate at most this many images, then stop")
    p.add_argument("--dry-run", action="store_true", help="report pending work without loading the model")
    args = p.parse_args()

    cfg = load_generation_config(args.config)
    out = run_dir(cfg, args.pilot)
    rows = read_jsonl(out / "manifest.jsonl")
    if not rows:
        sys.exit(f"No manifest at {out / 'manifest.jsonl'}. Run: python -m camawaremoe.generation.manifest"
                 + (" --pilot" if args.pilot else ""))
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)

    todo = pending(rows, out)
    n_done = len(rows) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    free_gb = shutil.disk_usage(out).free / 1e9
    # ~350 KB per 1024px JPEG at quality 95, scaled by pixel count
    est_gb = sum(0.35e-3 * r["width"] * r["height"] / 1024**2 for r in todo)
    log.info(f"{len(rows)} in manifest, {n_done} done, "
             f"{len(todo)} to generate this run. Disk: {free_gb:.0f} GB free, ~{est_gb:.0f} GB needed.")
    if est_gb > free_gb * 0.9:
        sys.exit("Not enough free disk space.")
    if args.dry_run or not todo:
        for r in todo[:5]:
            log.info(f"  next: {r['id']} [{r['class']}] {r['prompt']}")
        return

    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available. This script is meant for the RTX 5090 machine.")

    model_sha = resolve_model_sha(cfg)
    write_run_config(cfg, out, model_sha)
    log.info(f"Loading {cfg['model_id']} @ {model_sha} ...")
    pipe = load_pipeline(cfg, model_sha)

    progress = Progress(len(todo), out, log, already_done=n_done, manifest_total=len(rows))
    try:
        generate_all(pipe, todo, out, cfg, progress)
    except KeyboardInterrupt:
        progress.close("stopped")
        log.info("Stopped. Re-run the same command to resume.")
        sys.exit(130)
    except BaseException:
        progress.close("crashed")
        log.exception("Generation crashed. Re-run the same command to resume after fixing the cause.")
        raise
    progress.close("finished")
    log.info("Generation finished.")


if __name__ == "__main__":
    main()
