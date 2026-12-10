"""Put Genesis's GAN checkpoints where baselines.realism_report looks for them. Run from the repo root:

    uv run python scripts/place_genesis_gan.py cyclegan=cyclegan_v1_last.pt gan1=gan1_v2_last.pt
    uv run python scripts/place_genesis_gan.py --replace cyclegan=...     # move a different last.pt aside first

    cyclegan -> <data root>/synthetic/cyclegan_vizwiz_v1/model/last.pt   (must hold "D_B")
    gan1     -> <data root>/synthetic/gan_es_v2/model/last.pt            (must hold "D")

Genesis's training code keeps its settings in "args"; the report reads "train" (train.res). The placed copy gets
train = {res: args.res} added and nothing else changes; the source file stays as it is. genesis_checkpoint.json is
written beside it (not train_done.json: generation.gan's generate / train would take that as our own training).
A last.pt already there is never overwritten: stops (the same checkpoint: carries on), unless --replace, which moves
the old one aside to last.pt.bak_<time>. Both files are checked before either is placed. Then each is loaded as the
report loads it (realism_report.load_discriminator): a failure there stops with the n/a the report would print.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camawaremoe.utils.paths import data_root  # noqa: E402

# name -> (the discriminator the report needs, run folder, report key, GAN config)
GANS = {"cyclegan": ("D_B", "cyclegan_vizwiz_v1", "d_b", "configs/generate/cyclegan_vizwiz.yaml"),
        "gan1": ("D", "gan_es_v2", "d_gan1", "configs/generate/gan_es_v2.yaml")}


def stop(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def same(a, b):
    """The same checkpoint: the same keys, and every weight equal."""
    if set(a) != set(b):
        return False
    for k in a:
        if isinstance(a[k], dict) and a[k] and all(torch.is_tensor(v) for v in a[k].values()):
            if a[k].keys() != b[k].keys() or not all(torch.equal(a[k][n], b[k][n]) for n in a[k]):
                return False
        elif a[k] != b[k]:
            return False
    return True


def target(run):
    return data_root() / "synthetic" / run / "model" / "last.pt"


def prepare(name, src):
    """Genesis's checkpoint as the report needs it: (checkpoint, the train entry added or None)."""
    need = GANS[name][0]
    ck = torch.load(src, map_location="cpu", weights_only=True)   # as the report loads it
    print(f"{name}: {src}\n  keys: {sorted(ck)}")
    if need not in ck:
        stop(f"{src} has no {need!r}: not a {name} checkpoint")
    if "train" in ck:
        print(f"  train res: {ck['train'].get('res')} (copied as it is)")
        return ck, None
    if isinstance(ck.get("args"), dict) and "res" in ck["args"]:
        added = {"res": int(ck["args"]["res"])}
        ck["train"] = added
        print(f"  no 'train': adding train = {added} from args.res; nothing else changes")
        return ck, added
    stop(f"{src} has neither 'train' nor args.res: the report can't tell its image size")


def place(name, src, ck, added, replace):
    dst = target(GANS[name][1])
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if same(torch.load(dst, map_location="cpu", weights_only=True), ck):
            print(f"{dst}: already this checkpoint")
            return
        if not replace:
            st = dst.stat()
            print(f"{dst}: {st.st_size:,} bytes, {time.strftime('%F %T', time.localtime(st.st_mtime))}")
            stop(f"{dst} is already there and is a different checkpoint. Not overwritten. Rerun with --replace "
                 "(REPLACE=1 for the shell scripts) to move it aside to last.pt.bak_<time>, or remove it first.")
        bak = dst.with_name(f"last.pt.bak_{time.strftime('%Y%m%d_%H%M%S')}")
        dst.rename(bak)
        print(f"moved the old {dst} aside to {bak.name}")
    tmp = dst.with_name("last.pt.tmp")
    torch.save(ck, tmp)
    tmp.rename(dst)
    dst.with_name("genesis_checkpoint.json").write_text(json.dumps(
        {"source": str(src), "placed": time.strftime("%F %T"), "added_keys": {"train": added} if added else {},
         "why": "Genesis's GAN checkpoint, for baselines.realism_report's discriminator AUC"}, indent=2) + "\n")
    print(f"{src} -> {dst}" + (f" (train = {added} added)" if added else ""))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", metavar="name=path", help=f"name: {', '.join(GANS)}")
    p.add_argument("--replace", action="store_true", help="move a different last.pt aside instead of stopping")
    args = p.parse_args(argv)
    todo = {}
    for item in args.files:
        name, _, path = item.partition("=")
        if name not in GANS or not path:
            p.error(f"{item!r}: give name=path, name one of {', '.join(GANS)}")
        todo[name] = Path(path).expanduser().resolve()
    ready = [(name, src, *prepare(name, src)) for name, src in todo.items()]   # check all before placing any
    for name, src, ck, added in ready:
        place(name, src, ck, added, args.replace)

    from baselines.realism_report import load_discriminator
    for name in todo:
        _, _, key, config = GANS[name]
        d = load_discriminator(key, str(ROOT / config), "cpu")
        if isinstance(d, str):
            stop(f"the report can't load {name}'s discriminator: {d}")
        print(f"{name}: the report loads it (res {d['res']}, {d['path']})")


if __name__ == "__main__":
    main()
