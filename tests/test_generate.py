from camawaremoe.generation.common import locate, run_dir
from camawaremoe.generation.generate import batches, pending
from camawaremoe.generation.manifest import build_manifest


def test_batches_split_on_size_and_settings():
    rows = [{"width": 512, "height": 512, "steps": 4, "guidance": g} for g in [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]]
    assert [len(b) for b in batches(rows, 4)] == [3, 2, 4, 1]


def test_batches_split_on_strength():
    rows = [{"width": 512, "height": 512, "steps": 8, "guidance": 0, "strength": s} for s in [0.5, 0.5, 0.8, 0.8, 0.8]]
    assert [len(b) for b in batches(rows, 8)] == [2, 3]


def test_pending_skips_generated_and_rejected(gen_cfg):
    out = run_dir(gen_cfg, pilot=True)
    rows = build_manifest(gen_cfg, pilot=True)
    done, rejected = rows[0], rows[1]
    # images/<class>/<id>.jpg -> rejected/<class>/<id>.jpg
    for path in [out / done["image_path"], out / "rejected" / rejected["image_path"].split("/", 1)[1]]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert locate(out, done)[0] == "images"
    assert locate(out, rejected)[0] == "rejected"
    assert {r["id"] for r in pending(rows, out)} == {r["id"] for r in rows[2:]}
