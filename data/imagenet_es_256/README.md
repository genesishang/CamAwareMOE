# data/imagenet_es_256/: small copies of ImageNet-ES (optional)

Filled by `uv run python scripts/download_imagenet_es_256.py` (after `uv sync --extra downloads`): the
folders the baselines use, streamed out of the ImageNet-ES zip and shrunk to 256 px on the short side
(~4 GB instead of ~27 GB). Same layout as `imagenet_es/`:

```
es-val/{param_control,auto_exposure}/{l1,l5}/param_<k>/<wnid>/*.JPEG   + sampled_tin_no_resize/
es-test/{param_control,auto_exposure}/{l1,l5}/param_<k>/<wnid>/*.JPEG  + sampled_tin_no_resize2/
```

Only for the Tiny ImageNet baselines: `python -m baselines.index --es-root imagenet_es_256`. The results in
`results/mobilenet_baselines/` were made from these copies. Everything else reads `imagenet_es/`.
