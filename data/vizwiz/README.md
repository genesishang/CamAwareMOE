# data/vizwiz/: VizWiz photos and annotations

Filled by `scripts/download_vizwiz.sh` (remote UI: Datasets → VizWiz). About 19 GB of images.

```
images/{train,val,test}/   all VizWiz photos (each split gets a .complete marker when done)
quality_issues/            VizWiz-QualityIssues: per-photo flaw votes (BLR, DRK, BRT, FRM, OBS, ROT, ...)
classification/            VizWiz-Classification: annotations.json and ground_truth.json
download.log
```

Used by:
- `configs/data/vizwiz_cls.yaml`: **the test set to beat**. Test only: never train or tune on it.
- `configs/generate/schnell_i2i.yaml`: img2img source photos (QualityIssues train + val), minus every
  VizWiz-Classification photo and near-duplicates of them.
