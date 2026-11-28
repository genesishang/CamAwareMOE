# data/runs/: training and evaluation runs

Written by `python -m camawaremoe.train --config configs/experiments/<name>.yaml` and by the batch
runner (`python -m camawaremoe.train.run_all`, remote UI: Experiments).

```
<experiment>/seed<k>/
  config.yaml         the experiment exactly as run (all pieces merged)
  train_log.jsonl     one line per epoch: loss, val top-1, learning rate, time
  last.pt, best.pt    checkpoints: to resume, and the best epoch on validation
  metrics/<dataset>.json   scores on each test set
  done                every test set scored
run_all.log           the batch runner's log
```

Re-running resumes and skips finished runs. A folder made with different settings is refused,
not resumed. `python -m camawaremoe.eval.report` turns all of it into `results/summary.csv`
(that one is in git).
