"""Training: python -m camawaremoe.train --config configs/experiments/<name>.yaml
Every experiment in one go (data check, all runs, report): python -m camawaremoe.train.run_all

    loop.py   run_experiment(cfg): per seed, build the model, fine-tune it on the experiment's data
              (unless train: none), keep the best checkpoint on synthetic val, then score it on every
              eval dataset. Each run writes <data root>/runs/<experiment>/seed<k>/: config.yaml,
              train_log.jsonl, best.pt / last.pt, metrics/<dataset>.json. Re-running resumes.
"""
