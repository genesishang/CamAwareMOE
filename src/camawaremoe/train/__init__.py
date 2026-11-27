"""Training: python -m camawaremoe.train --config configs/experiments/<name>.yaml

    loop.py   run_experiment(cfg): per seed, build the model, fine-tune it on the experiment's data
              (unless train: none), keep the best checkpoint on synthetic val, then score it on every
              eval dataset. Each run writes <data root>/runs/<experiment>/seed<k>/: config.yaml,
              train_log.jsonl, best.pt / last.pt, metrics/<dataset>.json. Re-running resumes.

Planned: router supervision and load-balancing losses for the MoE; labelled on-the-fly corruptions.
"""
