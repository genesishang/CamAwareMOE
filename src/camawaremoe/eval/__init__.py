"""Evaluation: every model is scored by the same code, so results compare fairly.

    evaluate.py   evaluate(model, dataset) -> metrics: top-1/top-5 (a prediction counts if it is
                  any of the image's labels), breakdowns by quality flag / camera setting / origin,
                  per-class accuracy; written as metrics/<dataset>.json in each run folder
    report.py     python -m camawaremoe.eval.report: every run's metrics -> results/summary.csv

Planned:
    vizwiz.py     VizWiz-Classification predictions in the EvalAI submission format
"""
