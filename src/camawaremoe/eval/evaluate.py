"""Score a model on a dataset, the same way for every model.

A prediction is right at top-1 if the model's best class is any of the image's labels (VizWiz-
Classification images can have several), and at top-5 if any label is among its best five.
Results are also broken down by the meta fields the data config lists under `breakdowns:`
("flaws=BLR", "iso=250", ...) and by class.
"""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from ..data.datasets import class_names
from ..utils.device import autocast


@dataclass
class Tally:
    n: int = 0
    top1: int = 0
    top5: int = 0

    def add(self, hit1, hit5):
        self.n += 1
        self.top1 += hit1
        self.top5 += hit5

    def rates(self):
        if not self.n:
            return {"n": 0, "top1": None, "top5": None}
        return {"n": self.n, "top1": self.top1 / self.n, "top5": self.top5 / self.n}


def predict_top5(model, dataset, device, batch_size, num_workers):
    """The model's five best classes for every item, in dataset order."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    model.eval()
    top5 = []
    with torch.no_grad(), autocast(device):
        for images, _, _ in loader:
            top5 += model(images.to(device)).topk(5, dim=1).indices.tolist()
    return top5


def groups(meta, fields):
    """'field=value' for each listed field; a list of flags gives one group per flag."""
    for field in fields:
        values = meta.get(field)
        for value in values if isinstance(values, list) else [values]:
            if value is not None:
                yield f"{field}={value}"


def score(items, top5, breakdowns=(), names=None):
    total, by_group, by_class = Tally(), defaultdict(Tally), defaultdict(Tally)
    for item, best5 in zip(items, top5, strict=True):
        hit1 = best5[0] in item.labels
        hit5 = any(label in best5 for label in item.labels)
        total.add(hit1, hit5)
        for g in groups(item.meta, breakdowns):
            by_group[g].add(hit1, hit5)
        for label in item.labels:
            by_class[names[label] if names else label].add(hit1, hit5)
    return {**total.rates(),
            "breakdowns": {g: t.rates() for g, t in sorted(by_group.items())},
            "per_class": {c: t.rates() for c, t in sorted(by_class.items())}}


def evaluate(model, dataset, data_cfg, device, batch_size=128, num_workers=4):
    top5 = predict_top5(model, dataset, device, batch_size, num_workers)
    return score(dataset.items, top5, data_cfg.get("breakdowns", []), class_names())
