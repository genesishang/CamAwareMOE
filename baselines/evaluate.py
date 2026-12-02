"""Evaluation: top-1 accuracy overall, per group, and at the worst group."""
import pandas as pd
import torch


@torch.no_grad()
def predict(model, loader, device, allowed_classes=None, with_settings=False):
    """Run the model on every batch and return a table of predictions.

    loader yields (images, labels, info), where info is a dict of lists
    (for example camera setting or flaw type) that we keep for grouping.

    allowed_classes: optional list of class indices the model may choose
    from. For VizWiz we pass the 55 shared classes, so the model can never
    pick a class that cannot be correct.

    with_settings: the MoE only, for the upper bound (EXPERIMENT_CHOICES.md 13):
    the router reads each photo's real camera settings (f = 1 where known).
    Never used for a result: every reported score is the plain model(x), f = 0.
    """
    model.eval()
    model.to(device)
    rows = []
    for images, labels, info in loader:
        if with_settings:
            from .moe import settings_from_info
            s, has = settings_from_info(info, device)
            scores = model.forward_full(images.to(device), s, has)["logits"]
        else:
            scores = model(images.to(device))  # shape: (batch, 200)

        if allowed_classes is not None:
            # Set every class outside the allowed list to minus infinity,
            # so it can never be the highest score.
            mask = torch.full_like(scores, float("-inf"))
            mask[:, allowed_classes] = 0
            scores = scores + mask

        preds = scores.argmax(dim=1).cpu()  # highest score = top-1 guess
        for i in range(len(labels)):
            row = {"label": int(labels[i]), "pred": int(preds[i])}
            for key, values in info.items():
                row[key] = values[i]
            rows.append(row)

    df = pd.DataFrame(rows)
    df["correct"] = df["label"] == df["pred"]
    return df


def top1(df):
    """Share of images where the top guess is right, in percent."""
    return 100.0 * df["correct"].mean()


def accuracy_by_group(df, group_col):
    """Top-1 accuracy for each value of a column, e.g. each camera setting."""
    return (100.0 * df.groupby(group_col)["correct"].mean()).sort_values()


def summarize(df, group_col=None):
    """Overall accuracy, plus per-group and worst-group if a column is given."""
    result = {"overall": top1(df), "n_images": len(df)}
    if group_col is not None:
        per_group = accuracy_by_group(df, group_col)
        result["worst_group"] = per_group.index[0]
        result["worst_accuracy"] = per_group.iloc[0]
        result["per_group"] = per_group.to_dict()
    return result


if __name__ == "__main__":
    # Quick check with made-up predictions, no model or data needed.
    fake = pd.DataFrame({
        "label":   [1, 1, 2, 2, 3, 3],
        "pred":    [1, 0, 2, 2, 0, 0],
        "setting": ["bright", "bright", "normal", "normal", "dark", "dark"],
    })
    fake["correct"] = fake["label"] == fake["pred"]
    print(summarize(fake, group_col="setting"))
    # Expected: overall 50%, worst group "dark" at 0%