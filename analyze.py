"""Compute paired comparisons from saved predictions without retraining."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

root = Path("results")
data = np.load(root / "predictions.npz")
truth, subjects = data["truth"], data["subject"]
activities = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]
scores, classes, people, matrices = [], [], [], []
for key in data.files:
    if ":" not in key:
        continue
    name, seed, train, test = key.split(":")
    run = dict(model=name, seed=int(seed), train=int(train), test=int(test))
    pred = data[key]
    p, r, f, n = precision_recall_fscore_support(
        truth, pred, labels=range(6), average=None, zero_division=0
    )
    scores.append(dict(**run, accuracy=(truth == pred).mean(), macro_f1=f.mean()))
    for i, activity in enumerate(activities):
        classes.append(
            dict(
                **run,
                activity=activity,
                precision=p[i],
                recall=r[i],
                f1=f[i],
                count=n[i],
            )
        )
        matrices.append(
            dict(
                **run,
                actual=activity,
                **dict(zip(activities, confusion_matrix(truth, pred)[i])),
            )
        )
    for person in np.unique(subjects):
        mask = subjects == person
        correct = (truth[mask] == pred[mask]).sum()
        people.append(
            dict(
                **run,
                subject=person,
                windows=mask.sum(),
                correct=correct,
                accuracy=correct / mask.sum(),
            )
        )

for table, rows in [
    ("scores", scores),
    ("classes", classes),
    ("subjects", people),
    ("confusion", matrices),
]:
    pd.DataFrame(rows).to_csv(root / f"{table}.csv", index=False)


def paired(rows, index, metric, count):
    clean = pd.DataFrame(rows).query(
        "train == 128 and test == 128 and model in ['CNN','LSTM']"
    )
    values = clean.pivot(index=[index, count, "seed"], columns="model", values=metric)
    values["gap_pp"] = 100 * (values.CNN - values.LSTM)
    values["extra_correct"] = values.gap_pp * values.index.get_level_values(count) / 100
    if metric != "accuracy":
        del values["extra_correct"]
    means = values.groupby(level=[0, 1]).mean()
    means.to_csv(root / f"paired_{index}.csv")
    print(means.round(4))


paired(people, "subject", "accuracy", "windows")
paired(classes, "activity", "f1", "count")
summary = (
    pd.DataFrame(scores)
    .groupby(["model", "train", "test"])[["accuracy", "macro_f1"]]
    .agg(["mean", "std"])
)
print(summary.round(4))
summary.to_csv(root / "summary.csv")

plt.rcParams.update(
    {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
)
curves = pd.read_csv(root / "curves.csv")
tuning = pd.read_csv(root / "tuning.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.1), sharey=True, layout="constrained")
for ax, model in zip(axes, ["CNN", "LSTM"]):
    trials = tuning[tuning.model == model]
    rate = trials.loc[trials.validation_f1.idxmax(), "rate"]
    subset = curves.query("model == @model and block == 128 and rate == @rate")
    for seed, run in subset.groupby("seed"):
        for column, color in [("train_acc", "#166483"), ("val_acc", "#b04b17")]:
            ax.plot(
                run.epoch,
                100 * run[column],
                color=color,
                alpha=0.8,
                label=column.split("_")[0] if seed == 0 else None,
            )
    ax.set(title=model, xlabel="Epoch")
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend(frameon=False)
fig.savefig(root / "learning.pdf")
plt.close(fig)

frame = pd.DataFrame(classes)
fig, axes = plt.subplots(2, 2, figsize=(7, 4.1), layout="constrained")
for col, model in enumerate(["CNN", "LSTM"]):
    subset = frame[frame.model == model]
    for row, mode in enumerate(["Test only", "Retrained"]):
        ax = axes[row, col]
        part = subset[subset.train == (128 if row == 0 else subset.test)]
        grid = part.pivot_table(index="activity", columns="test", values="f1").loc[
            activities
        ]
        values = 100 * grid.to_numpy()
        ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="white" if value > 65 else "#142636",
            )
        ax.set_yticks(range(6), activities)
        ax.set_xticks(range(5), ["1", "8", "16", "32", "Intact"])
        ax.set_title(f"{model} / {mode}", fontsize=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
fig.savefig(root / "order.pdf")

# Pool counts across seeds, then normalize each true activity separately.
counts = pd.DataFrame(matrices).query("train == 128 and test == 128")
fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
labels = ["Walk", "Up", "Down", "Sit", "Stand", "Lie"]
for ax, name in zip(
    axes.flat, ["LR-raw", "MLP-raw", "LR-561", "MLP-561", "CNN", "LSTM"]
):
    table = (
        counts[counts.model == name].groupby("actual")[activities].sum().loc[activities]
    )
    percent = table.to_numpy() / table.sum(axis=1).to_numpy()[:, None] * 100
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    for (i, j), value in np.ndenumerate(percent):
        if value > 0:
            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="white" if value > 65 else "#142636",
            )
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(6), labels)
    ax.set_title(name)
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.tick_params(length=0)
fig.savefig(root / "confusion.pdf")

