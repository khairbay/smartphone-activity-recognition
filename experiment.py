"""Subject-disjoint UCI HAR experiments. Run from the project root."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

SEEDS = (0, 1, 2)
SPLIT_SEED = 42
BLOCKS = (1, 8, 16, 32)
RATES = (0.001, 0.003, 0.005)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output = Path("results")
output.mkdir(exist_ok=True)
archive = Path("har.zip")
if not archive.exists():
    urlretrieve(
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        archive,
    )
digest = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
if sha256(archive.read_bytes()).hexdigest() != digest:
    raise ValueError(
        "Unexpected UCI archive. Check the download and remove har.zip before retrying."
    )
with ZipFile(archive) as outer:
    with ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        inner.extractall(
            members=[f for f in inner.namelist() if f.startswith("UCI HAR Dataset/")]
        )

# Read activity names in the same order as the zero-based labels.
dataset_dir = Path("UCI HAR Dataset")
activity_names = [
    line.split(maxsplit=1)[1].replace("_", " ").title()
    for line in (dataset_dir / "activity_labels.txt").read_text().splitlines()
    if line.strip()
]
class_ids = np.arange(len(activity_names))

# Keep a fixed ordering for the nine channels in every window.
signal_names = [
    f"{signal}_{axis}"
    for signal in ("body_acc", "body_gyro", "total_acc")
    for axis in ("x", "y", "z")
]


def load_split(split):
    # Each signal file is (windows, 128). Stack channels along the last axis.
    folder = dataset_dir / split
    windows = np.stack(
        [
            np.loadtxt(
                folder / "Inertial Signals" / f"{name}_{split}.txt", dtype=np.float32
            )
            for name in signal_names
        ],
        axis=-1,
    )
    labels = np.loadtxt(folder / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=np.int64)
    features = np.loadtxt(folder / f"X_{split}.txt", dtype=np.float32)

    # Check that every row has one window, one label, one subject, and 561 features.
    assert windows.shape == (len(labels), 128, 9)
    assert subjects.shape == labels.shape
    assert features.shape == (len(labels), 561)
    assert np.array_equal(np.unique(labels), class_ids)
    return windows, labels, subjects, features


official_windows, official_labels, official_subjects, official_features = load_split(
    "train"
)
test_windows, test_labels, test_subjects, test_features = load_split("test")
# Choose whole validation subjects once and reuse this split across every model and seed.
training_pool = np.unique(official_subjects)
num_validation_subjects = round(0.20 * len(training_pool))
split_rng = np.random.default_rng(SPLIT_SEED)
validation_subjects = split_rng.choice(
    training_pool, num_validation_subjects, replace=False
)
validation_mask = np.isin(official_subjects, validation_subjects)
training_mask = ~validation_mask

# Check that each person belongs to exactly one partition.
training_subjects = np.unique(official_subjects[training_mask])
assert not np.intersect1d(training_subjects, validation_subjects).size
assert not np.intersect1d(official_subjects, test_subjects).size
assert np.array_equal(np.unique(official_labels[training_mask]), class_ids)
assert np.array_equal(np.unique(official_labels[validation_mask]), class_ids)
print("Fit subjects:", training_subjects)
print("Validation subjects:", np.sort(validation_subjects))
print("Test subjects:", np.unique(test_subjects))

# Compute one mean and standard deviation per channel over training windows and time steps.
training_windows = official_windows[training_mask]
channel_mean = training_windows.mean(axis=(0, 1), keepdims=True)
channel_std = training_windows.std(axis=(0, 1), keepdims=True)
channel_std = np.where(channel_std == 0, 1.0, channel_std)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

    def forward(self, windows):
        # Return six raw class scores per window.
        return self.network(windows)


# CNN: learn local patterns along time, then average the learned features over the window.
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(9, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, 6)

    def forward(self, windows):
        # Conv1d expects (batch, channels, time).
        features = self.features(windows.transpose(1, 2))
        return self.classifier(features.squeeze(-1))


# LSTM: read the nine sensor values at each time step and classify from the final hidden state.
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM(input_size=9, hidden_size=64, batch_first=True)
        self.classifier = nn.Linear(64, 6)

    def forward(self, windows):
        # batch_first keeps the input in (batch, time, channels) order.
        _, (hidden, _) = self.recurrent(windows)
        return self.classifier(hidden[-1])


def reorder(x, block, seed):
    """Draw one permutation per window, shared by all nine channels."""
    rng = np.random.default_rng(seed)
    starts = rng.random((len(x), 128 // block)).argsort(axis=1) * block
    indices = (starts[:, :, None] + np.arange(block)).reshape(len(x), 128)
    return x[torch.arange(len(x))[:, None], torch.from_numpy(indices)]


def tensor(array):
    return torch.as_tensor(array, device=device)


signals = [
    tensor((x - channel_mean) / channel_std)
    for x in (training_windows, official_windows[validation_mask], test_windows)
]
scaler = StandardScaler().fit(official_features[training_mask])
engineered = [
    tensor(scaler.transform(x))
    for x in (
        official_features[training_mask],
        official_features[validation_mask],
        test_features,
    )
]
train_y = tensor(official_labels[training_mask])
val_y = official_labels[validation_mask]
history, predictions, trials = [], {}, []


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(256)]).cpu().numpy()


def fit(name, data, rate, seed, block=128):
    torch.manual_seed(seed)
    x, val, _ = data
    if name.startswith("MLP"):
        model = MLP(x.shape[1])
    else:
        model = {"CNN": CNN, "LSTM": LSTM}[name]()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    loss = nn.CrossEntropyLoss()
    best_score = -1
    for epoch in range(1, 31):
        model.train()
        correct = torch.zeros((), device=device)
        for rows in torch.randperm(len(x), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[rows])
            correct += (logits.argmax(1) == train_y[rows]).sum()
            loss(logits, train_y[rows]).backward()
            optimizer.step()
        pred = predict(model, val)
        score = f1_score(val_y, pred, average="macro")
        history.append(
            dict(
                model=name,
                seed=seed,
                block=block,
                rate=rate,
                epoch=epoch,
                train_acc=correct.item() / len(x),
                val_acc=(pred == val_y).mean(),
                val_f1=score,
            )
        )
        if score > best_score:
            best_score, best_epoch = score, epoch
            state = deepcopy(model.state_dict())
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(state)
    print(name, block, rate, seed, best_epoch, round(best_score, 4), flush=True)
    pd.DataFrame(history).to_csv(output / "curves.csv", index=False)
    return model, best_score


def record(name, seed, train_block, test_block, pred):
    predictions[f"{name}:{seed}:{train_block}:{test_block}"] = pred
    np.savez_compressed(
        output / "predictions.npz",
        truth=test_labels,
        subject=test_subjects,
        **predictions,
    )


def shuffled_data(block, seed):
    return [reorder(x, block, 1000 * seed + split) for split, x in enumerate(signals)]


def temporal_experiment():
    winners = {}
    for name in ("CNN", "LSTM"):
        candidates = {}
        for rate in RATES:
            model, score = fit(name, signals, rate, 0)
            candidates[rate] = (model, score)
            trials.append(dict(model=name, rate=rate, validation_f1=score))
        rate = max(RATES, key=lambda lr: candidates[lr][1])
        winners[name] = (rate, candidates[rate][0])
    pd.DataFrame(trials).to_csv(output / "tuning.csv", index=False)
    for seed in SEEDS:
        for name, (rate, first) in winners.items():
            clean = first if seed == 0 else fit(name, signals, rate, seed)[0]
            record(name, seed, 128, 128, predict(clean, signals[2]))
            for block in BLOCKS:
                data = shuffled_data(block, seed)
                record(name, seed, 128, block, predict(clean, data[2]))
                retrained, _ = fit(name, data, rate, seed, block)
                record(name, seed, block, block, predict(retrained, data[2]))


def matched_inputs():
    flat = [x.flatten(1) for x in signals]
    for label, data in (("raw", flat), ("561", engineered)):
        for seed in SEEDS:
            model, _ = fit("MLP-" + label, data, 0.001, seed)
            record("MLP-" + label, seed, 128, 128, predict(model, data[2]))
        x, _, test = [v.cpu().numpy() for v in data]
        lr = LogisticRegression(max_iter=3000).fit(x, train_y.cpu().numpy())
        record("LR-" + label, 0, 128, 128, lr.predict(test))
    names = [
        line.split()[1]
        for line in (dataset_dir / "features.txt").read_text().splitlines()
    ]
    coef = pd.DataFrame(lr.coef_.T, columns=activity_names)
    coef.insert(0, "feature", names)
    coef.to_csv(output / "coefficients.csv", index_label="index")
    groups = {
        "gravity_angles": [("Gravity" in n or "gravity" in n) for n in names],
        "frequency": [n.startswith("f") for n in names],
        "jerk": ["Jerk" in n for n in names],
        "gyroscope": ["Gyro" in n for n in names],
        "gravity_means": [n.startswith("tGravityAcc-mean()") for n in names],
    }
    for group, drop in groups.items():
        keep = ~np.array(drop)
        reduced = LogisticRegression(max_iter=3000).fit(
            x[:, keep], train_y.cpu().numpy()
        )
        record("omit-" + group, 0, 128, 128, reduced.predict(test[:, keep]))


if __name__ == "__main__":
    print(device, len(train_y), len(val_y), len(test_labels))
    temporal_experiment()
    with threadpool_limits(limits=2):
        matched_inputs()
