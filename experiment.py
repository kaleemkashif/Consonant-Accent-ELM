"""Accent classification using labeled consonant intervals."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import extract

PHONES = tuple("pbtdkg")


def load(manifest, phone):
    features, labels, speakers = [], [], []
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"wav", "phone", "start", "end", "speaker", "accent"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected columns {sorted(required)}")
        for row in reader:
            if row["phone"].strip().lower().strip("/") != phone:
                continue
            path = (manifest.parent / row["wav"].strip()).resolve()
            bounds = [float(row[k]) if row[k].strip() else None for k in ("start", "end")]
            key = (path, *bounds)
            if key in seen:
                raise ValueError(f"Duplicate interval on line {reader.line_num}")
            seen.add(key)
            label, speaker = row["accent"].strip(), row["speaker"].strip()
            if not label or not speaker:
                raise ValueError(f"Missing label or speaker on line {reader.line_num}")
            features.append(extract(path, *bounds))
            labels.append(label)
            speakers.append(speaker)
    if len(set(labels)) < 2:
        raise ValueError(f"Need at least two accent classes for /{phone}/")
    return np.stack(features), np.array(labels), np.array(speakers)


def hidden(x, weights, bias):
    projection = x @ weights + bias
    return projection / (1 + np.abs(projection))


def fit(x, labels, width, seed, penalty):
    if width < 1 or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Hidden width and ridge penalty must be positive")
    scaler = StandardScaler().fit(x)
    rng = np.random.default_rng(seed)
    weights = rng.normal(scale=x.shape[1] ** -0.5, size=(x.shape[1], width))
    bias = rng.uniform(-1, 1, width)
    h = hidden(scaler.transform(x), weights, bias)
    classes, indices = np.unique(labels, return_inverse=True)
    targets = np.eye(len(classes))[indices]
    gram = h.T @ h
    gram.flat[::width + 1] += penalty
    beta = solve(gram, h.T @ targets, assume_a="pos")
    return dict(mean=scaler.mean_, scale=scaler.scale_, weights=weights, bias=bias,
                beta=beta, classes=classes)


def predict(model, x):
    standardized = (x - model["mean"]) / model["scale"]
    scores = hidden(standardized, model["weights"], model["bias"]) @ model["beta"]
    return model["classes"][scores.argmax(axis=1)]


def folds(labels, speakers, count, seed):
    people = np.unique(speakers)
    strata = []
    for speaker in people:
        accents = np.unique(labels[speakers == speaker])
        if len(accents) != 1:
            raise ValueError(f"Conflicting accent labels for speaker {speaker}")
        strata.append(accents[0])
    if count < 2 or np.unique(strata, return_counts=True)[1].min() < count:
        raise ValueError("Each accent needs at least one distinct speaker per fold")
    splitter = StratifiedKFold(count, shuffle=True, random_state=seed)
    for train, test in splitter.split(people, strata):
        yield np.isin(speakers, people[train]), np.isin(speakers, people[test])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("manifest", type=Path)
        cmd.add_argument("--phone", choices=PHONES, required=True)
        cmd.add_argument("--hidden", type=int, default=600)
        cmd.add_argument("--ridge", type=float, default=0.01)
        cmd.add_argument("--seed", type=int, default=42)
        if name == "train":
            cmd.add_argument("model", type=Path)
        else:
            cmd.add_argument("--folds", type=int, default=5)
    infer = commands.add_parser("predict")
    infer.add_argument("model", type=Path)
    infer.add_argument("wav", type=Path)
    infer.add_argument("--start", type=float)
    infer.add_argument("--end", type=float)
    args = parser.parse_args()
    if args.cmd == "predict":
        with np.load(args.model, allow_pickle=False) as model:
            x = extract(args.wav, args.start, args.end)[None, :]
            print(f"/{model['phone']}/ accent prediction: {predict(model, x)[0]}")
        return
    x, y, speakers = load(args.manifest, args.phone)
    if args.cmd == "train":
        model = fit(x, y, args.hidden, args.seed, args.ridge)
        with args.model.open("wb") as stream:
            np.savez_compressed(stream, phone=args.phone, **model)
        print(f"Saved /{args.phone}/ model trained on {len(x)} tokens")
        return
    estimates = {name: np.empty_like(y) for name in ("ELM", "SVM")}
    for fold, (train, test) in enumerate(folds(y, speakers, args.folds, args.seed), 1):
        model = fit(x[train], y[train], args.hidden, args.seed, args.ridge)
        estimates["ELM"][test] = predict(model, x[test])
        scaler = StandardScaler().fit(x[train])
        svm = SVC(C=1, gamma=0.04).fit(scaler.transform(x[train]), y[train])
        estimates["SVM"][test] = svm.predict(scaler.transform(x[test]))
        print(f"Fold {fold}: {len(set(speakers[test]))} held-out speakers, {test.sum()} tokens")
    for name, predicted in estimates.items():
        print(f"/{args.phone}/ {name} pooled accuracy: {accuracy_score(y, predicted):.4f}")
        print(classification_report(y, predicted, zero_division=0, digits=4))


if __name__ == "__main__":
    main()
