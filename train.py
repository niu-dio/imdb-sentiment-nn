import argparse
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from network import build_model

ROOT = Path(__file__).resolve().parent
SEED = 42
HIDDEN_DIM = 64
BATCH_SIZE = 64


def load_reviews(path: Path):
    reviews = {}
    conflicts = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not {"text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("The CSV must have text and label columns.")
        for row in reader:
            text = row["text"].strip()
            if not text:
                continue
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError("IMDb labels must be binary (0 or 1).")
            key = re.sub(r"\s+", " ", text.casefold())
            if key in reviews and reviews[key][1] != label:
                conflicts.add(key)
            reviews.setdefault(key, (text, label))
    return [review for key, review in reviews.items() if key not in conflicts]


def evaluate(model, features, labels):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(labels), BATCH_SIZE):
            batch = torch.from_numpy(features[offset:offset + BATCH_SIZE].toarray())
            logits = model(batch).squeeze(1)
            predictions.extend((logits >= 0).int().tolist())
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "imdb_top_500.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "model")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    reviews = load_reviews(args.data)
    texts, labels = zip(*reviews)
    train_text, test_text, train_labels, test_labels = train_test_split(
        list(texts), list(labels), test_size=0.2, stratify=labels, random_state=SEED,
    )
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=2,
        max_features=8000, dtype=np.float32,
    )
    train_features = vectorizer.fit_transform(train_text)
    test_features = vectorizer.transform(test_text)
    train_set = TensorDataset(
        torch.from_numpy(train_features.toarray()),
        torch.tensor(train_labels, dtype=torch.float32),
    )
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    model = build_model(train_features.shape[1], HIDDEN_DIM)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_function = nn.BCEWithLogitsLoss()
    epochs = 10
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for features, labels in loader:
            optimizer.zero_grad()
            loss = loss_function(model(features).squeeze(1), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        print(f"Epoch {epoch + 1:02d}/{epochs}: train loss {loss_sum / len(train_set):.4f}")

    metrics = evaluate(model, test_features, test_labels)
    metrics.update({
        "train_examples": len(train_labels),
        "test_examples": len(test_labels),
        "test_label_counts": {str(i): test_labels.count(i) for i in (0, 1)},
        "split_seed": SEED,
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
    })
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "model.pt")
    with (args.output / "vectorizer.pkl").open("wb") as handle:
        pickle.dump(vectorizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(args.output / "config.json", {
        "architecture": "tfidf_mlp", "input_dim": train_features.shape[1],
        "hidden_dim": HIDDEN_DIM, "labels": {"0": "negative", "1": "positive"},
        "threshold": 0.5, "torch_version": torch.__version__,
        "scikit_learn_version": sklearn.__version__,
    })
    write_json(args.output / "metrics.json", metrics)
    (args.output / "README.md").write_text(f"""---
language: en
pipeline_tag: text-classification
tags:
- pytorch
- scikit-learn
- sentiment-analysis
---

# IMDb sentiment neural network

Binary classification of English IMDb reviews. TF-IDF unigrams and bigrams feed
a PyTorch multilayer perceptron with one 64-unit hidden layer. This is a course
project, trained and published automatically by GitHub Actions.

| Held-out metric | Result |
| --- | ---: |
| Accuracy | {metrics['accuracy']:.4f} |
| Macro F1 | {metrics['macro_f1']:.4f} |
| Test examples | {metrics['test_examples']} |

The split is stratified and the vectorizer is fitted on training reviews only.
See the [source and inference instructions](https://github.com/niu-dio/imdb-sentiment-nn).
This model is evaluated within the IMDb domain. Terms absent from the vocabulary
are ignored. It may misclassify sarcasm, mixed opinions, or out-of-domain text.
Only load the pickle from a trusted repository and revision.
""", encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
