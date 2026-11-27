import argparse
import json
import pickle
from pathlib import Path

import torch

from network import build_model


def main():
    parser = argparse.ArgumentParser(description="Classify one English IMDb-style review.")
    parser.add_argument("text")
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("Please provide a nonempty review.")
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    with (args.model_dir / "vectorizer.pkl").open("rb") as handle:
        vectorizer = pickle.load(handle)
    model = build_model(config["input_dim"], config["hidden_dim"])
    model.load_state_dict(torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    features = torch.from_numpy(vectorizer.transform([args.text]).toarray())
    with torch.inference_mode():
        positive = torch.sigmoid(model(features)).item()
    label = int(positive >= config["threshold"])
    print(json.dumps({"label": config["labels"][str(label)], "positive_probability": positive}))


if __name__ == "__main__":
    main()
