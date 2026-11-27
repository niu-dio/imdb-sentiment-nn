# IMDb Sentiment Neural Network

This course project classifies English IMDb reviews as positive or negative.
Word unigram and bigram TF-IDF features feed a 64-unit PyTorch neural network.

## Data and evaluation

The [course dataset](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-400/datasets/imdb_top_500.csv)
is stored in data/imdb_top_500.csv and has 250 reviews per class. The model uses text
and label only. Ratings are excluded to avoid label leakage. Text duplicates are
grouped by normalized case and spacing. The held-out split is stratified 80/20
with seed 42. TF-IDF is fitted on the training split only.

Held-out results include accuracy, macro F1, and a confusion matrix (true labels
in rows, predicted labels in columns, ordered negative then positive). The small
sample and single-domain evaluation limit generalizability.

## Automated training and publication

A push to main or master runs GitHub Actions. It installs Python dependencies,
trains the model, smoke-tests inference, saves an Actions artifact, and publishes
the files in one Hugging Face Hub commit. Set the GitHub Actions repository
secret HF_TOKEN to a write-capable token. The workflow creates the Hub repository
if needed under the token owner's namespace and logs its URL.

| File | Purpose |
| --- | --- |
| model.pt | PyTorch weights |
| vectorizer.pkl | Fitted TF-IDF vectorizer |
| config.json | Architecture, label mapping, and package versions |
| metrics.json | Held-out metrics, split counts, and dataset checksum |

## Run a prediction

Install the dependencies with Python 3.11, then download the four files above
from Actions or Hugging Face into the model directory.

~~~bash
python -m pip install -r requirements.txt
python predict.py "The acting was excellent and the story was moving."
~~~

The score for the positive class is uncalibrated. Only load the serialized
vectorizer from a trusted repository and revision.
