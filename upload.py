import os
from pathlib import Path

from huggingface_hub import HfApi

ARTIFACTS = ["model.pt", "vectorizer.pkl", "config.json", "metrics.json", "README.md"]


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("Missing HF_TOKEN. Add it in GitHub Actions repository secrets.")
    api = HfApi(token=token)
    owner = api.whoami()["name"]
    repo_id = f"{owner}/imdb-sentiment-nn"
    missing = [name for name in ARTIFACTS if not (Path("model") / name).is_file()]
    if missing:
        raise SystemExit(f"Missing model files: {missing}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        folder_path="model",
        repo_type="model",
        allow_patterns=ARTIFACTS,
        commit_message=f"Publish trained IMDb classifier ({os.getenv('GITHUB_SHA', '')[:12]})",
    )
    print(f"Hugging Face model: https://huggingface.co/{repo_id}/tree/main")
    print(f"Hugging Face commit: {commit.oid}")


if __name__ == "__main__":
    main()
