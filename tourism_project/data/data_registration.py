"""
Registers the raw tourism dataset on the Hugging Face Hub dataset space.

Requires the environment variable HF_TOKEN to be set (a Hugging Face
access token with write permission).
"""

import os
from huggingface_hub import HfApi, create_repo

# TODO: replace with your own Hugging Face username/org
HF_USERNAME = "nashharshan"
DATASET_REPO_ID = f"{HF_USERNAME}/tourism-wellness-dataset"

HF_TOKEN = os.environ.get("HF_TOKEN")

api = HfApi(token=HF_TOKEN)

create_repo(
    repo_id=DATASET_REPO_ID,
    repo_type="dataset",
    private=False,
    exist_ok=True,
    token=HF_TOKEN,
)

api.upload_file(
    path_or_fileobj="tourism_project/data/tourism.csv",
    path_in_repo="tourism.csv",
    repo_id=DATASET_REPO_ID,
    repo_type="dataset",
    token=HF_TOKEN,
)

print(f"Raw dataset registered at https://huggingface.co/datasets/{DATASET_REPO_ID}")
