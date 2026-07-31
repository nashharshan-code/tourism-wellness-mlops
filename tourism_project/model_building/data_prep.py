"""
Data preparation for the Wellness Tourism Package prediction project.

- Loads the raw dataset directly from the Hugging Face dataset space.
- Cleans the data and removes unnecessary columns.
- Splits the cleaned dataset into train/test sets and saves them locally.
- Uploads the resulting train/test datasets back to the Hugging Face
  dataset space.

Requires the environment variable HF_TOKEN to be set.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, hf_hub_download

# TODO: replace with your own Hugging Face username/org
HF_USERNAME = "nashharshan"
DATASET_REPO_ID = f"{HF_USERNAME}/tourism-wellness-dataset"

HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOKEN)

# ---------------------------------------------------------------------
# 1. Load the raw dataset directly from the Hugging Face dataset space
# ---------------------------------------------------------------------
raw_path = hf_hub_download(
    repo_id=DATASET_REPO_ID,
    filename="tourism.csv",
    repo_type="dataset",
    token=HF_TOKEN,
)
df = pd.read_csv(raw_path)
print(f"Loaded raw data: {df.shape}")

# ---------------------------------------------------------------------
# 2. Data cleaning
# ---------------------------------------------------------------------
# Drop identifier / index columns that carry no predictive signal
df = df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns])

# Fix inconsistent category labels
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# Remove exact duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

print(f"Cleaned data: {df.shape}")

# ---------------------------------------------------------------------
# 3. Train/test split (stratified on the target)
# ---------------------------------------------------------------------
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["ProdTaken"],
)

# ---------------------------------------------------------------------
# 4. Save locally
# ---------------------------------------------------------------------
os.makedirs("tourism_project/data", exist_ok=True)
train_path = "tourism_project/data/train.csv"
test_path = "tourism_project/data/test.csv"
train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

# ---------------------------------------------------------------------
# 5. Upload train/test back to the Hugging Face dataset space
# ---------------------------------------------------------------------
api.upload_file(
    path_or_fileobj=train_path,
    path_in_repo="train.csv",
    repo_id=DATASET_REPO_ID,
    repo_type="dataset",
    token=HF_TOKEN,
)
api.upload_file(
    path_or_fileobj=test_path,
    path_in_repo="test.csv",
    repo_id=DATASET_REPO_ID,
    repo_type="dataset",
    token=HF_TOKEN,
)
print(f"Train/test uploaded to https://huggingface.co/datasets/{DATASET_REPO_ID}")
