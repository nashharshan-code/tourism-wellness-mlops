"""
Pushes the deployment files (Streamlit app, Dockerfile, requirements)
to a Hugging Face Space so the model can be served publicly.

Uses the native Streamlit SDK (rather than the Docker SDK) so that Space
creation doesn't require a payment method on file with Hugging Face --
the Dockerfile is still pushed to the repo as a deployment artifact, but
the live Space runs app.py directly via HF's built-in Streamlit runtime.

Requires the environment variable HF_TOKEN to be set.
"""

import os
import tempfile
from huggingface_hub import HfApi, create_repo

# TODO: replace with your own Hugging Face username/org
HF_USERNAME = "Nashharshan"
SPACE_REPO_ID = f"{HF_USERNAME}/tourism-wellness-app"

HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOKEN)

create_repo(
    repo_id=SPACE_REPO_ID,
    repo_type="space",
    # The repos/create API only accepts "gradio" | "docker" | "static" here;
    # the actual runtime SDK (Streamlit) is picked up from the README.md
    # front matter pushed below.
    space_sdk="static",
    private=False,
    exist_ok=True,
    token=HF_TOKEN,
)

readme_content = (
    "---\n"
    "title: Tourism Wellness Package Prediction\n"
    "emoji: \U0001F3D6\n"
    "colorFrom: blue\n"
    "colorTo: green\n"
    "sdk: streamlit\n"
    "app_file: app.py\n"
    "pinned: false\n"
    "---\n"
)
with tempfile.NamedTemporaryFile(
    mode="w", suffix=".md", delete=False, encoding="utf-8"
) as tmp:
    tmp.write(readme_content)
    readme_path = tmp.name

api.upload_file(
    path_or_fileobj=readme_path,
    path_in_repo="README.md",
    repo_id=SPACE_REPO_ID,
    repo_type="space",
    token=HF_TOKEN,
)

api.upload_folder(
    repo_id=SPACE_REPO_ID,
    repo_type="space",
    folder_path="tourism_project/deployment",
    path_in_repo=".",
    token=HF_TOKEN,
)

print(f"Deployment files pushed to https://huggingface.co/spaces/{SPACE_REPO_ID}")
