# Tourism Wellness Package — MLOps Project: Setup & Submission Guide

This guide walks you through everything needed to turn the prepared code
into a finished, submittable project. Follow it top to bottom — each
section builds on the previous one.

## 0. What's already done for you

| File | Purpose |
|---|---|
| `Tourism_Wellness_MLOps_Project.ipynb` | The completed notebook — every cell has real code in it |
| `tourism_project/data/data_registration.py` | Uploads the raw CSV to a Hugging Face **dataset** repo |
| `tourism_project/model_building/data_prep.py` | Cleans data, splits train/test, uploads both to the dataset repo |
| `tourism_project/model_building/train_model.py` | Trains + tunes XGBoost, logs to MLflow, registers the best model on the HF **model** hub |
| `tourism_project/deployment/app.py` | Streamlit app that loads the model and predicts |
| `tourism_project/deployment/Dockerfile`, `requirements.txt` | Container config for the HF **Space** |
| `tourism_project/deployment/hosting.py` | Pushes the Streamlit app + Dockerfile to an HF Space |
| `requirements.txt` (root) | Dependencies for the GitHub Actions pipeline |
| `.github/workflows/pipeline.yml` | CI/CD pipeline: register → prep → train → deploy on every push to `main` |

**Nothing here has been run or pushed anywhere** — that's what this guide covers.

---

## 1. Create accounts & tokens

1. **Hugging Face account** — [huggingface.co/join](https://huggingface.co/join) if you don't have one.
   - Go to **Settings → Access Tokens → New token**, type = **Write**, and copy it somewhere safe. You'll paste it into the notebook when prompted (it is never saved to disk).
2. **GitHub account** — you likely already have one for this course.
   - Create a **new empty repository** (e.g. `tourism-wellness-mlops`). Don't initialize it with a README — the notebook will push files into it.
   - Generate a **classic Personal Access Token**: GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token. Scopes: `repo` (full control of repositories). Copy it somewhere safe.

---

## 2. Replace the placeholders

Every script uses `<your-hf-username>` as a stand-in for your real Hugging Face username/org. Replace it in all **5** files:

- `tourism_project/data/data_registration.py`
- `tourism_project/model_building/data_prep.py`
- `tourism_project/model_building/train_model.py`
- `tourism_project/deployment/app.py`
- `tourism_project/deployment/hosting.py`

```bash
grep -rl "<your-hf-username>" tourism_project/ | xargs sed -i 's/<your-hf-username>/YOUR_ACTUAL_USERNAME/g'
```

This creates three HF repos under your account the first time the notebook runs (auto-created, since the scripts pass `exist_ok=True`):
- `YOUR_USERNAME/tourism-wellness-dataset` (dataset)
- `YOUR_USERNAME/tourism-wellness-model` (model)
- `YOUR_USERNAME/tourism-wellness-app` (Space)

You don't need to create these manually — the scripts do it. You only need the write-access token from Step 1.

---

## 3. Run the notebook end-to-end

Open `Tourism_Wellness_MLOps_Project.ipynb` in **Google Colab** (recommended, matches the course's intended flow) or Jupyter.

Run every cell **in order, top to bottom**:

1. **Data Registration** cells — you'll be prompted for your HF token (`getpass`, hidden input). This writes `data_registration.py` and runs it, pushing the raw CSV to your HF dataset repo.
2. **Data Preparation** cells — cleans the data, splits train/test, uploads both back to the same dataset repo.
3. **Model Training and Registration** cells — tunes XGBoost with `GridSearchCV`, logs params/metrics to MLflow, prints test-set metrics (accuracy, precision, recall, F1, ROC-AUC), and pushes the best model to your HF model repo.
4. **Deployment** cells (Dockerfile, Streamlit app, `requirements.txt`) — just write files, nothing to configure.
5. **Hosting** cell — pushes the app/Dockerfile/requirements to your HF Space and prints the Space URL. First deploy takes a few minutes to build — check `https://huggingface.co/spaces/YOUR_USERNAME/tourism-wellness-app`.
   - The Space is created with the **native Streamlit SDK**, not the Docker SDK. Hugging Face requires a payment method on file before it will let you create a Docker-SDK Space (an anti-abuse measure, even though the hardware itself is free) — the Streamlit SDK avoids that entirely, no card needed. The Dockerfile still lives in the repo as a deployment artifact for the rubric, but the live Space runs `app.py` directly through HF's built-in Streamlit runtime rather than through the container.
6. **MLOps Pipeline with GitHub Actions Workflow** — read the note, then continue to Step 4 below before running the last two code cells.

Leave the notebook open — you'll come back to finish the GitHub cells after Step 4.

---

## 4. Push the code to GitHub

In the notebook's **Github Authentication and Push Files** section, there are two code cells with placeholders:

```
<-------GitHub Email Address------->
<--------GitHub UserName--------->
<--------GitHub Reponame--------->
<--------GitHub Token--------->
```

Replace all of them with your real GitHub email, username, the repo name you created in Step 1, and the personal access token you generated. Then run both cells. This will:
- Clone your empty GitHub repo into the Colab runtime
- Move the `tourism_project/` folder and root `requirements.txt` into it
- Commit and push everything to `main`

**Do not commit your HF token or GitHub token anywhere in the repo.** They should only ever be typed into the `getpass` prompt or the push command — never saved into a `.py` or `.ipynb` cell that gets pushed.

---

## 5. Add the `.github/workflows/pipeline.yml` file

The completed YAML is shown in the notebook's markdown cell (also saved locally at `.github/workflows/pipeline.yml`). To add it to your GitHub repo:

1. Open your repo on GitHub.com.
2. Create the folder path `.github/workflows/` (GitHub lets you type the full path as the filename when adding a new file).
3. Name the file `pipeline.yml` and paste in the YAML content.
4. Commit directly to `main`.

## 6. Add your Hugging Face token as a GitHub secret

The pipeline needs `HF_TOKEN` to authenticate with Hugging Face when it runs in CI:

1. In your GitHub repo: **Settings → Secrets and variables → Actions → New repository secret**.
2. Name: `HF_TOKEN`. Value: the same write-access HF token from Step 1.
3. Save.

Committing `pipeline.yml` (or any subsequent push to `main`) will now automatically trigger the 4-job pipeline: **register-dataset → data-prep → model-traning → deploy-hosting**. Watch it run under your repo's **Actions** tab.

---

## 7. Take screenshots & fill in the Output Evaluation section

Back in the notebook, under **Output Evaluation**:

- **GitHub**: paste the repo URL, and add a screenshot of (a) the repo's folder structure and (b) a successful (green) Actions run. In Jupyter/Colab you can embed an image with:
  ```markdown
  ![GitHub folder structure](github_structure.png)
  ![Workflow run](github_actions.png)
  ```
  (Upload the screenshot files into the Colab session or notebook directory first, or just paste the image directly into a Markdown cell if your notebook UI supports it.)
- **Streamlit on Hugging Face**: paste the Space URL (`https://huggingface.co/spaces/YOUR_USERNAME/tourism-wellness-app`) and a screenshot of the running app.

Also fill in the two link placeholders in the **Insights and Summary** section near the end of the notebook.

---

## 8. Export to HTML and submit

The submission must be a single `.html` file (this is just the export format — everything above still has to have actually happened first).

- **Jupyter**: File → Download as → HTML.
- **Colab**: File → Download → Download `.ipynb`, then convert using the link provided in the assignment doc (or `jupyter nbconvert --to html your_notebook.ipynb` if you have Jupyter installed locally).

Double-check before submitting:

- [ ] All cells ran top-to-bottom with no errors, outputs visible
- [ ] HF dataset repo has `tourism.csv`, `train.csv`, `test.csv`
- [ ] HF model repo has the registered model
- [ ] HF Space is running and reachable
- [ ] GitHub repo has `tourism_project/`, root `requirements.txt`, and `.github/workflows/pipeline.yml`
- [ ] GitHub Actions run completed successfully (all 4 jobs green)
- [ ] `HF_TOKEN` secret set in GitHub, not hardcoded anywhere
- [ ] Links + screenshots pasted into the Output Evaluation section
- [ ] Notebook exported as a single `.html` file
