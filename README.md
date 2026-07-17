# Covariance Geometry OSR — Streamlit App

Interactive demonstration of the Covariance-Geometry Open-Set Recognition
(OSR) pipeline across **any** MedMNIST dataset (12 supported — see the
sidebar dropdown), refactored from the original Colab notebook.

## Folder structure

```
app.py            Streamlit UI — sidebar settings + all page sections
config.py         Dataset registry + default hyperparameters
dataset.py        Dynamic MedMNIST loading, known/unknown split, DINOv2 feature extraction
covariance.py     CovariancePooling + ETFFixedClassifier (Log-Euclidean geometry)
model.py          CovarianceETFModel (+ ablation variants kept for reference)
trainer.py        Training loop with live-UI epoch callback
evaluation.py     Closed-set + open-set metrics (AUROC, AUPR, FPR95, OSCR, ...)
predict.py        Single-image inference (upload or random test sample)
utils.py          Seed/device/image helpers (no Streamlit dependency)
requirements.txt
```

No dataset name is hardcoded anywhere — picking a different dataset in the
sidebar automatically recomputes Known (even labels) / Unknown (odd
labels), reloads the data, and resets any previously trained model.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run from Google Colab

Streamlit itself just needs a public tunnel to Colab's local port 8501.
Any of localtunnel, ngrok, or Cloudflare Tunnel work — localtunnel needs
no account/token, so it's the easiest for a quick demo.

```python
# Cell 1 — install everything (Colab already has torch/torchvision)
!pip install streamlit medmnist -q
!npm install -g localtunnel -q

# Cell 2 — put all the .py files + requirements.txt from this folder
# into /content/covariance_app/ (upload them, or git clone your repo)

# Cell 3 — launch Streamlit in the background, then open the tunnel
import subprocess, time
subprocess.Popen(
    ["streamlit", "run", "/content/covariance_app/app.py",
     "--server.port", "8501", "--server.headless", "true"]
)
time.sleep(5)
!npx localtunnel --port 8501
```

`npx localtunnel` prints a public URL (e.g. `https://short-cats-fly.loca.lt`).
Open it — the first visit shows a localtunnel interstitial page asking you
to click through once; after that you're in the app. The password field on
that interstitial page (if shown) is your Colab runtime's public IP, which
you can get with `!curl https://loca.lt/mytunnelpassword` in another cell.

**ngrok alternative** (needs a free ngrok auth token):
```python
!pip install pyngrok -q
from pyngrok import ngrok
ngrok.set_auth_token("YOUR_TOKEN")
public_url = ngrok.connect(8501)
print(public_url)
```

## Notes on GPU memory

DINOv2 feature extraction runs in half precision on CUDA (as in the
original notebook) to fit Colab's T4. If you hit an out-of-memory error,
lower the sidebar batch size settings or switch the Colab runtime to a
GPU with more VRAM.

## ChestMNIST caveat

ChestMNIST is multi-label (14 findings per image) rather than
single-label. To keep the even/odd Known/Unknown split working
uniformly across every dataset, each ChestMNIST sample is reduced to its
first active finding (or 0 = "no finding" if none are active) — see
`dataset.get_scalar_labels`. This is a simplification of the original
multi-label task, not a lossless clinical read.
