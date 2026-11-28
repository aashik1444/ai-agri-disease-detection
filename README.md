# AI Based Agricultural Disease Detection and Severity Analysis (live demo)

Final year project, Department of Electrical and Electronics Engineering, NIT Calicut.
Team: Aashik Sandeep, Adil C Mujeeb, Aniketh Salil, BV Dhanush. Guide: Dr. Subhash K M. Co-Guide: Dr. S N Deepa.

A web app that takes a photo of one leaf (phone camera, laptop webcam or an uploaded image) and shows:

- the disease (13 classes of apple, potato, strawberry and tomato) and the model's confidence
- **crop first**: the farmer picks the crop and only that crop's classes are allowed (result shown with and without it)
- **Not sure**: below the confidence threshold the app refers the farmer to the agricultural officer
- **severity**: diseased area as a % of the leaf (GrabCut + HSV), graded Healthy-looking / Mild / Moderate / Severe, with an overlay
- **Grad-CAM** heatmap of where the model looked
- **advice** from the action table, with its published source
- a downloadable **report card** (PNG/PDF) and a **session history** (CSV)

## Models (`models/`)

| Model | File | Threshold | Notes |
|---|---|---|---|
| Field model (default) | `MobileNetV2_leaf_adapted.keras` | 0.673 | Fine-tuned on PlantDoc field leaves |
| Lab model | `MobileNetV2_tuned.keras` | 0.615 | HPO-tuned MobileNetV2, 99.44% PlantVillage test accuracy |

The files are the trained models re-saved without the optimizer state (weights unchanged, 12 MB each).

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository `aashik1444/ai-agri-disease-detection`, branch `main`, main file `app.py`.
4. **Advanced settings** → Python **3.12**. Deploy. The first build takes about 5 minutes (TensorFlow).
5. Open the `https://....streamlit.app` link on any phone or laptop. It is HTTPS, so the browser allows the camera.

## Run locally (backup)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

To use a phone with the local copy, the phone must open an HTTPS address, so use the Cloud link for phones.
