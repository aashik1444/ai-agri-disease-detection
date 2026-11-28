"""Core logic for the leaf disease demo.

Everything here is taken from the project notebooks (Severity_Decision_Support.ipynb and
HPO_Plant_Disease.ipynb) so the web app gives the same answers as the reported results.
"""
import io
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 224
HERE = os.path.dirname(os.path.abspath(__file__))

# Class order used in training (sorted PlantVillage folder names).
CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Early_blight", "Tomato___Leaf_Mold", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]
CROPS = ["Apple", "Potato", "Strawberry", "Tomato"]

PRETTY = {
    "Apple___Apple_scab": "Apple scab", "Apple___Black_rot": "Apple black rot",
    "Apple___Cedar_apple_rust": "Cedar apple rust", "Apple___healthy": "Healthy apple leaf",
    "Potato___Early_blight": "Potato early blight", "Potato___Late_blight": "Potato late blight",
    "Potato___healthy": "Healthy potato leaf", "Strawberry___Leaf_scorch": "Strawberry leaf scorch",
    "Strawberry___healthy": "Healthy strawberry leaf", "Tomato___Early_blight": "Tomato early blight",
    "Tomato___Leaf_Mold": "Tomato leaf mold", "Tomato___Tomato_mosaic_virus": "Tomato mosaic virus",
    "Tomato___healthy": "Healthy tomato leaf",
}

# The two trained models and the "not sure" threshold chosen for each in the project.
MODELS = {
    "Field model (leaf-adapted MobileNetV2)": {
        "file": "MobileNetV2_leaf_adapted.keras", "threshold": 0.673,
        "note": "Fine-tuned on real field leaves (PlantDoc). Best for photos you take yourself.",
    },
    "Lab model (tuned MobileNetV2)": {
        "file": "MobileNetV2_tuned.keras", "threshold": 0.615,
        "note": "Trained on PlantVillage lab photos (99.44% test accuracy). Best for dataset-style images.",
    },
}

# Severity grade cut-offs (% of leaf area diseased). 25% and above is "Severe".
GRADE_CUTOFFS = {"Healthy-looking": 2, "Mild": 10, "Moderate": 25}


def is_healthy(cls):
    return "healthy" in cls.lower()


def crop_of(cls):
    return cls.split("___")[0]


# ----------------------------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------------------------
def load_image(file_bytes):
    """Phone photos: fix rotation from EXIF, convert to RGB, cap the size."""
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((1600, 1600))
    return np.array(img)


def model_input(rgb):
    """Same preprocessing as training: resize to 224 x 224, round to 8-bit, scale to 0..1.
    The model itself multiplies by 255 and applies MobileNetV2's own preprocessing."""
    import tensorflow as tf
    x = tf.image.resize(rgb, [IMG_SIZE, IMG_SIZE])
    x = tf.clip_by_value(tf.round(x), 0, 255) / 255.0
    return tf.cast(x, tf.float32)


# ----------------------------------------------------------------------------------------
# Model, crop first and the "not sure" rule
# ----------------------------------------------------------------------------------------
def load_model(path):
    import keras
    return keras.models.load_model(path, compile=False)


def predict(model, x01):
    return model(x01[None], training=False).numpy()[0].astype(np.float64)


def restrict_to_crop(p, crop):
    """Crop first: keep only the chosen crop's classes and rescale them to sum to 1."""
    mask = np.array([crop_of(c) == crop for c in CLASSES], dtype=float)
    q = p * mask
    return q / q.sum() if q.sum() > 0 else mask / mask.sum()


def decide(p, threshold):
    order = np.argsort(p)[::-1]
    top, second = int(order[0]), int(order[1])
    conf = float(p[top])
    return {"cls": CLASSES[top], "conf": conf, "runner_up": CLASSES[second],
            "runner_conf": float(p[second]), "not_sure": conf < threshold}


# ----------------------------------------------------------------------------------------
# Grad-CAM (computed on the pre-softmax class score, as in the report)
# ----------------------------------------------------------------------------------------
class GradCAM:
    def __init__(self, model):
        import tensorflow as tf
        self.tf = tf
        self.base = next(l for l in model.layers if hasattr(l, "layers") and len(l.layers) > 50)
        dense = [l for l in model.layers if l.__class__.__name__ == "Dense"]
        (self.W1, self.B1), (self.W2, self.B2) = [
            [tf.constant(w, tf.float32) for w in d.get_weights()] for d in dense]

    def __call__(self, x01, cls_index):
        tf = self.tf
        x = x01[None] * 255.0 / 127.5 - 1.0                      # MobileNetV2 preprocessing
        feats = tf.cast(self.base(x, training=False), tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(feats)
            h = tf.reduce_mean(feats, axis=(1, 2))
            h = tf.nn.relu(tf.matmul(h, self.W1) + self.B1)
            logits = tf.matmul(h, self.W2) + self.B2
            score = logits[0, cls_index]
        grads = tape.gradient(score, feats)[0]
        weights = tf.reduce_mean(grads, axis=(0, 1))
        cam = tf.nn.relu(tf.reduce_sum(feats[0] * weights, axis=-1)).numpy()
        return cam / (cam.max() + 1e-8)


def cam_overlay(rgb, cam):
    h, w = rgb.shape[:2]
    heat = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8(0.55 * rgb + 0.45 * heat)


# ----------------------------------------------------------------------------------------
# Severity: GrabCut leaf segmentation + colour rule (unchanged from the notebook)
# ----------------------------------------------------------------------------------------
def segment_leaf(bgr):
    """Returns (leaf_mask, lesion_mask, severity_percent)."""
    f = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(int)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ff = f.astype(np.float32); ssum = ff.sum(axis=2) + 1e-6
    chrom = np.stack([ff[:, :, 2] / ssum, ff[:, :, 1] / ssum], axis=2)
    b = 6
    border = np.zeros(h.shape, bool); border[:b] = border[-b:] = True; border[:, :b] = border[:, -b:] = True
    dist = np.linalg.norm(chrom - np.median(chrom[border], axis=0), axis=2) * 100
    board_v, board_h = np.median(v[border]), np.median(h[border])
    hue_gap = np.minimum(np.abs(h - board_h), 180 - np.abs(h - board_h))

    green = (h >= 30) & (h <= 105) & (s >= 22) & (v >= 30)
    sure_leaf = cv2.erode(((green & (s >= 45)) | (dist > 10)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    shadow = (hue_gap <= 25) & (s < 90) & (v < 0.85 * board_v) & ~green

    gc = np.full(h.shape, cv2.GC_PR_BGD, np.uint8)
    gc[green | (dist > 6)] = cv2.GC_PR_FGD
    gc[sure_leaf] = cv2.GC_FGD
    gc[shadow] = cv2.GC_BGD
    gc[border] = cv2.GC_BGD
    if (gc == cv2.GC_FGD).sum() >= 50:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.setRNGSeed(0)  # GrabCut uses random k-means init; fix it so the same photo gives the same %
        cv2.grabCut(f, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (cc == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf = np.zeros_like(m); cv2.drawContours(leaf, cnts, -1, 255, cv2.FILLED)
    leaf = leaf > 0

    hsv_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(int)
    hr, sr, vr = hsv_raw[:, :, 0], hsv_raw[:, :, 1], hsv_raw[:, :, 2]
    healthy_tissue = (hr >= 34) & (hr <= 105) & (sr >= 25) & (vr >= 25)
    glare = (sr < 30) & (vr > 200)
    lesion = leaf & ~healthy_tissue & ~glare & ~shadow
    lesion = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    pct = 100.0 * lesion.sum() / max(int(leaf.sum()), 1)
    return leaf, lesion, pct


def severity(rgb, work_size=320):
    """Run the severity method on a working copy (phone photos are large)."""
    h, w = rgb.shape[:2]
    scale = work_size / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    leaf, lesion, pct = segment_leaf(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    return small, leaf, lesion, pct


def grade(pct):
    for name, cut in GRADE_CUTOFFS.items():
        if pct < cut:
            return name
    return "Severe"


def severity_overlay(small_rgb, leaf, lesion):
    out = small_rgb.copy()
    out[lesion] = (0.35 * out[lesion] + 0.65 * np.array([220, 30, 30])).astype(np.uint8)
    cnts, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 210, 0), 2)
    return out


# ----------------------------------------------------------------------------------------
# Action table (sources as cited in the report, Appendix II)
# ----------------------------------------------------------------------------------------
ACTIONS = {
    "Apple___Apple_scab": ("Rake and destroy fallen leaves (the fungus survives in them); prune for airflow; prefer scab-resistant varieties.",
                           "Protectant fungicide programme in spring as per the local advisory.",
                           "University of Nebraska-Lincoln Extension; UNH Extension (apple scab fact sheets)"),
    "Apple___Black_rot": ("Prune out cankers and dead wood; remove mummified fruit from the tree and the ground.",
                          "Protectant fungicide cover sprays as per the local advisory.",
                          "Penn State Extension (black rot and frogeye leaf spot)"),
    "Apple___Cedar_apple_rust": ("Needs juniper/red cedar to complete its cycle: remove galls from nearby junipers; plant resistant varieties.",
                                 "Fungicide from pink bud stage to 1 to 2 weeks after petal fall, at labelled intervals.",
                                 "University of Illinois Extension (cedar apple rust)"),
    "Potato___Early_blight": ("Mostly hits stressed and older foliage: keep plants well fed and irrigated; remove crop debris; rotate crops.",
                              "Broad-spectrum protectant fungicide; rotate modes of action to avoid resistance.",
                              "UC IPM (early blight); NDSU Potato Extension"),
    "Potato___Late_blight": ("URGENT: spreads fast in cool, wet weather. Remove culls and volunteer plants; use healthy seed tubers.",
                             "Spray a protectant fungicide such as mancozeb or chlorothalonil as per the CPRI advisory; at very high severity CPRI advises haulm cutting and harvesting 15 to 20 days later.",
                             "ICAR-Central Potato Research Institute late blight advisory"),
    "Strawberry___Leaf_scorch": ("Remove infected leaves and old residue (the fungus overwinters in them); plant where air drains well and sun is good.",
                                 "Fungicide programme as per the local small-fruit guide; resistant cultivars help.",
                                 "NC State Extension; Ohio State University (leaf scorch)"),
    "Tomato___Early_blight": ("Remove and destroy crop debris; rotate with a non-solanaceous crop; field sanitation; avoid water stress.",
                              "Seed treatment with Trichoderma asperellum; fungicide sprays as per the TNAU crop protection guide.",
                              "TNAU Agritech portal (tomato diseases)"),
    "Tomato___Leaf_Mold": ("Driven by humidity above about 85%: ventilate, space and prune plants for airflow, avoid wetting leaves, remove infected leaves.",
                           "Protective fungicide as per the local advisory if humidity cannot be lowered.",
                           "UConn IPM (tomato leaf mold)"),
    "Tomato___Tomato_mosaic_virus": ("NO CURE: remove and destroy infected plants (do not compost); disinfect tools and wash hands; use resistant varieties and clean seed.",
                                     "No chemical treatment works for a virus.",
                                     "University of Minnesota Extension (tomato viruses)"),
}
for _c in CLASSES:
    if is_healthy(_c):
        ACTIONS[_c] = ("No disease detected. Keep up regular scouting.", "None needed.", "")


def recommend(cls, pct, not_sure):
    cultural, chemical, src = ACTIONS[cls]
    if not_sure:
        return "NOT SURE: show this leaf to the Krishi Bhavan / KVK agricultural officer before treating.", src
    if is_healthy(cls) or "virus" in cls.lower():
        return cultural, src
    g = grade(pct)
    if g in ("Healthy-looking", "Mild"):
        return f"{g}: {cultural} Re-check in 3 to 5 days.", src
    if g == "Moderate":
        return f"Moderate: {cultural} {chemical}", src
    return f"SEVERE: act now and consult the agricultural officer. {cultural} {chemical}", src


# ----------------------------------------------------------------------------------------
# Report card (PNG / PDF), same layout as Fig. 6.11 in the report
# ----------------------------------------------------------------------------------------
def report_card(rgb, sev_img, cam_img, info, fmt="png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap
    plt.rcParams["font.family"] = "serif"
    fig = plt.figure(figsize=(15, 5.2), facecolor="white")
    titles = ["Leaf photo", f"Diseased area: {info['severity']:.1f}%", "Where the model looked (Grad-CAM)"]
    for i, (im, t) in enumerate(zip([rgb, sev_img, cam_img], titles)):
        ax = fig.add_axes([0.01 + i * 0.205, 0.08, 0.19, 0.78]); ax.imshow(im); ax.set_title(t, fontsize=12); ax.axis("off")
    lines = [f"Crop: {info['crop']}", f"Diagnosis: {info['diagnosis']} ({info['conf'] * 100:.1f}%)",
             f"Runner-up: {info['runner_up']} ({info['runner_conf'] * 100:.1f}%)",
             f"Severity: {info['severity']:.1f}% of leaf -> {info['grade']}",
             f"Status: {'NOT SURE' if info['not_sure'] else 'confident'} (threshold {info['threshold']:.3f})",
             f"Model: {info['model']}", "", "What to do:"] + textwrap.wrap(info["advice"], 58)
    fig.text(0.635, 0.90, "\n".join(lines), va="top", ha="left", fontsize=11, family="monospace")
    if info["source"]:
        fig.text(0.635, 0.05, "Source: " + info["source"], fontsize=8.5, color="#555555", wrap=True)
    fig.suptitle("Leaf health report card", fontsize=15, y=0.99)
    buf = io.BytesIO(); fig.savefig(buf, format=fmt, dpi=150, bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()
