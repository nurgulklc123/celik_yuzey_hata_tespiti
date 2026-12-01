"""Çelik yüzey hata tespiti - Streamlit arayüzü.

Çalıştırma (proje klasöründe):  streamlit run app/app.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # pencere açmadan çizim yap (Streamlit için gerekli)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR / "src"))

from dataset import IMG_DIR, SPLIT_CSV, get_transforms  # noqa: E402
from gradcam import GradCAM  # noqa: E402
from train_classifier import build_model, get_device  # noqa: E402
from voc_to_yolo import CLASSES  # noqa: E402

MODEL_DIR = PROJECT_DIR / "models"

TURKCE = {
    "crazing": "çatlak ağı",
    "inclusion": "kalıntı",
    "patches": "yama / leke",
    "pitted_surface": "oyuklu yüzey",
    "rolled-in_scale": "haddelenmiş tufal",
    "scratches": "çizik",
}


# ---------------------------------------------------------------- modeller
@st.cache_resource
def load_models():
    """Modelleri bir kez yükle; sayfa her yenilendiğinde tekrar yükleme."""
    device = get_device()
    clf = build_model(len(CLASSES))
    clf.load_state_dict(torch.load(MODEL_DIR / "resnet18_best.pt", map_location=device))
    clf.to(device).eval()
    cam_maker = GradCAM(clf, clf.layer4[-1])
    yolo = YOLO(str(MODEL_DIR / "yolo_best.pt"))
    return device, clf, cam_maker, yolo


def classify(clf, cam_maker, device, pil_img, gray):
    """ResNet ile 6 sınıfın olasılıklarını ve tahmin edilen sınıfın Grad-CAM haritasını verir."""
    x = get_transforms(train=False)(pil_img)
    # torch.no_grad() kullanmıyoruz: Grad-CAM'in layer4'e taktığı kanca gradyan bekliyor
    logits = clf(x.unsqueeze(0).to(device))
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    pred = int(probs.argmax())
    cam, _, _ = cam_maker(x, class_idx=pred, out_size=gray.shape)
    return probs, pred, cam


def overlay(gray, cam, alpha=0.45):
    """Gri resmin üstüne ısı haritasını yarı saydam olarak bindirir."""
    heat = matplotlib.colormaps["jet"](cam)[:, :, :3]
    base = np.stack([gray] * 3, axis=-1) / 255.0
    return np.clip(base * (1 - alpha) + heat * alpha, 0, 1)


def detect(yolo, device, gray, conf):
    """YOLO ile hataları bulur, kutuları resme çizer ve bir tablo döndürür."""
    rgb = np.stack([gray] * 3, axis=-1)
    result = yolo.predict(rgb, conf=conf, device=str(device), verbose=False)[0]
    drawn = rgb.copy()
    rows = []
    for (x1, y1, x2, y2), c, p in zip(result.boxes.xyxy.tolist(),
                                      result.boxes.cls.tolist(),
                                      result.boxes.conf.tolist()):
        name = CLASSES[int(c)]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(drawn, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(drawn, f"{name} {p:.2f}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)
        rows.append({"hata": name, "türkçe": TURKCE[name], "güven": round(p, 3),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return drawn, pd.DataFrame(rows)


def decide(pred_name, conf, dets, human_thr):
    """İki modelin sonucunu birleştirip operatör için tek bir karar cümlesi üretir."""
    if conf < human_thr:
        return "warning", f"İnsan kontrolüne gönder: sınıflandırıcı emin değil (%{conf * 100:.0f})."
    if dets.empty:
        return "warning", (f"Sınıflandırıcı **{pred_name}** diyor ama YOLO kutu çizemedi. "
                           "Hatanın yeri için gözle kontrol önerilir.")
    if pred_name not in set(dets["hata"]):
        return "warning", "İki model farklı hata türleri gösteriyor. Gözle kontrol önerilir."
    return "success", f"İki model aynı hatayı gösteriyor: **{pred_name}** ({TURKCE[pred_name]})."


def prob_chart(probs, pred):
    """6 sınıfın olasılıklarını 0-100 arası sabit eksende, büyükten küçüğe çizer."""
    order = np.argsort(probs)
    labels = [f"{CLASSES[i]} ({TURKCE[CLASSES[i]]})" for i in order]
    colors = ["#1f77b4" if i == pred else "#c7d4e5" for i in order]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh(labels, probs[order] * 100, color=colors)
    for y, i in enumerate(order):
        ax.text(probs[i] * 100 + 1, y, f"%{probs[i] * 100:.1f}", va="center", fontsize=8)
    ax.set_xlim(0, 115)
    ax.set_xlabel("olasılık (%)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


def make_report(source_name, pred_name, conf, verdict, dets):
    lines = [
        "ÇELİK YÜZEY HATA RAPORU",
        f"Resim: {source_name}",
        "",
        f"Sınıflandırıcı (ResNet18): {pred_name} ({TURKCE[pred_name]}), güven %{conf * 100:.1f}",
        f"Karar: {verdict.replace('**', '')}",
        "",
        f"YOLO tespitleri: {len(dets)}",
    ]
    for _, r in dets.iterrows():
        lines.append(f"- {r['hata']} (%{r['güven'] * 100:.0f}), kutu: ({r['x1']}, {r['y1']}) - ({r['x2']}, {r['y2']})")
    return "\n".join(lines)


# ---------------------------------------------------------------- sayfa
st.set_page_config(page_title="Çelik Yüzey Hata Tespiti", layout="wide")
st.title("Çelik Yüzey Hata Tespiti")
st.caption("ResNet18 ile hata türü, Grad-CAM ile modelin baktığı yer, YOLO11n ile hataların konumu. "
           "Veri: NEU-DET (6 hata türü).")

with st.sidebar:
    st.header("Ayarlar")
    source = st.radio("Resim kaynağı", ["Örnek test resmi", "Kendi resmim"])
    yolo_conf = st.slider("YOLO güven eşiği", 0.05, 0.90, 0.25, 0.05,
                          help="Bu değerin altındaki kutular gösterilmez.")
    human_thr = st.slider("İnsana gönderme eşiği", 0.30, 0.95, 0.60, 0.05,
                          help="Sınıflandırıcının güveni bunun altındaysa resim insana yönlendirilir.")
    st.divider()
    st.caption("Sınırlılık: Model sadece 6 hata türünü tanır. Hatasız bir sac için de "
               "mutlaka bir hata adı verir.")

pil_img, source_name = None, None
if source == "Örnek test resmi":
    test_files = pd.read_csv(SPLIT_CSV).query("split == 'test'")["file"].tolist()
    source_name = st.sidebar.selectbox("Test resmi seç", test_files)
    pil_img = Image.open(IMG_DIR / source_name)
else:
    upload = st.sidebar.file_uploader("Resim yükle", type=["jpg", "jpeg", "png", "bmp"])
    if upload is not None:
        pil_img = Image.open(upload)
        source_name = upload.name

if pil_img is None:
    st.info("Soldan bir resim seç ya da yükle.")
    st.stop()

pil_img = pil_img.convert("L")          # model gri tonlu resimlerle eğitildi
gray = np.array(pil_img)

device, clf, cam_maker, yolo = load_models()
probs, pred, cam = classify(clf, cam_maker, device, pil_img, gray)
pred_name, conf = CLASSES[pred], float(probs[pred])
drawn, dets = detect(yolo, device, gray, yolo_conf)
level, verdict = decide(pred_name, conf, dets, human_thr)

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Orijinal")
    st.image(gray, width=320, clamp=True)
with col2:
    st.subheader("Grad-CAM")
    st.image(overlay(gray, cam), width=320)
    st.caption("Kırmızı: sınıflandırıcının kararında en çok baktığı yer")
with col3:
    st.subheader("YOLO tespitleri")
    st.image(drawn, width=320)
    st.caption(f"{len(dets)} kutu (güven ≥ {yolo_conf:.2f})")

st.divider()
left, right = st.columns([1, 1])
with left:
    st.subheader("Sonuç")
    if level == "success":
        st.success(verdict)
    else:
        st.warning(verdict)
    st.markdown(f"**Sınıflandırıcının tahmini:** {pred_name} ({TURKCE[pred_name]}), güven %{conf * 100:.1f}")
    st.pyplot(prob_chart(probs, pred))
with right:
    st.subheader("YOLO kutuları")
    if dets.empty:
        st.write("Güven eşiğinin üstünde kutu yok.")
    else:
        st.dataframe(dets, hide_index=True)
    report = make_report(source_name, pred_name, conf, verdict, dets)
    st.download_button("Raporu indir (.txt)", report,
                       file_name=f"rapor_{Path(source_name).stem}.txt")
