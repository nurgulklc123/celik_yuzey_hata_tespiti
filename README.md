# Steel Surface Defect Detection

Classifying and localizing surface defects on hot-rolled steel strips with **ResNet18**, **Grad-CAM** and **YOLO11n**, and combining the two models in a small **Streamlit** app.

![App demo](reports/figures/17_app_demo.png)

The goal was not just a high score, but to check *why* the models make their decisions, find where they fail, and design around those failures.

## Highlights

| | Result |
|---|---|
| ResNet18 classification (test, 270 images) | **99.63%** accuracy (1 error) |
| Grad-CAM check | Heatmaps fall on labeled defects more than chance in every class (lift 1.10 to 1.98) |
| YOLO11n detection (test, 611 boxes) | **mAP@0.5 = 0.743**, mAP@0.5:0.95 = 0.436, about 5 ms per image |
| Combined app | Classifier catches defects that YOLO misses (e.g. crazing) and flags them for manual review |

## Problem

Surface defects on steel strips are still often inspected by eye: tiring, slow and inconsistent. A defective sheet that reaches the customer means returns and lost trust. This project is a proof of concept for automatic inspection: given an image of the surface, tell **which** defect it has and **where** it is.

## Data

**NEU-DET** (Northeastern University surface defect database):

- 1,800 grayscale images (200×200), 300 per class, 4,189 labeled boxes (Pascal VOC XML)
- 6 defect types: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches
- Split: 70% train / 15% val / 15% test, stratified by class, fixed seed, saved to `splits/split.csv`.
  **Both models use the same split**, so they are compared on the same 270 test images.

![Class samples](reports/figures/01_class_samples.png)

## Approach

| Step | What | Why |
|---|---|---|
| 1. EDA | Class balance, box sizes, brightness | Classes differ strongly in brightness (scratches ≈ 95, pitted_surface ≈ 177), so a model could learn brightness instead of the defect |
| 2. Data prep | Stratified split, VOC → YOLO conversion written by hand, augmentation check | Fair comparison and no test leakage; only label-preserving augmentations (flips, 90° rotations, brightness ±20%) |
| 3. Classification | ResNet18 pretrained on ImageNet, fine-tuned on MPS (Apple M2), best model by val loss | Small dataset, so transfer learning; grayscale copied to 3 channels and ImageNet-normalized |
| 4. Grad-CAM | Heatmaps for every test image, measured against the labeled boxes | Check that the 99.6% comes from looking at the defect, not a shortcut |
| 6. Detection | YOLO11n fine-tuned for 50 epochs | Images contain 2-3 defects on average, and the location matters |
| 8. App | Streamlit: classifier + Grad-CAM + YOLO + a combined verdict | Use both models so each covers the other's weakness |

## Results

### Classification (ResNet18)

Test accuracy **99.63%**. The only error: a very faint scratch predicted as inclusion with just **42%** confidence.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| crazing | 1.000 | 1.000 | 1.000 |
| inclusion | 0.978 | 1.000 | 0.989 |
| patches | 1.000 | 1.000 | 1.000 |
| pitted_surface | 1.000 | 1.000 | 1.000 |
| rolled-in_scale | 1.000 | 1.000 | 1.000 |
| scratches | 1.000 | 0.978 | 0.989 |

<p>
  <img src="reports/figures/06_learning_curves.png" width="49%">
  <img src="reports/figures/07_confusion_matrix.png" width="40%">
</p>

### Does the classifier look at the defect? (Grad-CAM)

For all 270 test images I measured how much of the Grad-CAM heat falls inside the labeled boxes, and compared it with the box area (what a random look would give). **Lift = heat ratio / area ratio**; above 1 means the model looks at the defect more than chance.

![Grad-CAM per class](reports/figures/09_gradcam_per_class.png)

| Class | Heat inside boxes | Box area | Lift |
|---|---|---|---|
| scratches | 0.332 | 0.194 | **1.98** |
| inclusion | 0.343 | 0.218 | **1.76** |
| patches | 0.491 | 0.350 | 1.56 |
| rolled-in_scale | 0.397 | 0.309 | 1.33 |
| crazing | 0.556 | 0.487 | 1.17 |
| pitted_surface | 0.858 | 0.798 | 1.10 |

- Lift is above 1 in every class, highest for thin defects. For crazing and pitted_surface the boxes cover most of the image, so this measure cannot separate much there.
- The single wrong prediction: the heatmap for *scratches* sits exactly on the scratch, but the scratch is so faint that a darker region next to it, which looks like inclusion, weighed slightly more.
- Most "worst" cases were caused by labels, not the model: unlabeled defects or very wide boxes.

<p>
  <img src="reports/figures/11_gradcam_wrong_pred.png" width="22%">
  <img src="reports/figures/11_gradcam_wrong_true.png" width="22%">
</p>

### Detection (YOLO11n)

Test set: 270 images, 611 boxes. **mAP@0.5 = 0.743**, **mAP@0.5:0.95 = 0.436**, about 5 ms inference per image on an M2.

| Class | Precision | Recall | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|---|
| patches | 0.818 | 0.905 | **0.946** | 0.619 |
| scratches | 0.815 | 0.925 | **0.945** | 0.583 |
| pitted_surface | 0.843 | 0.806 | 0.864 | 0.591 |
| inclusion | 0.619 | 0.743 | 0.781 | 0.436 |
| rolled-in_scale | 0.605 | 0.404 | 0.469 | 0.186 |
| crazing | 0.743 | **0.223** | 0.456 | 0.200 |

![YOLO predictions](reports/figures/15_yolo_predictions.png)
*Green: ground truth, red: YOLO prediction.*

- Defects with clear borders (patches, scratches) are detected very well.
- **Crazing and rolled-in_scale are weak.** They are spread-out textures with no clear border, and their labels are inconsistent (sometimes the whole image, sometimes a small region). The classifier recognizes them perfectly; the problem is *where to draw the box*. YOLO finds only 22% of crazing boxes.
- Classes are almost never confused with each other; the errors are missed boxes and extra boxes. Some extra boxes are on real but unlabeled defects.

### Classification vs. detection

| | ResNet18 | YOLO11n |
|---|---|---|
| Image-level accuracy ("which defect?") | **99.63%** | 92.59% (18 images with no box, mostly crazing) |
| Shows where the defect is | No (only roughly, via Grad-CAM) | **Yes, with boxes** |
| Several defects in one image | No, one label | **Yes** |

**In a factory:** use the classifier to decide *whether and which* defect, and YOLO to show *where*. The app combines them: if the classifier is confident but YOLO draws no box (typical for crazing), the image is sent to manual review instead of passing as defect-free.

## Limitations

- **No defect-free class.** NEU-DET has no clean images, so the models always name a defect, even on a perfect sheet.
- **One production line, one lighting setup.** Performance will drop in another plant (domain shift); fine-tuning on that plant's images would be needed.
- **Labels are not perfect.** Unlabeled defects and inconsistent crazing boxes lower mAP and limit what the model can learn.
- Grad-CAM is upsampled from a 7×7 map, so it is coarse for thin defects; it shows *where* the model looks, not exactly *why*.
- Only the smallest YOLO model (nano) was trained, for 50 epochs; mAP was still rising slightly at the end.

## Next steps

- Robustness test: blur, noise, darker/brighter images, JPEG compression
- Test on another steel dataset (GC10-DET, Severstal)
- Add defect-free samples and a "no defect" decision
- Larger YOLO model or longer training to improve crazing recall

## How to run

```bash
git clone https://github.com/nurgulklc123/celik_yuzey_hata_tespiti.git
cd celik_yuzey_hata_tespiti
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download NEU-DET and place it as `data/NEU-DET/IMAGES/*.jpg` and `data/NEU-DET/ANNOTATIONS/*.xml`.
Data and model weights are not stored in the repo (`.gitignore`).

```bash
cd src
python split_data.py          # train / val / test split -> splits/split.csv
python voc_to_yolo.py         # YOLO labels and data.yaml -> data/yolo/
python train_classifier.py    # ResNet18 -> models/resnet18_best.pt
python train_yolo.py          # YOLO11n -> models/yolo_best.pt
cd ..
streamlit run app/app.py      # web app at http://localhost:8501
```

The notebooks in `notebooks/` contain the analysis step by step (EDA, data prep, classifier evaluation, Grad-CAM, YOLO evaluation), each ending with a short findings section.

## Project structure

```
├── app/app.py                  Streamlit app
├── notebooks/
│   ├── 01_eda.ipynb            data exploration
│   ├── 02_data_prep.ipynb      label conversion and augmentation checks
│   ├── 03_classifier_eval.ipynb
│   ├── 04_gradcam.ipynb
│   └── 05_yolo_eval.ipynb
├── src/
│   ├── split_data.py           stratified split
│   ├── voc_to_yolo.py          VOC XML -> YOLO format
│   ├── dataset.py              PyTorch Dataset and transforms
│   ├── train_classifier.py     ResNet18 training
│   ├── gradcam.py              Grad-CAM and heat-in-box measure
│   └── train_yolo.py           YOLO11n training
├── reports/figures/            all figures used above
└── splits/split.csv            the shared split
```

## Tools

Python, PyTorch (MPS), torchvision, Ultralytics YOLO11, OpenCV, scikit-learn, pandas, matplotlib, Streamlit, Git/GitHub (one branch and pull request per step).

---

Nurgül Kılıç · [GitHub](https://github.com/nurgulklc123)
