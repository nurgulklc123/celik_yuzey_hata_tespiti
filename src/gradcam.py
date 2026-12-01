"""Grad-CAM: Modelin karar verirken resmin neresine baktığını gösteren ısı haritası."""

import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import IMG_DIR, get_transforms
from voc_to_yolo import ANN_DIR


class GradCAM:
    """Seçilen katmanın çıktısını ve gradyanını yakalayıp ısı haritası üretir.

    Fikir:
    1. Son evrişim katmanı (layer4) resmin 7x7'lik özet bir haritasını çıkarır.
       Bu haritada 512 kanal var; her kanal bir desene (çizgi, leke, doku) tepki verir.
    2. "Bu sınıfın puanı artsın diye hangi kanal ne kadar önemli?" sorusunun cevabı
       gradyandır. Her kanalın gradyan ortalaması o kanalın ağırlığı olur.
    3. Kanalları ağırlıklarıyla toplayınca 7x7'lik bir önem haritası çıkar,
       bunu resim boyutuna büyütürüz.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        # Katman her çalıştığında çıktısını yakalamak için "kanca" (hook) takıyoruz
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        # Geri yayılımda bu çıktının gradyanını da yakala.
        # Model torch.no_grad() içinde çalışıyorsa gradyan hesaplanmaz; o zaman kanca takılamaz.
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, image, class_idx=None, out_size=None):
        """image: (3, H, W) tensör. class_idx verilmezse modelin tahmini kullanılır.

        Dönüş: (ısı haritası 0-1 arası numpy, sınıf numarası, o sınıfın olasılığı)
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        x = image.unsqueeze(0).to(device)

        outputs = self.model(x)
        probs = torch.softmax(outputs, dim=1)[0]
        if class_idx is None:
            class_idx = probs.argmax().item()

        self.model.zero_grad()
        outputs[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # her kanalın önemi
        cam = (weights * self.activations).sum(dim=1, keepdim=True)      # ağırlıklı toplam
        cam = F.relu(cam)                                                # sadece olumlu katkılar

        size = out_size if out_size is not None else x.shape[2:]
        cam = F.interpolate(cam, size=tuple(size), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), class_idx, probs[class_idx].item()


def load_image(file):
    """Resmi hem model girdisi (tensör) hem de çizim için (gri numpy) olarak yükler."""
    img = Image.open(IMG_DIR / file)
    gray = np.array(img.convert("L"))
    tensor = get_transforms(train=False)(img)
    return tensor, gray


def class_of(file):
    """Dosya adından sınıf: 'rolled-in_scale_12.jpg' -> 'rolled-in_scale'"""
    return file.rsplit("_", 1)[0]


def read_boxes(file):
    """XML'den kutuları okur: [(xmin, ymin, xmax, ymax), ...]"""
    stem = file.rsplit(".", 1)[0]
    root = ET.parse(ANN_DIR / f"{stem}.xml").getroot()
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        boxes.append(tuple(int(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")))
    return boxes


def box_mask(boxes, shape):
    """Kutuların içi 1, dışı 0 olan bir maske."""
    mask = np.zeros(shape, dtype=bool)
    for xmin, ymin, xmax, ymax in boxes:
        mask[ymin:ymax, xmin:xmax] = True
    return mask


def energy_in_box(cam, boxes):
    """Isının yüzde kaçı etiketli kutuların içinde?

    Karşılaştırma için kutuların resimde kapladığı alan oranını da döndürür.
    Model rastgele baksaydı ısının kutuya düşen oranı alan oranına eşit olurdu.
    Isı oranı alan oranından belirgin büyükse model gerçekten hataya bakıyor demektir.
    """
    mask = box_mask(boxes, cam.shape)
    energy = cam[mask].sum() / (cam.sum() + 1e-8)
    area = mask.mean()
    return float(energy), float(area)
