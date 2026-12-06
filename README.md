# VisioMed

Tıbbi görüntülerde **sınıflandırma** ve **segmentasyon** için derin öğrenme çözümü. PyTorch ile geliştirildi.

## Modüller

### 1. Sınıflandırma (`classification/`)

- **Görev:** Her görüntüyü 12 sınıftan birine atamak.
- **Model:** EfficientNet-B4 tabanlı, k-fold ile eğitilmiş modellerin **topluluğu (ensemble)**. Modellerin softmax olasılıklarının ortalaması alınır, en yüksek olasılıklı sınıf seçilir.
- **Ön işleme:** 380 × 380 yeniden boyutlandırma, ImageNet normalizasyonu.
- **Çıktı:** `Image_ID` ve `Label` sütunlarından oluşan bir Excel dosyası.

```bash
pip install -r classification/requirements.txt
python classification/VisioMedClass.py <test_goruntu_klasoru>
```

Betik, `VisioMedClassModel.pt` dosyasının kendisiyle aynı klasörde olmasını bekler.

### 2. Segmentasyon (`segmentation/`)

- **Görev:** Görüntüdeki ilgi bölgesinin ikili maskesini çıkarmak.
- **Model:** ResNet34 kodlayıcılı **U-Net** (`segmentation-models-pytorch`).
- **Ön işleme / son işleme:** 380 × 380 giriş, 0,6 eşiğiyle ikili maske, maskenin orijinal boyuta geri ölçeklenmesi.
- **Çıktı:** Her görüntü için PNG maske.

```bash
pip install -r segmentation/requirements.txt
python segmentation/VisioMedSeg.py
```

Varsayılan olarak `test_images/` klasörünü okur ve `output_masks/` klasörüne yazar. Model yolu `segment_inference(..., model_path=...)` parametresiyle verilir.

## Model ağırlıkları

Eğitilmiş modeller GitHub'ın dosya boyutu sınırını aştığı için repoya eklenmedi:

| Dosya | Boyut |
|---|---|
| `VisioMedClassModel.pt` (sınıflandırma, ensemble) | ~213 MB |
| `VisioMedSegModel.pth` (segmentasyon) | ~98 MB |

Ağırlıklar ekipten istenebilir.

## Teknolojiler

PyTorch · torchvision · timm · segmentation-models-pytorch · OpenCV · Albumentations · pandas
