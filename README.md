# VisioMed

**Cilt kanseri biyopsi görüntüleri için sınıflandırma ve segmentasyon**

VisioMed, biyopsi görüntüsünü 12 sınıftan birine atayan ve görüntüdeki ilgi bölgesinin maskesini çıkaran iki derin öğrenme modelinden oluşur. PyTorch ile, dört kişilik bir takım olarak geliştirdik.

🏅 **Yarı finalist:** [AI in Healthcare Hackathon 2026](https://aihealth.centralasian.uz/), Central Asian University, Taşkent (27-29 Mart 2026)

## Nasıl çalışıyor?

```mermaid
flowchart LR
    A[Biyopsi görüntüsü] --> B[380 × 380 boyutlandırma]
    B --> C[3 × EfficientNet-B4]
    C --> D[Olasılıkların ortalaması]
    D --> E[Sınıf: 0-11]
    B --> F[U-Net, ResNet34 kodlayıcı]
    F --> G[0,6 eşiği]
    G --> H[Orijinal boyutta maske]
```

| | Sınıflandırma | Segmentasyon |
|---|---|---|
| **Görev** | Görüntüyü 12 sınıftan birine atamak | İlgi bölgesini ikili maske olarak çıkarmak |
| **Model** | 3 EfficientNet-B4 modelinden oluşan topluluk (ensemble) | ResNet34 kodlayıcılı U-Net |
| **Karar** | Softmax olasılıklarının ortalaması | Piksel başına 0,6 eşiği |
| **Çıktı** | Excel (`Image_ID`, `Label`) | Her görüntü için PNG maske |

**Neden topluluk?** Tek bir modelin hatası sonucu doğrudan etkiler. Farklı katlarda (fold) eğitilmiş üç modelin olasılıklarını ortalayarak tahmini tek modele bağlı olmaktan çıkardık.

## Veri

Görüntüleri yarışma sağladı:

| Görev | Eğitim | Test |
|---|---|---|
| Sınıflandırma (12 sınıf) | 11.411 görüntü | 1.276 görüntü |
| Segmentasyon | 1.800 görüntü ve maske | Yarışmanın ayrı test seti |

Sınıflar dengesiz: en küçük sınıfta 331, en büyüğünde 2.136 eğitim görüntüsü var. Veri seti bu repoda paylaşılmıyor.

## Repo yapısı

```
visiomed/
├── classification/
│   ├── VisioMedClass.py      # sınıflandırma çıkarımı
│   └── requirements.txt
└── segmentation/
    ├── VisioMedSeg.py        # segmentasyon çıkarımı
    └── requirements.txt
```

Repo çıkarım (inference) kodunu içerir. Eğitim kodu ve model ağırlıkları dahil değildir.

## Kullanım

Betikleri çalıştırmak için eğitilmiş ağırlıklar gerekir. Boyutları nedeniyle repoda yoklar:

| Dosya | Boyut | Konum |
|---|---|---|
| `VisioMedClassModel.pt` | ~213 MB | `classification/` |
| `VisioMedSegModel.pth` | ~98 MB | `segmentation/` |

**Sınıflandırma**

```bash
pip install -r classification/requirements.txt
python classification/VisioMedClass.py <goruntu_klasoru>
```

**Segmentasyon**

```bash
pip install -r segmentation/requirements.txt
python -c "from segmentation.VisioMedSeg import segment_inference; segment_inference('test_images', 'output_masks', 'segmentation/VisioMedSegModel.pth')"
```

İki betik de GPU varsa GPU'yu, yoksa CPU'yu kullanır.

## Teknolojiler

PyTorch · torchvision · timm · segmentation-models-pytorch · OpenCV · pandas

## Uyarı

Bu proje bir yarışma için geliştirilmiş araştırma prototipidir. Klinik tanı amacıyla kullanılamaz.
