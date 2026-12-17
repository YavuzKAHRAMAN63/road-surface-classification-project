# road-surface-classification-project
# Yol Yüzey Tipi Sınıflandırma (RTK Road Surface Classification)

Bu proje, düşük maliyetli araç içi kameralarla kaydedilen yol görüntülerinden **yol yüzey tipini** (`asphalt`, `paved`, `unpaved`) sınıflandırmak amacıyla geliştirilmiş uçtan uca bir derin öğrenme çalışmasıdır. Çalışma, Rateke ve arkadaşlarının (2019) **RTK (Road Traversing Knowledge)** veri seti ve makalesinden esinlenilerek yalnızca RTK veri seti kullanılarak sıfırdan **TensorFlow / Keras** ve **Google Colab (T4 GPU)** ortamında gerçekleştirilmiştir.

Gelişmekte olan ülkelerde sıkça karşılaşılan bakımsız veya asfaltlanmamış yollar araç bakım ve yakıt maliyetlerini artırmaktadır. Bu tür otomatik sınıflandırma sistemleri hem **karayolları bakım planlaması** hem de **otonom araç navigasyon sistemleri** için kritik girdi sağlar.

---

## Proje Klasör Yapısı

```text
rtk-road-surface-classification/
├── README.md                                               # Proje dokümantasyonu ve deney sonuçları
├── LICENSE                                                 # Açık kaynak lisansı
├── notebooks/
│   ├── 01_data_exploration_roi.ipynb                       # Veri keşfi (EDA), ROI kırpma ve ilk bölme
│   ├── 02_surface_type_cnn.ipynb                           # Baseline Custom CNN (Rastgele bölme & sızıntı tespiti)
│   └── 03_realistic_split_and_model_comparison.ipynb       # Sızıntısız blok bölme & 3 modelin karşılaştırılması
└── results/
    ├── class_distribution.png                              # RTK sınıf dağılımı grafiği
    ├── roi_example.png                                     # Orijinal görüntü vs. ROI kırpma karşılaştırması
    ├── type_training_curves.png                            # Baseline CNN eğitim/doğrulama eğrileri
    ├── type_confusion_matrix.png                           # Baseline CNN karmaşıklık matrisi
    └── realistic_models_cm_comparison.png                  # Gerçekçi test setinde 3 modelin karşılaştırmalı matrisi

## Çalışma Akışı ve Defter (Notebook) Özeti
Proje, ham verinin incelenmesinden gerçekçi değerlendirme protokolünün kurulmasına ve hafif/modern modellerin kıyaslanmasına kadar 3 aşamalı olarak yürütülmüştür:

## 1. Veri Keşfi (EDA) ve ROI (İlgi Alanı) Ön İşleme
Defter: notebooks/01_data_exploration_roi.ipynb

Veri Seti ve Sınıflar: RTK veri setindeki 3 temel yol yüzeyi sınıfı (asphalt, paved, unpaved — ham klasör adında upaved) otomatik olarak taranmış, bozuk dosya ve görüntü çözünürlüğü kontrolleri yapılmıştır.

Sınıf Dengesizliği (Class Imbalance): Keşifsel veri analizi sonucunda asphalt sınıfının baskın olduğu, özellikle paved (parke taşı) sınıfının belirgin biçimde az örneğe sahip olduğu tespit edilmiştir. Bu bulgu doğrultusunda eğitim aşamalarında otomatik balanced class weights kullanılmasına karar verilmiştir.

ROI (Region of Interest) Kırpması: Araç içi kamera görüntülerinin üst ve yan bölümlerinde yer alan gökyüzü, ağaçlar, binalar, kaldırımlar ve araç kaputu gibi sınıflandırmayla ilgisiz gürültü alanlarını temizlemek amacıyla tüm görüntülere oransal kırpma uygulanmıştır:

Dikey aralık: y_start = 0.55 – y_end = 0.95

Yatay aralık: x_start = 0.20 – x_end = 0.80

İlk Veri Bölme: Baseline deneyi için veriler stratify kullanılarak %70 Train / %15 Validation / %15 Test oranında bölünmüş ve tekrarlanabilirlik için CSV dosyalarına kaydedilmiştir.

## 2. Baseline Custom CNN ve Veri Sızıntısı (Data Leakage) Tespiti
Defter: notebooks/02_surface_type_cnn.ipynb

Model ve Veri Hattı: tf.data + yerel .cache() boru hattı ile ROI kırpılmış 128x128 görüntüler üzerinde 3 evrişim bloğundan (Conv2D + BatchNormalization + MaxPooling2D), GlobalAveragePooling2D ve Dropout(0.4) katmanlarından oluşan sade bir Custom CNN mimarisi eğitilmiştir.

Eğitim Optimizasyonu: RandomFlip, RandomZoom, RandomContrast, RandomBrightness veri artırma (Data Augmentation) katmanları, sınıf ağırlıkları ve ModelCheckpoint, EarlyStopping, ReduceLROnPlateau callback mekanizmaları kullanılmıştır.

Gözlem ve Kritik Teşhis: Rastgele bölünen test setinde model %100 Test Accuracy elde etmiştir. Yapılan dosya adı incelemesinde görüntülerin sürüş videolarından ardışık kareler (000000000.png, 000000001.png, 000000002.png ...) olarak çıkarıldığı görülmüştür. Rastgele bölme nedeniyle saliselerle ayrılan neredeyse ikiz video karelerinin bir kısmının Train, bir kısmının Test setine düştüğü (Temporal Data Leakage / Zamansal Veri Sızıntısı) kanıtlanmıştır.

## 3. Sızıntısız Gerçekçi Bölme ve 3 Modelin Karşılaştırılması
Defter: notebooks/03_realistic_split_and_model_comparison.ipynb

Rastgele bölmedeki yanıltıcı %100 sonucunu aşmak ve modellerin daha önce hiç görmedikleri yol kesimlerindeki gerçek genelleme gücünü ölçmek için yeni bir deney protokolü kurulmuştur:

Blok + Tampon Boşluklu Bölme (Contiguous Block + Gap Split): Her sınıfın görüntüleri kronolojik dosya sırası korunarak kesintisiz bloklara ayrılmıştır (%70 Train, %15 Validation, %15 Test). Blok sınırları arasındaki ardışık kare sızıntısını tamamen kesmek için Train–Val ve Val–Test arasına tampon kare boşluğu (gap, sınıf boyutuna göre en fazla 30 kare) bırakılmıştır.

Gerçekçi Test Seti (624 görüntü): asphalt: 433 | paved: 42 | unpaved: 149

Girdi ve Veri Artırma: Tüm modeller ortak 160x160 ROI girdisi, kendi ölçekleme katmanları (Rescaling), sınıf ağırlıkları ve güçlendirilmiş veri artırma (RandomFlip, RandomRotation, RandomTranslation, RandomZoom, RandomContrast, RandomBrightness) ile eğitilmiştir.

Yarıştırılan 3 Mimari:

Custom CNN (L2 Regularization + Dropout 0.5): Sıfırdan eğitilen hafif referans model.

MobileNetV2 (Transfer Learning): ImageNet ağırlıklarıyla başlatılıp üst seviye doku katmanları (son 20 katman) 1e-4 öğrenme oranıyla ince ayar (fine-tuning) yapılmıştır.

EfficientNetB0 (Transfer Learning): ImageNet ağırlıklarıyla başlatılıp son 20 katmanı 1e-4 öğrenme oranıyla ince ayar yapılmıştır.

## Temel Mühendislik Bulguları
Veri Sızıntısının Sayısal Etkisi: Rastgele bölmede %100 başarı gösteren sıfırdan Custom CNN, ardışık kare sızıntısı engellendiğinde %67.63 Accuracy ve %56.58 Macro F1 seviyesine düşmüş; özellikle azınlık sınıf olan paved üzerinde 0.1304 F1 ile başarısız olmuştur. Bu durum, video tabanlı veri setlerinde blok bazlı bölmenin zorunluluğunu ortaya koymaktadır.

Transfer Öğrenmenin Gücü: Aynı zorlu ve sızıntısız test setinde önceden eğitilmiş MobileNetV2 ve EfficientNetB0 modelleri doku ve kenar temsillerini başarıyla aktararak %98.88 doğruluğa ulaşmıştır.

Neden MobileNetV2 En İyi Seçim? MobileNetV2, EfficientNetB0 ile aynı test doğruluğunu (%98.88) yakalamasına rağmen:

Azınlık sınıf paved üzerinde 1.0000 F1 elde ederek daha yüksek Macro F1 (%98.96 vs. %97.18) ve daha düşük Test Loss (0.0336 vs. 0.0557) sunmuştur (624 test görüntüsünde yalnızca 7 hata).

Yaklaşık %44 daha az parametreye (2.26M vs. 4.05M) ve %38 daha hızlı çıkarım süresine (5.68 ms/görüntü) sahiptir. Bu özellikleri, düşük maliyetli kameralar ve araç içi gömülü sistemlerde gerçek zamanlı kullanım için en uygun mimari olduğunu göstermektedir.

## Kullanılan Teknolojiler
Dil: Python 3

Derin Öğrenme: TensorFlow / Keras (MobileNetV2, EfficientNetB0, Custom CNN)

Görüntü İşleme & Analiz: OpenCV, NumPy, Pandas, Scikit-learn

Görselleştirme: Matplotlib, Seaborn

Eğitim Ortamı: Google Colab (NVIDIA T4 GPU)


Kaynakça (Veri Seti ve Referans Çalışma)
@article{rtk:2019,
  author  = {Thiago Rateke and Karla Aparecida Justen and Aldo von Wangenheim},
  title   = {Road Surface Classification with Images Captured From Low-cost Cameras -- Road Traversing Knowledge (RTK) Dataset},
  journal = {Revista de Inform{\'a}tica Te{\'o}rica e Aplicada (RITA)},
  volume  = {26},
  year    = {2019},
  doi     = {10.22456/2175-2745.91522}
}
