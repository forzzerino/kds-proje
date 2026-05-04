# Ürün Grubu Bazlı Parametre Ayarlı Tedarikçi Seçim Karar Destek Sistemi

Bu proje, tedarikçileri ürün grubu bazında analiz eden ve kullanıcı tarafından verilen kriter ağırlıklarına göre tedarikçi seçimi önerisi üreten bir Karar Destek Sistemi uygulamasıdır.

## Projenin Amacı

Amaç; maliyet, kalite, teslimat hızı, üretim hacmi ve inspection sonucu gibi kriterleri birlikte değerlendirerek karar vericinin en uygun tedarikçiyi seçmesini desteklemektir. Sistem yalnızca grafik göstermez; özellikle senaryo analizi ve tedarikçi analizi ekranlarında metinsel karar önerileri de üretir.

## Problem Tanımı

Tedarikçi seçiminde tek bir kritere bakmak çoğu zaman doğru sonuç vermez. Düşük maliyetli bir tedarikçi kalite açısından zayıf olabilir veya hızlı teslimat yapan bir tedarikçinin üretim kapasitesi düşük kalabilir. Bu nedenle çok kriterli bir karar destek modeli kurulmuştur.

## Kullanılan Teknolojiler

- Python
- Streamlit
- Pandas
- NumPy
- Plotly

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
streamlit run app.py
```

## Kullanılan Veri Seti

Kaggle Supply Chain Dataset: `amirmotefaker/supply-chain-dataset`

Uygulama varsayılan olarak `sample_data.csv` dosyasını kullanır. Kullanıcı isterse `Veri Seti` sayfası üzerinden farklı bir CSV dosyası yükleyebilir.

## Kullanılan Veri Kolonları

- Product type
- Supplier name
- Lead time
- Manufacturing costs
- Shipping costs
- Production volumes
- Defect rates
- Inspection results
- Shipping carriers
- Location

Kolon adları farklı yazılmışsa uygulama normalize eder. Eksik sayısal alanlar ortalama değerle, eksik kategorik alanlar `Unknown` değeriyle tamamlanır.

## Karar Destek Modeli

Toplam maliyet şu şekilde hesaplanır:

```text
Total Cost = Manufacturing costs + Shipping costs
```

Düşük olması iyi olan kriterler:

- Total Cost
- Lead time
- Defect rates

Yüksek olması iyi olan kriterler:

- Production volumes
- Inspection score

Inspection score dönüşümü:

- Pass = 100
- Pending = 50
- Fail = 0

## Skorlama Formülü

Tüm kriterler 0-100 aralığına normalize edilir. Decision Score ağırlıklı toplam yöntemiyle hesaplanır:

```text
Decision Score =
CostScore * CostWeight +
QualityScore * QualityWeight +
LeadTimeScore * LeadTimeWeight +
ProductionScore * ProductionWeight +
InspectionScore * InspectionWeight
```

Örnek dengeli senaryo:

```text
Decision Score =
(CostScore * 0.30) +
(QualityScore * 0.30) +
(LeadTimeScore * 0.25) +
(ProductionScore * 0.10) +
(InspectionScore * 0.05)
```

## Ana Senaryolar

1. Ürün Bazlı Tedarikçi Karşılaştırması  
   Seçilen ürün grubu için kalite, hız, maliyet, üretim hacmi ve genel skor karşılaştırılır.

2. Parametre Ayarlı Tedarikçi Seçimi / Senaryo Analizi  
   Kullanıcı kriter ağırlıklarını değiştirerek farklı karar senaryolarını test eder.

3. Tedarikçi Portföy Analizi / Genel Performans  
   Tedarikçilerin tüm ürün gruplarındaki genel performansı ve stratejik ortaklık potansiyeli analiz edilir.

## Ekran Açıklamaları

- Dashboard: Genel metrikler, lider tedarikçi performansı, ürün grubu dağılımı ve tedarikçi işlem hacmi.
- Ürün Bazlı Karşılaştırma: Ürün grubuna göre en iyi tedarikçi kartları, karşılaştırma tablosu ve ilk 3 tedarikçi radar grafiği.
- Senaryo Analizi: Kapsam seçimi, hazır senaryo seçimi, ağırlık ayarları, karar önerisi, lider grafiği ve skor tablosu.
- Tedarikçi Analizi: Tedarikçi bazlı portföy skoru, stratejik ortaklık yorumu, radar grafiği ve genel skor dağılımı.
- Veri Seti: CSV yükleme, temizlenmiş veri görünümü ve işlenmiş CSV indirme.
- Proje Hakkında: Modelin kısa açıklaması.

## Örnek Kullanım Akışı

1. Uygulamayı `streamlit run app.py` komutuyla başlat.
2. İstersen `Veri Seti` sayfası üzerinden CSV yükle.
3. Dashboard ekranında veri setinin genel durumunu incele.
4. Ürün Bazlı Karşılaştırma sayfasında ürün grubu seç.
5. Senaryo Analizi sayfasında hazır senaryo seç veya ağırlıkları değiştir.
6. Decision Score sıralamasına ve karar önerisine göre tedarikçiyi değerlendir.
7. Tedarikçi Analizi sayfasında tedarikçinin genel güvenilirliğini kontrol et.
