# Semantic Answer Scoring Transformer

Bu repo, acik uclu ogrenci cevaplarini otomatik olarak 0-10 arasinda puanlamak icin hazirlanmis iki farkli notebook icerir:

- `answer_scoring_pytorch_v2_rubric_aware_extended.ipynb`: Rubrik/kavram farkindalikli feature engineering ve PyTorch MLP regression modeli.
- `answer_scoring_transformer_regression_colab.ipynb`: Soru, referans cevap ve ogrenci cevabini birlikte isleyen transformer tabanli regression modeli.

Proje egitim ve prototipleme amaclidir. Notebooklardaki veri setleri kucuk demo verileridir; gercek kullanim icin daha buyuk, dengeli ve ogretmen tarafindan puanlanmis veri gerekir.

## Proje Amaci

Acik uclu cevaplarda yalnizca anahtar kelime eslesmesine bakmak yerine, cevabin soruya ve referans cevaba anlamsal yakinligini, beklenen kavramlari ne kadar kapsadigini ve cevap uzunlugu gibi yardimci sinyalleri kullanarak puan tahmini yapmak.

Beklenen veri semasi:

| Kolon | Aciklama |
|---|---|
| `question` | Ogrenciye sorulan soru |
| `reference_answer` | Ogretmenin bekledigi ideal cevap |
| `expected_concepts` | Rubrikte beklenen ana kavramlar |
| `student_answer` | Ogrencinin acik uclu cevabi |
| `score` | Ogretmen tarafindan verilmis 0-10 hedef puan |

## Dosya Yapisi

```text
.
|-- README.md
|-- answer_scoring_pytorch_v2_rubric_aware_extended.ipynb
|-- answer_scoring_transformer_regression_colab.ipynb
`-- answer_scoring_artifacts/
    |-- answer_scoring_mlp.pt
    |-- feature_cols.json
    `-- feature_scaler.joblib
```

## Notebooklar

### 1. Rubric-Aware PyTorch MLP

`answer_scoring_pytorch_v2_rubric_aware_extended.ipynb` notebooku, metinlerden elle tasarlanmis ozellikler uretir ve bu ozellikleri PyTorch tabanli MLP regression modeline verir.

Kullanilan temel ozellikler:

- Referans cevap - ogrenci cevabi anlamsal benzerligi
- Soru - ogrenci cevabi anlamsal benzerligi
- Anahtar kelime ortusmesi
- Exact concept coverage
- Semantic concept coverage
- Eksik kavram sayisi
- Cevap uzunlugu ve referans cevaba oranla uzunluk
- Bos veya cok kisa cevap bayraklari

Notebook ayrica model degerlendirme, yeni cevap tahmini, feedback uretimi ve egitilmis artifact kaydetme adimlarini icerir.

### 2. Transformer Regression

`answer_scoring_transformer_regression_colab.ipynb` notebooku, metinleri dogrudan transformer modeline verir:

```text
question + reference_answer + student_answer
        |
Transformer tokenizer
        |
Transformer encoder
        |
Regression head
        |
0-10 score prediction
```

Baslangic modeli olarak `distilbert-base-multilingual-cased` kullanilir. Turkceye daha iyi uyum icin `dbmdz/bert-base-turkish-cased` gibi modellerle karsilastirma yapilabilir.

## Artifactler

`answer_scoring_artifacts/` klasoru rubrik farkindalikli MLP modeli icin kaydedilmis ciktilari icerir:

- `answer_scoring_mlp.pt`: PyTorch MLP model agirliklari
- `feature_scaler.joblib`: Feature scaling icin kullanilan scaler
- `feature_cols.json`: Modelin bekledigi feature kolonlari

Bu dosyalar, egitilen MLP modelini yeniden yuklemek ve ayni feature sirasi ile tahmin yapmak icin kullanilir.

## Kurulum

Notebooklar Google Colab veya lokal Jupyter ortaminda calistirilabilir.

Temel paketler:

```bash
pip install numpy pandas scikit-learn matplotlib torch sentence-transformers transformers joblib
```

GPU varsa transformer notebooku daha hizli calisir. CPU ile de calisabilir ancak fine-tuning daha uzun surer.

## Calistirma

1. Repoyu klonlayin.
2. Jupyter veya Google Colab ile notebooklardan birini acin.
3. Ilk kurulum hucrelerini calistirin.
4. Demo veri setiyle egitim ve degerlendirme hucrelerini sirasiyla calistirin.
5. Yeni cevap tahmini icin notebook sonundaki tahmin fonksiyonlarini kullanin.

## Degerlendirme Metrikleri

Notebooklarda regression performansi icin su metrikler kullanilir:

- MAE
- RMSE
- R2

Kucuk demo veri setlerinde bu metrikler gercek performansi temsil etmez. Saglam bir sonuc icin soru bazli ayrilmis train/test seti ve daha genis etiketli veri gerekir.

## Gelistirme Fikirleri

- Daha buyuk ve dengeli Turkce cevap veri seti olusturmak
- Soru bazli train/test split yapmak
- MLP, klasik ML modelleri ve transformer modelini ayni test setinde karsilastirmak
- Regression yerine ordinal classification denemek
- Rubrik kavramlarini transformer girdisine daha sistematik dahil etmek
- Puanla birlikte ogretmen dostu geri bildirim ureten arayuz eklemek

## Not

Bu calisma otomatik puanlama yaklasimlarini gosteren bir prototiptir. Gercek sinav veya notlandirma surecinde tek basina karar verici olarak degil, ogretmen degerlendirmesini destekleyen yardimci sistem olarak ele alinmalidir.
