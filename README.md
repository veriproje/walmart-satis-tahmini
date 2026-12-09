# Yapay Zekâ Destekli Satış Tahmini ve Açıklanabilir İş Zekâsı Sistemi

Veri Madenciliği ve İş Zekâsı dersi dönem projesi.

Walmart'ın geçmiş haftalık satış verisini kullanarak gelecek haftaların satışını istatistiksel yöntemlerle tahmin ediyoruz. Tahmin sonuçları bir büyük dil modeline (Gemini) verilerek satış müdürünün anlayacağı şekilde yorumlatılıyor.

Tahmini LLM yapmıyor. Sayıları istatistiksel modeller üretiyor ve test ediyoruz, LLM sadece bu sonuçları açıklıyor.

## Kullanılan yöntemler

- Geçen yılın aynı haftası ve hareketli ortalama (karşılaştırma için)
- ARIMA
- Holt-Winters üstel düzleştirme
- Çoklu doğrusal regresyon (tatil, sıcaklık, yakıt fiyatı, CPI, işsizlik)

Modeller son 20 hafta üzerinde test edilip MAPE, RMSE ve MAE ile karşılaştırılıyor.

## Klasörler

```
├── app.py                 Streamlit paneli
├── main.py                Sonuçları terminalde gösterir
├── requirements.txt
├── data/                  Kaggle verisi buraya konur
└── src/
    ├── veri_hazirlama.py  Veriyi okuma, birleştirme, temizleme
    ├── modeller.py        Tahmin modelleri ve hata ölçümü
    └── llm_aciklama.py    Sonuçları Gemini ile yorumlama
```

## Çalıştırma

1. Veriyi indirip `data` klasörüne koyun (`data/README.md`).
2. Kütüphaneleri kurun:
   ```
   pip install -r requirements.txt
   ```
3. (İsteğe bağlı) Gemini API anahtarını tanımlayın. Anahtar yoksa panel basit bir kural tabanlı yorum gösterir.
   ```
   set GEMINI_API_KEY=anahtariniz        (Windows)
   export GEMINI_API_KEY=anahtariniz     (Mac/Linux)
   ```
4. Paneli açın:
   ```
   streamlit run app.py
   ```

## Veri seti

Walmart Recruiting - Store Sales Forecasting, Kaggle (2014). 45 mağaza, 2010-2012 arası haftalık satışlar.
https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting

## Ekip
- Hayrünisa Kömürkuru
- Betül Karaman
- Rabia Işık
- Nehir Uzunyayla
- Sümeyye Özkaya
  
- 
- 
- 
- 
- 
