import os

MODEL_ADI = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def ozet_bilgi(seri, tablo, gelecek, magaza_adi):
    en_iyi = tablo.iloc[0]
    son_4 = seri["Satis"].iloc[-4:].mean()
    gelecek_ort = gelecek.mean()
    degisim = (gelecek_ort - son_4) / son_4 * 100

    tatiller = gelecek.index[gelecek.index.month.isin([11, 12])]

    return {
        "magaza": magaza_adi,
        "en_iyi_model": en_iyi["Model"],
        "mape": en_iyi["MAPE (%)"],
        "son_4_hafta_ort": round(son_4),
        "gelecek_ort": round(gelecek_ort),
        "degisim": round(degisim, 1),
        "tatil_donemi_var": len(tatiller) > 0,
        "model_tablosu": tablo.to_string(index=False),
    }


def prompt_hazirla(bilgi):
    return f"""Sen bir perakende şirketinde satış analistisin. Aşağıdaki sonuçları
satış müdürü için Türkçe, sade ve kısa bir dille yorumla.

Kurallar:
- Sadece verilen sayıları kullan, yeni sayı uydurma, sayıları değiştirme.
- 3 bölüm yaz: Özet, Olası nedenler, Öneriler.
- Toplam 150 kelimeyi geçme.

Mağaza: {bilgi['magaza']}
En iyi model: {bilgi['en_iyi_model']} (hata oranı MAPE %{bilgi['mape']})
Son 4 haftanın ortalama satışı: {bilgi['son_4_hafta_ort']} $
Gelecek 8 haftanın ortalama tahmini: {bilgi['gelecek_ort']} $
Değişim: %{bilgi['degisim']}
Tahmin dönemi tatil sezonuna (Kasım-Aralık) denk geliyor mu: {'evet' if bilgi['tatil_donemi_var'] else 'hayır'}

Model karşılaştırması:
{bilgi['model_tablosu']}
"""


def kural_tabanli_aciklama(bilgi):
    # api anahtari yoksa en azindan basit bir yorum gostersin
    yon = "artış" if bilgi["degisim"] > 0 else "düşüş"
    metin = (
        f"**Özet:** {bilgi['magaza']} için en iyi sonucu {bilgi['en_iyi_model']} verdi "
        f"(MAPE %{bilgi['mape']}). Gelecek 8 haftada ortalama satışın son 4 haftaya göre "
        f"%{abs(bilgi['degisim'])} {yon} göstermesi bekleniyor.\n\n"
    )
    if bilgi["tatil_donemi_var"]:
        metin += "**Olası neden:** Tahmin dönemi Şükran Günü ve Noel haftalarını kapsıyor.\n\n"
    if bilgi["degisim"] > 5:
        metin += "**Öneri:** Stok siparişleri artırılmalı, personel planı buna göre yapılmalı."
    elif bilgi["degisim"] < -5:
        metin += "**Öneri:** Siparişler azaltılmalı, talep kampanyalarla desteklenmeli."
    else:
        metin += "**Öneri:** Mevcut stok ve sipariş düzeni korunabilir."
    return metin


def aciklama_uret(bilgi):
    anahtar = os.getenv("GEMINI_API_KEY")
    if not anahtar:
        return kural_tabanli_aciklama(bilgi), "kural tabanlı"

    try:
        from google import genai

        client = genai.Client(api_key=anahtar)
        cevap = client.models.generate_content(model=MODEL_ADI, contents=prompt_hazirla(bilgi))
        return cevap.text, MODEL_ADI
    except Exception as e:
        print("LLM hatası:", e)
        return kural_tabanli_aciklama(bilgi), "kural tabanlı"
