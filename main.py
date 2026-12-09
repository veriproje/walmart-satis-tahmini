# panel acmadan sonuclari terminalde gormek icin: python main.py
from src.veri_hazirlama import veriyi_yukle, haftalik_seri, train_test_ayir
from src.modeller import tum_modelleri_calistir, gelecek_tahmini
from src.llm_aciklama import ozet_bilgi, aciklama_uret

df = veriyi_yukle()
seri = haftalik_seri(df)
train, test = train_test_ayir(seri)

tablo, _ = tum_modelleri_calistir(train, test)
print(tablo, "\n")

gelecek = gelecek_tahmini(seri)
print("Gelecek 8 hafta:")
print(gelecek.round(0), "\n")

metin, kaynak = aciklama_uret(ozet_bilgi(seri, tablo, gelecek, "Tüm mağazalar"))
print(f"Yorum ({kaynak}):\n{metin}")
