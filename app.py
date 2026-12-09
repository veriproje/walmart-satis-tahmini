import pandas as pd
import streamlit as st

from src.veri_hazirlama import veriyi_yukle, haftalik_seri, train_test_ayir
from src.modeller import tum_modelleri_calistir, gelecek_tahmini
from src.llm_aciklama import ozet_bilgi, aciklama_uret

st.set_page_config(page_title="Satış Tahmini Paneli", layout="wide")
st.title("Walmart Satış Tahmini ve Açıklama Paneli")


@st.cache_data
def veri():
    return veriyi_yukle()


try:
    df = veri()
except FileNotFoundError:
    st.error("data klasöründe train.csv, features.csv ve stores.csv bulunamadı. README'ye bakın.")
    st.stop()

# yan menu
magazalar = ["Tüm mağazalar"] + sorted(df["Store"].unique().tolist())
secim = st.sidebar.selectbox("Mağaza", magazalar)
test_hafta = st.sidebar.slider("Test için ayrılan hafta", 8, 30, 20)

magaza = None if secim == "Tüm mağazalar" else int(secim)
magaza_adi = "Tüm mağazalar" if magaza is None else f"{magaza} numaralı mağaza"

seri = haftalik_seri(df, magaza)
train, test = train_test_ayir(seri, test_hafta)

with st.spinner("Modeller çalışıyor..."):
    tablo, tahminler = tum_modelleri_calistir(train, test)
    gelecek = gelecek_tahmini(seri)

# ust kartlar
k1, k2, k3 = st.columns(3)
k1.metric("Toplam satış", f"{seri['Satis'].sum() / 1e6:,.1f} M$")
k2.metric("En iyi model", tablo.iloc[0]["Model"])
k3.metric("En iyi MAPE", f"%{tablo.iloc[0]['MAPE (%)']}")

st.subheader("Gerçek satış ve model tahminleri (test dönemi)")
secili_modeller = st.multiselect("Grafikte gösterilecek modeller", list(tahminler), default=list(tahminler)[:2])
grafik = pd.DataFrame({"Gerçek": test["Satis"]})
for m in secili_modeller:
    grafik[m] = tahminler[m]
st.line_chart(grafik)

st.subheader("Model karşılaştırması")
st.dataframe(tablo, hide_index=True)

st.subheader("Gelecek 8 hafta tahmini")
gelecek_df = pd.DataFrame({"Geçmiş": seri["Satis"].iloc[-30:]})
gelecek_df = pd.concat([gelecek_df, pd.DataFrame({"Tahmin": gelecek})])
st.line_chart(gelecek_df)

st.subheader("Yapay zekâ yorumu")
if st.button("Yorum oluştur"):
    bilgi = ozet_bilgi(seri, tablo, gelecek, magaza_adi)
    with st.spinner("Yorum hazırlanıyor..."):
        metin, kaynak = aciklama_uret(bilgi)
    st.markdown(metin)
    st.caption(f"Kaynak: {kaynak}")
