import pandas as pd

VERI_KLASORU = "data"


def veriyi_yukle(klasor=VERI_KLASORU):
    train = pd.read_csv(f"{klasor}/train.csv", parse_dates=["Date"])
    features = pd.read_csv(f"{klasor}/features.csv", parse_dates=["Date"])
    stores = pd.read_csv(f"{klasor}/stores.csv")

    # train'de de IsHoliday var, iki kere gelmesin
    features = features.drop(columns=["IsHoliday"])

    df = train.merge(features, on=["Store", "Date"], how="left")
    df = df.merge(stores, on="Store", how="left")

    # markdown verisi kasim 2011'den once yok, indirim yapilmamis kabul ettik
    md_kolonlar = [k for k in df.columns if k.startswith("MarkDown")]
    df[md_kolonlar] = df[md_kolonlar].fillna(0)

    # iadeler yuzunden negatif satislar var, onlari 0 yaptik
    df["Weekly_Sales"] = df["Weekly_Sales"].clip(lower=0)
    return df


def haftalik_seri(df, magaza=None):
    """Secilen magazanin (None ise tum magazalarin) haftalik toplam satisi."""
    if magaza is not None:
        df = df[df["Store"] == magaza]

    seri = df.groupby("Date").agg(
        Satis=("Weekly_Sales", "sum"),
        Tatil=("IsHoliday", "max"),
        Sicaklik=("Temperature", "mean"),
        Yakit=("Fuel_Price", "mean"),
        CPI=("CPI", "mean"),
        Issizlik=("Unemployment", "mean"),
    )
    seri["Tatil"] = seri["Tatil"].astype(int)
    seri = seri.asfreq("W-FRI")
    return seri.ffill()


def train_test_ayir(seri, test_hafta=20):
    return seri.iloc[:-test_hafta], seri.iloc[-test_hafta:]
