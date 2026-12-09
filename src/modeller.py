import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

DIS_DEGISKENLER = ["Tatil", "Sicaklik", "Yakit", "CPI", "Issizlik"]


# --- basit yontemler (karsilastirma icin) ---

def gecen_yil_ayni_hafta(train, test):
    tum = pd.concat([train["Satis"], test["Satis"]])
    return tum.shift(52).loc[test.index]


def hareketli_ortalama(train, test, pencere=4):
    deger = train["Satis"].iloc[-pencere:].mean()
    return pd.Series(deger, index=test.index)


# --- istatistiksel modeller ---

def arima_tahmin(train, test, order=(2, 1, 2)):
    model = ARIMA(train["Satis"], order=order).fit()
    return pd.Series(np.asarray(model.forecast(len(test))), index=test.index)


def holt_winters_tahmin(train, test):
    model = ExponentialSmoothing(
        train["Satis"], trend="add", seasonal="add", seasonal_periods=52
    ).fit()
    return pd.Series(np.asarray(model.forecast(len(test))), index=test.index)


def regresyon_tahmin(train, test):
    # gecen yilin ayni haftasi + dis degiskenler
    tum = pd.concat([train, test])
    tum["Gecen_Yil"] = tum["Satis"].shift(52)

    egitim = tum.loc[train.index].dropna()
    X_test = tum.loc[test.index, ["Gecen_Yil"] + DIS_DEGISKENLER]

    model = LinearRegression()
    model.fit(egitim[["Gecen_Yil"] + DIS_DEGISKENLER], egitim["Satis"])
    return pd.Series(model.predict(X_test), index=test.index)


MODELLER = {
    "Geçen yılın aynı haftası": gecen_yil_ayni_hafta,
    "Hareketli ortalama (4 hafta)": hareketli_ortalama,
    "ARIMA": arima_tahmin,
    "Holt-Winters": holt_winters_tahmin,
    "Çoklu doğrusal regresyon": regresyon_tahmin,
}


def hata_olc(gercek, tahmin):
    mape = np.mean(np.abs((gercek - tahmin) / gercek)) * 100
    return {
        "MAPE (%)": round(mape, 2),
        "RMSE": round(np.sqrt(mean_squared_error(gercek, tahmin)), 0),
        "MAE": round(mean_absolute_error(gercek, tahmin), 0),
    }


def tum_modelleri_calistir(train, test):
    tahminler, sonuclar = {}, []
    for ad, fonk in MODELLER.items():
        try:
            t = fonk(train, test)
        except Exception as e:
            print(f"{ad} çalışmadı: {e}")
            continue
        tahminler[ad] = t
        sonuclar.append({"Model": ad, **hata_olc(test["Satis"], t)})

    tablo = pd.DataFrame(sonuclar).sort_values("MAPE (%)").reset_index(drop=True)
    return tablo, tahminler


def gelecek_tahmini(seri, hafta=8):
    # gelecek icin dis degiskenleri bilmedigimizden sadece Holt-Winters kullandik
    model = ExponentialSmoothing(
        seri["Satis"], trend="add", seasonal="add", seasonal_periods=52
    ).fit()
    return model.forecast(hafta)
