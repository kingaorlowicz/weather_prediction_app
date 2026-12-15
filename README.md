# SkyRain AI — Predykcja opadów deszczu (3h) i analiza zachmurzenia ze zdjęcia nieba

Mobilna aplikacja webowa w **Streamlit** przygotowana w ramach projektu akademickiego na przemiot Sztuczna Inteligencja w Systemach Informatycznych na AGH. Na podstawie pojedynczego zdjęcia nieba (zrobionego aparatem telefonu lub wgranego z galerii) aplikacja:
1. Rozpoznaje chmury i segmentuje niebo: oblicza procentowe pokrycie nieba chmurami, udział chmur optycznie gęstych/ciemnych oraz klasyfikuje dominujący typ zachmurzenia (np. *Bezchmurnie*, *Cumulus / Cirrus*, *Altocumulus / Stratocumulus*, *Stratus / Nimbostratus*).
2. Przewiduje opady deszczu w horyzoncie 3 godzin: zwraca czytelną decyzję (**Będzie padać / Brak deszczu za 3h**) wraz ze skalibrowanym procentowym prawdopodobieństwem deszczu (%).
3. Działa zarówno na zwykłych zdjęciach ze smartfona, jak i na obrazach z kamer typu all-sky (rybie oko) - automatycznie wykrywa geometrię kadru oraz maskuje przeszkody horyzontu (budynki, drzewa).


## Zbiór danych

Projekt wykorzystuje zbiór **NREL SRRL Minute-Resolution Sky Imagery Dataset**:

> **Hammond, J. E., & Korgel, B. A. (2026).** *A Minute-Resolution Sky Imagery Dataset from NREL's Solar Radiation Research Laboratory for Intra-Hour Solar Irradiance Forecasting.* **Journal of Data-centric Machine Learning Research.**  
> Hugging Face Dataset: https://huggingface.co/datasets/knl2366/NREL_Sky_Imagery

Zbiór zawiera zdjęcia nieba w rozdzielczości 1-minutowej z kamery **EKO ASI-16** w laboratorium NREL SRRL (Golden, Kolorado, 1829 m n.p.m.) sparowane z pomiarami meteorologicznymi systemu **BMS** (*Baseline Measurement System*: `Precipitation [mm]`, `clear_sky_index`, `Global Horizontal [W/m^2]`, `Rel Humidity [%]`, `Pressure [mBar]`, `Zenith Angle [degrees]`).

---

## Zastosowane podejście Data-Centric Machine Learning

Podczas eksploracji i audytu wizualnego surowych danych ze zbioru `knl2366/NREL_Sky_Imagery` wykryto oraz rozwiązano trzy problemy danych:

1. Korekta synchronizacji stref czasowych (`MST` vs `America/Denver`):
   - Stacja pomiarowa NREL BMS oraz wewnętrzny zegar kamery (`ASI 16009`) pracują przez cały rok w stałym czasie MST (`UTC-7`, bez czasu letniego), natomiast nazwy plików obrazów (`YYYYMMDD-HHMMSS.jpg`) były zapisywane w strefie `America/Denver` (z przesunięciem DST `+1h` w miesiącach letnich). Skrypt `scripts/build_dataset.py` wyrównuje znaczniki czasu każdego zdjęcia do właściwego pomiaru opadów.
2. Fizyczna kontrola jakości (QC) pomiarów opadu (`Precipitation [mm]`):
   - Z surowego sygnału odfiltrowano wartości brakujące (`-99999`), jednosekundowe szumy czujnika optycznego (`< 0.004 mm` przy niskiej wilgotności) oraz zimowe topnienie śniegu zalegającego w lejku deszczomierza w bezchmurne, słoneczne popołudnia (`clear_sky_index >= 0.88`, `Rel Humidity < 56%`).
3. Brak wycieku czasowego (*Day-Level Train / Val / Test Split*):
   - Ze względu na 1-minutową częstotliwość zdjęć sąsiednie klatki tego samego dnia są silnie skorelowane. Podział na zbiór treningowy, walidacyjny i testowy przeprowadzono ściśle po pełnych dniach kalendarzowych.


## Architektura rozwiązania

- **Moduł fizycznej detekcji chmur (`src/cloud_analyzer.py`):**
  - Wykorzystuje prawa rozpraszania Rayleigha (czysty błękit nieba: $B \gg R$) oraz rozpraszania Mie na kroplach wody w chmurach ($R \approx G \approx B$), obliczając w każdym pikselu znormalizowany indeks błękitu-czerwieni:
    $$\text{NBRR} = \frac{B - R}{B + R + 1}$$
  - Łączy `NBRR` z analizą przestrzeni barw `HSV`, morfologią matematyczną oraz maskowaniem odblasku tarczy słonecznej, wyznaczając % pokrycia nieba, maskę chmur jasnych i gęstych oraz 29 cech fizycznych i teksturalnych (gradienty Sobela, laplasjan, kwantyle luminancji i nasycenia).
- **Hybrydowy predyktor opadów 3h (`src/predictor.py`):**
  - Wyciąga 576-wymiarowe głębokie cechy wizualne z sieci **MobileNetV3-Small** na czystym prostokątnym wycinku nieba (bez czarnych narożników rybiego oka, co zapewnia pełną zgodność ze zdjęciami ze smartfona), redukuje wymiarowość (`PCA`) i łączy je z 29 cechami fizycznymi chmur w skalibrowanym zespole klasyfikatorów (Soft-Voting Ensemble: `LogisticRegression` + `RandomForest` + `ExtraTrees`) z kalibracją szans Bayesowskich (próg decyzyjny `50%`).


## Wyniki ewaluacji

Zbiór lokalny: **958 dziennych zdjęć nieba z 35 odrębnych dni** (`Train`: 23 dni / 588 zdjęć, `Val`: 6 dni / 160 zdjęć, `Test`: 6 dni / 210 zdjęć).  
Korelacja wykrytego **% pokrycia nieba** z niezależnym pomiarem pyranometru NREL (`clear_sky_index`): **$r = -0.75$**.

| Model | Test ROC-AUC | Test PR-AUC | Test F1 | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Fizyczne cechy chmur (`LogisticRegression`) | 0.807 | 0.828 | 0.860 | 81.0% |
| Tylko głęboka sieć CNN (`MobileNetV3-Small`) | 0.839 | 0.908 | 0.784 | 74.3% |
| Hybrydowy Gradient Boosting | 0.869 | 0.921 | 0.772 | 75.2% |
| **Hybrydowy Ensemble (`MobileNetV3` + cechy chmur)** | **0.885** | **0.922** | **0.855** | **81.9%** |



## Quickstart

### 1. Uruchomienie lokalne
```powershell
pip install -r requirements.txt
streamlit run app.py
```

### 2. Otwarcie aplikacji na telefonie (wymagana ta sama sieć WiFi)
- Po uruchomieniu `streamlit run app.py --server.address 0.0.0.0` otwórz w przeglądarce na telefonie wyświetlony adres `Network URL` (np. `http://192.168.x.x:8501`).


## Struktura projektu

```text
weather_prediction_app/
├── app.py                        # Mobilna aplikacja webowa Streamlit (aparat + galeria + demo NREL)
├── requirements.txt              # Zależności Python
├── .streamlit/config.toml        # Konfiguracja ciemnego motywu mobilnego UI
├── src/
│   ├── cloud_analyzer.py         # Segmentacja chmur (NBRR/HSV), % pokrycia nieba i cechy fizyczne
│   └── predictor.py              # Hybrydowy model MobileNetV3-Small + Ensemble dla predykcji 3h
├── scripts/
│   ├── download_parquets.py      # Pobieranie dziennych plików Parquet z Hugging Face
│   ├── build_dataset.py          # Synchronizacja czasowa, QC opadów i budowa zbilansowanego zbioru
│   └── train_model.py            # Trening modeli, dobór progu i generowanie wykresów ewaluacyjnych
├── models/
│   ├── mobilenet_v3_small_backbone.pt
│   ├── rain_predictor_3h.joblib  # Wytrenowany model hybrydowy
│   └── metrics.json              # Wyniki ewaluacji na zbiorze walidacyjnym i testowym
├── reports/                      # Wykresy ROC/PR, macierz pomyłek, ważność cech i walidacja chmur
└── tests/
    └── test_pipeline.py          # Testy jednostkowe i integracyjne (smartfon + zbiór NREL)
```
