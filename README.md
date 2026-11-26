# zmeczenie — zmęczenie materiału rynkowego

Test mojej notatki *„Zmęczenie materiału rynkowego i pole płynności”* (12.07.2026), która przenosi na rynek akcji
pojęcia z wytrzymałości materiałów: obsunięcie ceny to „zniszczenie”, zmienność to „amplituda naprężeń”, a czas
do obsunięcia ma podlegać krzywej Wöhlera. Notatka dokłada do tego „spread fazowy” zbudowany z estymatora
spreadu Corwina–Schultza. Dane: 125 + 190 spółek S&P 500 (2005–2026) jako zbiory rozwojowe i 321 świeżych spółek
S&P 500 i MidCap 400 do jednorazowego potwierdzenia.

**Wynik: większość tez się nie potwierdza.** Krzywa Wöhlera jest bardziej stroma niż dla dyfuzji, ale wyjaśniają
to znane fakty stylizowane. Jedyny zysk prognostyczny daje zmienność z zakresu dnia (H/L), znana od 1980 r.
Spread fazowy — także przebudowany z fazą mierzoną — nie pokonuje HAR-RV z zakresem. Jedyny nowy efekt
potwierdzony na świeżych spółkach to cykl kwartalny w zakresie dnia: +0,15% log-loss przy 21 sesjach, bez
replikacji w latach 1990–2004.

![Krzywa Wöhlera rynku: czas do obsunięcia ≥ 20% w funkcji zmienności, 2875 epizodów](wyniki_wohler/rys1_wohler.png)

### In English

A test of my research note that borrows fatigue-of-materials concepts (Wöhler/S–N curve, Basquin's law,
Miner's rule) for equity drawdowns, plus a "phase spread" built from the Corwin–Schultz bid–ask estimator.
**Most claims do not hold up.** The S–N curve is steeper than for a diffusion (m̂ = 2.02 vs 1.85 for GBM), but
volatility clustering and fat tails explain it. The only forecasting gain over 60-day close-to-close volatility
comes from intraday-range volatility and vanishes against HAR-RV with ranges. A quarterly earnings cycle adds
+0.15% log-loss at a 21-day horizon on fresh stocks, but does not replicate in 1990–2004. Method: walk-forward
models without look-ahead (covered by tests), date-clustered block bootstrap, protocols registered before
evaluation, disjoint development sets, strong volatility benchmarks. Code and reports are in Polish.

## Wyniki

### 1. Krzywa Wöhlera (`wyniki_wohler/`)
- **Stromość:** m̂ = 2,02 [1,95; 2,11] wobec 1,85 ± 0,05 dla GBM o tych samych zmiennościach (notatka: 1,99 vs
  1,78). Mechanizm to klasteryzacja zmienności i grube ogony: spokojne epizody żyją ~1,8× dłużej, niż przewiduje
  dyfuzja, burzliwe ~0,8× krócej. Metafora zmęczenia nic tu nie dodaje.
- **Przejście ciągliwo-kruche się nie potwierdza:** nadwyżka nad GBM *maleje* z progiem L (+0,31 przy 10% →
  +0,15 przy 30%), a w notatce rosła.

### 2. Prognoza obsunięć (`wyniki_szukanie/`, `wyniki_odpornosc/`)
Zadanie: prawdopodobieństwo obsunięcia o L w ciągu H sesji, logit walk-forward. Z 15 wariantów spreadu fazowego
regułą ustaloną z góry wybrano „σ + EWMA(S_w)”. Zysk względny log-loss na 190 nowych spółkach (pogrubione:
przedział 95% po datach nie obejmuje zera):

| „σ + EWMA(S_w)” wobec | 21 sesji | 63 sesje | 126 sesji |
|---|---|---|---|
| σ₆₀ z zamknięć | **+1,48%** | **+0,96%** | +0,70% |
| GARCH(1,1) | **+1,28%** | **+1,05%** | **+1,44%** |
| HAR-RV z zakresem | **−0,78%** | −0,22% | −0,53% |
| najlepsza prosta zmienność | −0,36% | +0,08% | +0,35% |

S_w dodany do najlepszej prostej zmienności daje ≈ 0 (+0,10% / +0,06% / −0,06%). **Cała treść wyniku to
zmienność z zakresu dnia** (Parkinson 1980; Garman, Klass 1980; Alizadeh, Brandt, Diebold 2002): |α| ma medianę
0,008, więc tanh jest liniowy, a obrót e^{iπ/4} informacyjnie neutralny.

Wynik jest odporny: trzyma się przy blokach bootstrapu do roku (21 i 63 sesje), w 16 z 19 lat (p = 0,002) i po
wyłączeniu 2008–2009 i 2020 (+1,24%, istotnie). Naiwny bootstrap wierszy dałby przedziały 5–9× węższe.

### 3. Znaczenie ekonomiczne (`wyniki_ekonomia/`)
Zarejestrowana reguła: co 5 sesji portfel równych wag wyklucza spółki o najwyższym p̂ (koszt 10 pb). Wynik:
**brak istotnej różnicy** — Δ Sharpe netto „σ + EWMA(S_w)” − σ₆₀ = +0,003 [−0,022; +0,025] (odcięcie 20%)
i +0,031 [−0,033; +0,131] (próg czasowy). Prognozy działają jako filtr ryzyka (wykluczenie 20% spółek usuwa
36–38% obsunięć), ale wszystkie prawie jednakowo; przewaga brutto znika przy koszcie 1,8 pb.

### 4. Spread fazowy z fazą mierzoną (`wyniki_faza/`, `wyniki_faza_potwierdzenie/`)
S_w = 2·tanh(α·e^{iπ/4}/2) jest odwracalną funkcją jednego szeregu α, więc nie może nieść więcej informacji niż α.
Przebudowa daje fazie własne dane: momenty Corwina–Schultza β i γ tworzą wektor

    Z = e^{−iπ/4}·(√β + i√γ) = A·e^{iφ},        α = −(2 + √2)·A·sin φ

Dla dyfuzji E β = E γ, więc π/4 to kierunek dyfuzji, a faza φ mierzy odejście od niego; moduł A to energia
zakresu. 24 warianty (kąt φ, faza cyklu kwartalnego, faza kierunkowa) na dwóch rozłącznych zbiorach, z regułą
zapisaną przed oceną (`wyniki_faza/protokol.txt`): istotnie lepszy od HAR-RV z zakresem w obu zbiorach w ≥ 2
z 3 zadań i nigdzie gorszy. **Żaden wariant jej nie spełnia.** Kąt φ szkodzi, faza kierunkowa nic nie wnosi.

Jedyny powtarzalny efekt to cykl kwartalny (publikacje wyników) przy 21 sesjach: +0,12% i +0,19%. Mimo
niespełnienia reguły sprawdziłem go jednorazowo, z rejestracją i sumami SHA-256 kodu zapisanymi przed pobraniem
cen — to odstępstwo od protokołu, odnotowane w `protokol.txt`:

| Zbiór C (świeże spółki) | spółek | zysk log-loss | przedział 95% | wynik |
|---|---|---|---|---|
| 2005–2026 | 321 | **+0,15%** | [+0,06%; +0,24%] | potwierdzony |
| 1990–2004 | 105 | −0,02% | [−0,05%; +0,02%] | brak replikacji |

Obserwacja poza rejestracją, do osobnego testu: w latach 1990–2004 kąt φ daje +0,5–1,1% ponad najlepszą prostą
zmienność w 3 z 3 zadań.

### Odrzucone wątki
Poniższe części notatki sprawdziłem i odrzuciłem; kod i wyniki są w commicie
[`d81ec85`](https://github.com/N4dd0d/zmeczenie_rynku/tree/d81ec850583f0e27063c482be0508a8fb830701a).
- **Pole płynności ψ = m·e^{iφ}** nie poprawia prognoz, a cykl ~110 sesji jest istotny w 2 z 30 skal (poziom przypadku).
- **Całka Morleta z Kartki C** „pobija” benchmark (+4,9%) tylko dzięki przeciekowi: połowa wagi okna leży po dniu
  prognozy. Wersje przyczynowe (Morlet, Paul, DOG, Haar, Laplace) nie dają nic.
- **Moduły notatki razem** (teoria pierwszego przejścia, mod rynkowy, obsunięcia) i **VIX** nic nie dodają ponad σ₆₀.
- **Tożsamość z Kartki A** N·σ_p² = 1 + (N − 1)ρ̄ jest dokładna, ale podręcznikowa (Elton–Gruber).

## Metoda
- Walk-forward: cechy tylko z przeszłości, przeuczenie co 63 sesje wyłącznie na etykietach znanych przed dniem
  przeuczenia; wszystkie modele na tych samych wierszach.
- Bootstrap blokowy po datach: różnica strat najpierw uśredniana po spółkach danego dnia (~940 efektywnych dni,
  nie 175 tys. wierszy).
- Rejestracje i protokoły przed oceną, rozłączne zbiory A / B / C, jednorazowe potwierdzenia, Bonferroni.
- Teoria: pełny rozkład czasu do obsunięcia (odwrócenie transformaty Laplace'a metodą Talbota), korekta
  Broadiego–Glassermana–Kou dla dziennego monitoringu, mediany Kaplana–Meiera porównywane z medianą teorii.

## Ograniczenia
- **Obciążenie przeżycia:** wszystkie zbiory pochodzą z dzisiejszych składów indeksów, więc z próby wypadły spółki,
  które obsunęły się najbardziej. Kalibracja jest przesunięta; ranking modeli może się utrzymać, ale nie musi.
- Ceny Yahoo są skorygowane o dywidendy i splity (stosunki O/H/L/C w sesji zachowane).
- Niezależność potwierdzenia jest w przekroju, nie w czasie. Zbiory A, B i C są zużyte; nietknięte zostają lata
  1990–2004 spółek A i B.
- Daty rejestracji poświadczają pliki i sumy kodu, nie historia Gita — repozytorium opublikowano po analizach.

## Uruchomienie

```bash
pip install -e ".[test,data]"
python pobierz_dane.py                                                              # 125 spółek rozwojowych
python pobierz_dane.py --zestaw potwierdzajacy --plik dane_rynkowe/sp_holdout.csv   # 190 nowych spółek
```

Dane nie są w repozytorium (licencja Yahoo Finance). Każda komenda zapisuje raport do swojego katalogu `wyniki_*`:

```bash
python -m zmeczenie wohler    --csv dane_rynkowe/sp_large.csv
python -m zmeczenie fazowy    --csv dane_rynkowe/sp_large.csv --potwierdz dane_rynkowe/sp_holdout.csv
python -m zmeczenie odpornosc --csv dane_rynkowe/sp_large.csv --potwierdz dane_rynkowe/sp_holdout.csv
python -m zmeczenie ekonomia  --csv dane_rynkowe/sp_large.csv --potwierdz dane_rynkowe/sp_holdout.csv
python -m zmeczenie faza      --csv dane_rynkowe/sp_large.csv --csv2 dane_rynkowe/sp_holdout.csv
```

Potwierdzenie na świeżych spółkach (lista ustalona przed pobraniem cen; komenda sprawdza sumy kodu z rejestracji,
przyjmując też kod różniący się wyłącznie komentarzami i docstringami):

```bash
python pobierz_dane.py --zestaw swiezy --od 1990-01-01 --do 2026-11-11 --plik dane_rynkowe/sp_swieze.csv
python -m zmeczenie faza-potwierdz --csv dane_rynkowe/sp_swieze.csv
```

## Struktura

| Moduł | Co robi |
|---|---|
| `dane.py` | CSV → panel OHLC, cięcie na ciągłe segmenty (błędne odczyty, zdarzenia korporacyjne) |
| `teoria.py` | rozkład czasu do obsunięcia, korekta BGK, reguła Minera |
| `wohler.py` | epizody, krzywa Wöhlera, Kaplan–Meier, benchmark GBM |
| `spread.py` | estymatory spreadu: Corwin–Schultz, Abdi–Ranaldo, EDGE |
| `prognoza.py` | cechy bez zaglądania w przyszłość, logit walk-forward, bootstrap po datach |
| `szukanie.py` | szukanie formy S_w z dziennikiem prób i potwierdzeniem |
| `odpornosc.py` | benchmarki zmienności (Yang–Zhang, GARCH, HAR-RV z zakresem) i testy wrażliwości |
| `ekonomia.py` | reguły ograniczania ryzyka, Sharpe netto, obrót |
| `faza.py`, `szukanie_fazy.py`, `potwierdzenie_fazy.py` | spread fazowy w postaci biegunowej, szukanie z protokołem, potwierdzenie |

## Testy

```bash
pytest
```

Testy sprawdzają m.in. brak zaglądania w przyszłość w całym potoku, grupowanie bootstrapu po datach, zgodność
rozkładu czasu do obsunięcia z dokładnym szeregiem i z Monte Carlo, odtworzenie α Corwina–Schultza z postaci
biegunowej co do 10⁻¹³, zgodność EDGE z pakietem `bidask` i kontrolę sum kodu z rejestracji.

## Autorstwo

Wszystkie pomysły, hipotezy, protokoły i interpretacje wyników są moje. Asystent AI (Claude) pomagał w pisaniu
powtarzalnych fragmentów kodu.

## Licencja

MIT — zob. [LICENSE](LICENSE).
