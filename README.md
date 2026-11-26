# zmeczenie — zmęczenie materiału rynkowego i pole płynności

Implementacja i test notatki *„Zmęczenie materiału rynkowego i pole płynności”* (12.07.2026) na 125 + 190
spółkach S&P 500 z lat 2005–2026; jednorazowe potwierdzenie na 321 świeżych spółkach S&P 500 i MidCap 400.
Całość jest połączona w jedną maszynę analityczną: dane → diagnoza → prognoza ryzyka obsunięć walk-forward →
werdykt wobec benchmarków.

## W skrócie

Notatka przenosi na rynek akcji pojęcia z wytrzymałości materiałów: obsunięcie ceny to „zniszczenie”,
zmienność to „amplituda naprężeń”, a czas do obsunięcia ma podlegać krzywej Wöhlera. Dokłada do tego „pole
płynności” i „spread fazowy” zbudowany z estymatora Corwina–Schultza. **Większość tez się nie potwierdza.**
Krzywa Wöhlera faktycznie jest bardziej stroma niż dla dyfuzji, ale wyjaśniają to znane fakty stylizowane
(klasteryzacja zmienności, grube ogony). Jedyny zysk prognostyczny daje zmienność z zakresu dnia (H/L), znana
od 1980 r. Spread fazowy — także przebudowany z fazą mierzoną — nie pokonuje HAR-RV z zakresem. Jedyny nowy,
potwierdzony na świeżych spółkach efekt to cykl kwartalny w zakresie dnia: +0,15% log-loss przy 21 sesjach,
kilkanaście razy mniej niż zysk samego HAR-RV i bez replikacji w latach 1990–2004. Nawet zysk ze zmienności
z zakresu nie przekłada się w prostej regule portfelowej na mierzalną korzyść ekonomiczną.

Wartością projektu jest raczej sposób sprawdzania niż wynik: walk-forward bez zaglądania w przyszłość,
bootstrap po datach, protokoły i rejestracje zapisane przed oceną, rozłączne zbiory rozwojowe i jednorazowe
potwierdzenia, mocne benchmarki zmienności i przełożenie wyniku na prostą regułę portfelową.

![Krzywa Wöhlera rynku: czas do obsunięcia ≥ 20% w funkcji zmienności, 2875 epizodów](wyniki_maszyna/rys1_wohler.png)

*Krzywa Wöhlera (125 spółek, obsunięcie ≥ 20%): dopasowanie Basquina m̂ = 2,02 [1,95; 2,11] wobec 1,85 ± 0,05
dla GBM o tych samych zmiennościach. Mediany Kaplana–Meiera (niebieskie punkty) leżą nad medianą teorii —
spokojne epizody żyją dłużej, niż przewiduje dyfuzja.*

### In English

*Market fatigue* tests a private research note that borrows fatigue-of-materials concepts (Wöhler/S–N curve,
Basquin's law, Miner's rule) for equity drawdowns, plus a "liquidity field" and a "phase spread" built from the
Corwin–Schultz bid–ask estimator. Data: 125 + 190 S&P 500 stocks (2005–2026) for development, 321 fresh
S&P 500/MidCap 400 stocks for a one-off, pre-registered confirmation. **Most claims do not hold up.** The S–N
curve is steeper than for a diffusion (m̂ = 2.02 vs 1.85 for GBM), but volatility clustering and fat tails
explain it. The only forecasting gain over 60-day close-to-close volatility comes from intraday-range
volatility (Parkinson 1980) and vanishes against HAR-RV with ranges. A quarterly earnings cycle in daily
ranges adds +0.15% log-loss at a 21-day horizon on fresh stocks, but does not replicate in 1990–2004. Even the
range-volatility gain brings no measurable economic benefit in a simple risk-cutting portfolio rule. The repository is mainly an example of the testing
discipline: walk-forward models without look-ahead (covered by tests), date-clustered block bootstrap,
protocols and registrations written before evaluation, disjoint development sets, strong volatility
benchmarks. Code, comments and reports are in Polish.

## Co testuję — tezy notatki

Notatka (nie jest częścią repozytorium) składa się z części głównej i trzech „kartek”. Testowane tezy:

- **Krzywa Wöhlera i reguła Minera.** Czas do obsunięcia o L zależy od zmienności σ jak żywotność materiału od
  amplitudy naprężeń: N = C·σ^{−m} (prawo Basquina). Dla dyfuzji bez dryfu N = D²/σ², czyli m = 2; notatka
  podaje krzywą bardziej stromą niż dla GBM (1,99 wobec 1,78) i „granicę zmęczenia” przy dodatnim dryfie. Uszkodzenia mają się sumować liniowo (reguła Minera).
- **Przejście ciągliwo-kruche.** Nadwyżka stromości nad GBM ma rosnąć z progiem L.
- **Pole płynności ψ = m·e^{iφ}** — amplituda to spread kwotowań, faza to faza cyklu ceny; ma wykazywać cykl
  płynności ok. 110 sesji i poprawiać prognozy.
- **Kartka A** — reguła dywersyfikacji N·σ_p² = 1 + (N − 1)ρ̄ i mod rynkowy.
- **Kartka B** — spread fazowy S_w = 2·tanh(α·e^{iπ/4}/2) z α Corwina–Schultza jako nośnik informacji o ryzyku.
- **Kartka C** — całka Morleta ze spreadu fazowego jako cecha prognostyczna.

## Najważniejsze wnioski

### Co z notatki się nie potwierdziło
- **Przejście ciągliwo-kruche** — nadwyżka stromości nad GBM *maleje* z progiem L (+0,31 przy 10% → +0,15 przy 30%),
  a w notatce rosła.
- **Cykl płynności ~110 sesji** — istotne 2 z 30 skal, czyli mniej więcej tyle, ile daje przypadek przy 30 testach.
- **Pole płynności ψ = m·e^{iφ}** nie poprawia prognoz. Jego skalogram nie pokazuje cykli ceny: mapa e^{iφ} przy
  realnej amplitudzie fazy (~3,2 rad) rozbija cykl na harmoniczne, a falka analityczna nie widzi opadającej fazy.
- **Spread fazowy S_w = 2·tanh(α·e^{iπ/4}/2) nie niesie informacji ponad samo α.** |α| ma medianę 0,008, więc tanh
  jest liniowy, a |S_w|² = α² co do promila. Obrót e^{iπ/4} jest informacyjnie neutralny. Przebudowa z fazą
  mierzoną zamiast stałej też nie pokonuje benchmarków — patrz „Próba naprawy” niżej.
- **Ex ante krzywa Wöhlera** — prognoza HAR nie przywraca stromości (m̂ = 0,92 wobec 1,10 dla σ₆₀).
- **Dwustronna całka Morleta z Kartki C** „pobija” benchmark (+4,9%) wyłącznie dzięki danym z przyszłości —
  połowa wagi okna leży po dniu prognozy. To przestroga, nie wynik.

### Co się potwierdziło — i jak to rozumieć
- **Stromość krzywej Wöhlera:** m̂ = 2,02 [1,95; 2,11] wobec GBM 1,85 ± 0,05 (notatka: 1,99 vs 1,78). Mechanizm to
  jednak standardowe fakty stylizowane — klasteryzacja zmienności i grube ogony: spokojne epizody żyją ~1,8× dłużej,
  niż przewiduje dyfuzja, burzliwe ~0,8× krócej. Metafora zmęczenia materiału nic tu nie dodaje.
- **Skalowanie C = D²** (kolaps danych) — zgodne z teorią pierwszego przejścia dla dyfuzji.
- **Tożsamość z Kartki A** N·σ_p² = 1 + (N−1)ρ̄ — dokładna (4·10⁻¹⁴), ale podręcznikowa (Elton–Gruber).

### Wynik prognostyczny: zmienność z zakresu dnia, nie spread fazowy
Model „σ + EWMA(S_w)” (logit na ln σ₆₀ i wygładzonej energii S_w) pobija benchmark σ₆₀ z cen zamknięcia, także na
190 nowych spółkach. Rzetelny opis tego wyniku: **zmienność z zakresu dnia (H/L), wygładzona EWMA, dodaje informację
ponad σ₆₀ z zamknięć.** To fakt znany od dawna (Parkinson 1980; Garman, Klass 1980; Alizadeh, Brandt, Diebold 2002).
Wobec dobrych prostych estymatorów zmienności przewaga znika:

| Zbiór potwierdzający (190 nowych spółek), zysk względny log-loss | 21 sesji | 63 sesje | 126 sesji |
|---|---|---|---|
| „σ + EWMA(S_w)” vs σ₆₀ z zamknięć (benchmark pierwotny) | **+1,48%** | **+0,96%** | +0,70% (remis) |
| vs GARCH(1,1) | **+1,28%** | **+1,05%** | **+1,44%** |
| vs EWMA(r²) | **+1,01%** | **+0,58%** | +0,48% (remis) |
| vs Yang–Zhang 22 + 60 | **+0,64%** | **+0,41%** | +0,25% (remis) |
| vs EWMA(r²) + Parkinson | −0,20% (remis) | −0,17% (remis) | −0,31% (remis) |
| vs HAR-RV z zakresem | **−0,78% (gorszy)** | −0,22% (remis) | −0,53% (remis) |
| vs „najlepsza prosta zmienność” (wszystkie powyższe razem) | −0,36% (remis) | +0,08% (remis) | +0,35% (remis) |
| S_w dodany do „najlepszej prostej zmienności” | +0,10% (remis) | +0,06% (remis) | −0,06% (remis) |

Pogrubienie: przedział 95% po datach nie obejmuje zera. **Cała treść wyniku to zmienność.** Spread fazowy
nie dodaje niczego ponad najlepsze proste estymatory zmienności, a HAR-RV z zakresem dnia jest od niego lepszy
w horyzoncie 21 sesji. Zbiór rozwojowy daje ten sam obraz.

**Skala:** „+1,48%” to względny spadek średniego log-loss: (LL_bench − LL_model)/LL_bench, tu 0,4550 → 0,4483.
Brier poprawia się o 1,86%, AUC rośnie z 0,727 do 0,735. W prostej regule ograniczania ryzyka ta poprawa
**nie daje mierzalnej korzyści ekonomicznej** — patrz „Znaczenie ekonomiczne” niżej.

### Odporność wnioskowania (`python -m zmeczenie odpornosc --csv … --potwierdz …`)
- **Bootstrap grupuje po datach:** różnica strat jest najpierw uśredniana po wszystkich spółkach danego dnia, potem
  losowane są bloki dat wspólne dla całego przekroju. Efektywna próba to ~940 dni prognozy, nie 175 tys. wierszy.
  Naiwny bootstrap wierszy dałby przedziały 5–9× węższe.
- **Długość bloku:** wynik dla 21 i 63 sesji trzyma się przy blokach do roku; dla 126 sesji przedział obejmuje zero.
- **Rok po roku (nowe spółki):** zysk w 16/19 lat (21 sesji, test znaków p = 0,002) i 17/19 (63 sesje, p = 0,0004);
  w 10/19 dla 126 sesji.
- **Bez kryzysów:** po wyłączeniu 2008–2009 i 2020 zysk zostaje (+1,24% i +0,88%, istotnie). Nie niosą go same krachy.
- **Niezależność potwierdzenia jest w przekroju, nie w czasie** — nowe spółki obejmują te same lata.

### Znaczenie ekonomiczne: prosta reguła ograniczania ryzyka (`python -m zmeczenie ekonomia …`)
Reguła i test główny zostały zapisane przed uruchomieniem (`wyniki_ekonomia/rejestracja.txt`). Co 5 sesji portfel
równych wag wyklucza spółki o najwyższym p̂ i trzyma za nie gotówkę. Koszt to 10 pb od wartości transakcji.
- **R1 „odcięcie 20%”:** wykluczane jest 20% spółek o najwyższym p̂, więc ekspozycja zawsze wynosi 80%.
- **R2 „próg czasowy”:** spółka wypada, gdy jej p̂ przekracza 80. percentyl wcześniejszych prognoz tego samego
  modelu. Ekspozycja spada wtedy w okresach burzliwych.

**Test główny** (190 nowych spółek, obsunięcie ≥ 10% w 21 sesji, Δ Sharpe netto, CI 97,5% po dniach):
**brak istotnej różnicy ekonomicznej**, zarówno wobec σ₆₀, jak i wobec najlepszej prostej zmienności.

| 190 nowych spółek, 2009–2026, L = 10%, H = 21 | uniknięte obsunięcia | Sharpe netto | maks. obsunięcie | obrót / rok |
|---|---|---|---|---|
| trzymaj wszystko | — | 0,965 | 38,8% | 0,00 |
| R1, σ₆₀ | 36,4% | 0,943 | 30,7% | 0,87 |
| R1, najlepsza prosta zmienność | 37,0% | 0,924 | 30,8% | 2,16 |
| R1, σ + EWMA(S_w) | 37,6% | 0,945 | 30,6% | 1,06 |
| R2, σ₆₀ | 23,0% | 0,903 | 27,9% | 0,39 |
| R2, HAR-RV z zakresem | 24,5% | 0,971 | 20,8% | 1,08 |
| R2, najlepsza prosta zmienność | 24,2% | 0,941 | 21,4% | 1,02 |
| R2, σ + EWMA(S_w) | 23,6% | 0,934 | 22,5% | 0,51 |

Δ Sharpe netto „σ + EWMA(S_w)” − σ₆₀: R1 +0,003 [−0,022; +0,025], R2 +0,031 [−0,033; +0,131].
Wobec najlepszej prostej zmienności: R1 +0,021 [−0,000; +0,043], R2 −0,007 [−0,037; +0,026].

- **Prognozy działają jako filtr ryzyka, ale wszystkie prawie jednakowo.** Wykluczenie 20% pozycji usuwa 36–38%
  obsunięć (lift ≈ 1,8; losowy wybór daje 1). „σ + EWMA(S_w)” unika o 1,1 pp więcej obsunięć niż σ₆₀ (istotnie),
  ale Sharpe rośnie tylko o 0,003. Przewaga brutto znika już przy koszcie 1,8 pb od transakcji.
- **Wyczucie czasu widać tylko w maksymalnym obsunięciu.** W R2 szybsze estymatory zmniejszają je z 27,9% (σ₆₀) do
  20,8–22,5%. To jednak jeden epizod na 17 lat, bez przedziału ufności. Różnice Sharpe’a wynoszą +0,03–0,04 we
  wszystkich horyzontach, a przedziały obejmują zero. HAR-RV z zakresem i najlepsza prosta zmienność tną obsunięcie
  co najmniej tak dobrze jak „σ + EWMA(S_w)”.
- **Wzorzec spoza rejestracji (wskazówka, nie wynik).** W regułach odcięcia na nowych spółkach „σ + EWMA(S_w)” ma
  wyższy Sharpe netto niż najlepsza prosta zmienność w 6 z 9 przypadków (+0,02 do +0,07) i nigdzie niższy. Na
  spółkach rozwojowych tylko w 2 z 9. Spread fazowy tego nie tłumaczy, bo S_w dodany do najlepszej zmienności daje
  ≈ 0. Tłumaczy to raczej gładkość: model z dwiema zmiennymi ma o połowę mniejszy obrót i wyższy Sharpe brutto. Możliwe
  wyjaśnienie, niesprawdzone: zakres z 1 i 5 sesji wyklucza spółki zaraz po gwałtownym ruchu, więc reguła traci
  krótkoterminowe odbicie. Porównań jest tu 72, więc to tylko trop do testu na nowych danych.
- **Każda reguła obniża Sharpe względem „trzymaj wszystko”** (0,965 → 0,90–0,97), choć tnie zmienność z 19,1% do
  13,7% i maksymalne obsunięcie z 38,8% do 21–31%. Tu działa obciążenie przeżycia: zmienne spółki, które dotrwały do
  dzisiejszego S&P 500, miały wysokie zwroty, a reguła je wyklucza. Na próbie ze spółkami wycofanymi porównanie
  z „trzymaj wszystko” wypadłoby zapewne korzystniej dla reguły. Porównanie prognoz między sobą jest na to mniej
  wrażliwe, ale nie odporne.

**Wniosek:** istotny zysk w log-loss (+1,48%) nie przekłada się w prostej regule na mierzalną korzyść ekonomiczną.
Jedyna widoczna korzyść to szybsze cięcie ekspozycji w krachu, a tę równie dobrze daje najlepsza prosta zmienność.

### Próba naprawy: spread fazowy z fazą mierzoną (`python -m zmeczenie faza --csv … --csv2 …`)
**Dlaczego stała faza nie może być odkryciem.** S_w = 2·tanh(α·e^{iπ/4}/2) to odwracalna funkcja jednego szeregu α,
więc żaden wzór zbudowany na S_w nie zawiera więcej informacji niż samo α. Notatka mówi to sama (pkt 5.1:
„brakowało tylko danych na drugiej osi”). Jedyna uczciwa przebudowa to dać fazie własne dane.

**Przebudowany wzór.** Corwin–Schultz liczy dwa momenty, β i γ, a zostawia z nich jedną różnicę. Zachowanie obu
daje wektor zespolony:

    Z = e^{−iπ/4}·(√β + i√γ) = A·e^{iφ},        α = −(2 + √2)·A·sin φ

- Dla czystej dyfuzji E β = E γ, więc kąt π/4 z Kartki B to **kierunek dyfuzji**. Faza φ mierzy odejście od niego:
  spread daje φ < 0, trend i luki φ > 0.
- Moduł A = √(β + γ) to energia zakresu, czyli zmienność. Klasyczny spread to „moduł × sinus fazy”; tożsamość
  zgadza się co do 2·10⁻¹⁶. W danych 90% wartości φ leży między −0,8° a +1,2°.

**Trzy mierzone fazy** (`faza.py`):
- kąt φ wektora, także w skalach 5 i 22 sesji (zakresowy iloraz wariancji);
- faza cyklu kwartalnego modułu: całka Morleta z Kartki C przy 63 sesjach oraz indeks sezonowy;
- faza kierunkowa: zasięg w dół wobec zasięgu w górę.

**Wynik.** 24 warianty na dwóch rozłącznych zbiorach (A: 125 spółek, B: 190), z protokołem i regułą zapisanymi przed
oceną (`wyniki_faza/protokol.txt`). Najmocniejszym benchmarkiem okazał się „HAR-RV z zakresem”, więc to on jest
poprzeczką. Zysk względny log-loss po dodaniu fazy do tego benchmarku:

| Dodane do „HAR-RV z zakresem” | 21 sesji (A / B) | 63 sesje (A / B) | 126 sesji (A / B) |
|---|---|---|---|
| faza cyklu (Morlet, 63 sesje) | +0,07% / +0,16% | +0,03% / +0,03% | −0,06% / +0,02% |
| indeks sezonowy (4 kwartały) | **+0,12% / +0,19%** | −0,09% / −0,03% | −0,33% / −0,08% |
| kąt φ wektora (τ = 66) | −0,11% / **−0,17%** | −0,19% / **−0,18%** | **−0,95% / −0,57%** |
| faza kierunkowa (τ = 22) | −0,05% / +0,05% | −0,13% / **−0,07%** | **−0,26% / −0,13%** |
| *HAR na module \|Z\| zamiast zakresu sesji* | −0,10% / **−0,15%** | −0,09% / −0,09% | −0,03% / −0,06% |

Pogrubienie: przedział 95% po datach nie obejmuje zera.

- **Żaden wariant nie spełnia reguły** (istotnie lepszy w obu zbiorach w co najmniej 2 z 3 zadań, nigdzie istotnie
  gorszy), więc spread fazowy jako całość nie przechodzi do potwierdzenia.
- **Kąt φ szkodzi, faza kierunkowa nic nie wnosi,** a HAR na module |Z| jest nieco gorszy niż HAR na zakresie sesji.
- **Jedyny powtarzalny efekt to cykl kwartalny przy 21 sesjach:** +0,12% i +0,19%, istotnie w obu zbiorach. Na
  świeżych spółkach się potwierdził (+0,15%), poza czasem już nie — patrz niżej. Jest kilkanaście razy mniejszy niż
  zysk samego HAR-RV wobec σ₆₀ (+2,4% i +2,2%) i z natury dotyczy tylko horyzontów krótszych niż kwartał.
- **To nie jest odkrycie o spreadzie.** Mechanizm to kwartalne publikacje wyników. Cykl widać w module |Z|
  (autokorelacja przy 63 sesjach 0,09–0,10 wobec tła 0,03), a w starym |S_w| prawie wcale (0,015–0,017 wobec tła
  0,007–0,010).

**Wniosek:** spreadu fazowego nie da się uczciwie przebudować w istotne odkrycie. Postać biegunowa porządkuje wzór
i wyjaśnia, skąd bierze się π/4, ale jej moduł to znana zmienność z zakresu, a faza niesie co najwyżej +0,1–0,2%
przy jednym horyzoncie.

### Potwierdzenie cyklu kwartalnego na świeżych spółkach (`python -m zmeczenie faza-potwierdz --csv …`)
Uruchomiony poza regułą: wariant nie spełniał reguły 2 z 3, więc według protokołu potwierdzenia nie powinno być.
To świadome odstępstwo od protokołu (odnotowane też w `wyniki_faza/protokol.txt`), ograniczone do jedynego efektu
powtarzalnego w obu zbiorach rozwojowych. Test zarejestrowano przed pobraniem cen
(`wyniki_faza_potwierdzenie/rejestracja.txt`, z sumami SHA-256 kodu): jeden wariant („HAR-RV + sezon (4 kw.)”), jeden
benchmark („HAR-RV z zakresem”), jedno zadanie (obsunięcie ≥ 10% w 21 sesji), jeden próg (przedział 95% > 0).

**Zbiór C.** Obecne składy S&P 500 i S&P MidCap 400 minus spółki A i B: 594 kandydatów, lista ustalona mechanicznie.
Pobrano 591; reguła „kurs w ≥ 99% sesji 2005–2026” zostawiła 321 spółek (82 z S&P 500, 239 z S&P 400). Reguła świec
zdegenerowanych nie odrzuciła żadnej.

| | spółek | prognoz | zysk względny log-loss | przedział 95% | wynik |
|---|---|---|---|---|---|
| **test główny: C, 2005–2026** | 321 | 302 763 | **+0,15%** | **[+0,06%; +0,24%]** | **POTWIERDZONY** |
| test wtórny: C, 1990–2004 (lat nieużywanych wcześniej) | 105 | 62 891 | −0,02% | [−0,05%; +0,02%] | replikacji brak |
| *dla porównania: zbiory rozwojowe A / B* | 125 / 190 | | +0,12% / +0,19% | oba > 0 | |

- **Na nowych spółkach efekt jest, w nowym okresie — nie.** Wielkość +0,15% leży między wynikami rozwojowymi; działa
  w obu indeksach (S&P 500 +0,13%, S&P 400 +0,15%, oba istotnie), w 14 z 19 lat, u 57% spółek.
- **W latach 1990–2004 cykl nic nie daje.** Możliwe przyczyny: inne terminy i inna treść publikacji wyników przed
  Reg FD (2000) i SOX (2002), mniejsza próba (105 spółek) albo efekt związany z ostatnimi dwiema dekadami.
- **Werdykt dla spreadu fazowego się nie zmienia.** Test dotyczy jednego horyzontu i mechanizmu kwartalnych wyników,
  a przy 63 i 126 sesjach cykl nic nie wnosi (w zbiorze C: −0,03% i −0,08%).

**Obserwacja poboczna (po teście, nierejestrowana).** W latach 1990–2004 kąt φ — czyli właśnie faza wektora CS — daje
istotny zysk ponad najlepszą prostą zmienność we wszystkich trzech zadaniach: +0,53%, +0,76% i +1,05%. W latach
2005–2026 ten sam wariant daje +0,13–0,15% przy 21 sesjach i nic przy dłuższych. Decymalizacja kursów z 2001 r. tego
nie tłumaczy: zysk trwa w latach 2001–2004. To hipoteza, nie wynik. Wyszła po obejrzeniu 25 wariantów i można ją
uczciwie sprawdzić tylko na nietkniętych danych, np. na latach 1990–2004 spółek A i B.

## Ograniczenia
- **Obciążenie przeżycia jest tu poważniejsze niż zwykle.** Badamy obsunięcia, a z próby wypadły spółki, które
  obsunęły się najbardziej (Lehman, Bear Stearns, …). Oba zbiory pochodzą z dzisiejszego S&P 500. Kalibracja prognoz
  jest prawie na pewno przesunięta; ranking modeli może się utrzymać, ale nie musi. Rzetelny test wymaga składu
  indeksu w punkcie w czasie i danych spółek wycofanych (Yahoo ich nie ma).
- Ceny Yahoo są skorygowane o dywidendy i splity (jeden czynnik na dzień — stosunki H/L/O/C w sesji zachowane).
- Zbiór 190 spółek został zużyty na potwierdzenie i porównania; w szukaniu fazy mierzonej służył jako drugi zbiór
  rozwojowy. Świeży zbiór C (321 spółek, 2005–2026) i jego lata 1990–2004 zostały zużyte na jednorazowe potwierdzenie
  cyklu kwartalnego. Nietknięte zostają lata 1990–2004 spółek A i B.
- Zbiór C pochodzi z dzisiejszych składów, a w teście 1990–2004 obejmuje tylko spółki notowane nieprzerwanie od 1990 r.
  Obciążenie przeżycia jest tam jeszcze silniejsze niż w latach 2005–2026.
- **Daty rejestracji nie wynikają z historii Gita.** Repozytorium opublikowano jednym commitem już po wszystkich
  analizach, więc kolejność „rejestracja → wynik” poświadczają tylko daty w plikach i sumy SHA-256 kodu, nie
  niezależny znacznik czasu. Kolejne testy (np. lata 1990–2004 spółek A i B) będą rejestrowane osobnym commitem
  przed uruchomieniem.

## Uruchomienie

```bash
pip install -e ".[test,data]"
```

Dane rynkowe nie są w repozytorium (licencja Yahoo Finance, pliki do 228 MB); katalog `dane_rynkowe/` tworzą
poniższe komendy. Ceny skorygowane pobrane później mogą się nieznacznie różnić od użytych w wynikach.

Dane z Yahoo Finance (`yfinance`, instalowany z opcją `data`): 125 spółek rozwojowych i VIX, potem 190 spółek
potwierdzających:

```bash
python pobierz_dane.py
```

```bash
python pobierz_dane.py --zestaw potwierdzajacy --vix "" --plik dane_rynkowe/sp_holdout.csv
```

Główne komendy (każda zapisuje raport, JSON i rysunki do własnego katalogu `wyniki_*`):

```bash
python -m zmeczenie maszyna --csv dane_rynkowe/sp_large.csv
```

```bash
python -m zmeczenie fazowy --csv dane_rynkowe/sp_large.csv --potwierdz dane_rynkowe/sp_holdout.csv
```

```bash
python -m zmeczenie odpornosc --csv dane_rynkowe/sp_large.csv --potwierdz dane_rynkowe/sp_holdout.csv
```

```bash
python -m zmeczenie ekonomia --csv dane_rynkowe/sp_large.csv --potwierdz dane_rynkowe/sp_holdout.csv
```

```bash
python -m zmeczenie faza --csv dane_rynkowe/sp_large.csv --csv2 dane_rynkowe/sp_holdout.csv
```

Jednorazowe potwierdzenie cyklu kwartalnego na świeżych spółkach (lista ustalona przed pobraniem cen, rejestracja
w `wyniki_faza_potwierdzenie/`). Pierwsza komenda pobiera ceny, druga liczy test i sprawdza sumy kodu z rejestracji.
Kod był po rejestracji edytowany wyłącznie w komentarzach i docstringach (26.11.2026: usunięte, potem dopisane
nowe), więc sumy bajtowe się zmieniły. Kontrola przyjmuje też identyczne drzewo składni bez docstringów
(`sumy_ast.txt`, policzone z wersji zarejestrowanej) i odrzuca każdą zmianę samego kodu:

```bash
python pobierz_dane.py --zestaw swiezy --od 1990-01-01 --do 2026-11-11 --vix "" --plik dane_rynkowe/sp_swieze.csv
```

```bash
python -m zmeczenie faza-potwierdz --csv dane_rynkowe/sp_swieze.csv
```

Pozostałe: `morlet`, `calki` (całki ze spreadem fazowym), `maszyna --vix dane_rynkowe/vix.csv`, a z pierwszej wersji
`wohler`, `pole`, `portfel`, `wszystko`, `demo` (panel syntetyczny, bez danych).

## Architektura

| Etap | Moduł | Co robi |
|---|---|---|
| dane | `dane.py` | CSV → panel OHLC, cięcie na próbki, panel syntetyczny o znanym spreadzie |
| teoria | `teoria.py` | E[τ_D], pełny rozkład czasu do obsunięcia, mediana, korekta BGK, D_t Minera |
| diagnoza | `wohler.py` | krzywa Wöhlera, skan progu L, benchmark GBM, mediany KM vs mediana teorii |
| diagnoza | `spread.py`, `falki.py`, `pole.py` | CS/AR/EDGE, jądra całkowe, ψ = m·e^{iφ}, lead-lag vs prędkość i poziom ceny |
| diagnoza | `portfel.py` | reguła dywersyfikacji, mod rynkowy, Marczenko–Pastur |
| prognoza | `prognoza.py` | cechy bez zaglądania w przyszłość, HAR, logit, backtest walk-forward, bootstrap po datach |
| prognoza | `morlet.py`, `calki.py` | przyczynowe całki (Morlet, Paul, DOG, Haar, Laplace) ze spreadem fazowym |
| prognoza | `szukanie.py` | szukanie z dziennikiem prób i jednorazowym potwierdzeniem na nowych spółkach |
| prognoza | `odpornosc.py` | Yang–Zhang, GARCH(1,1), HAR-RV z zakresem; wrażliwość bloków, lata, bez kryzysów |
| prognoza | `faza.py`, `szukanie_fazy.py` | spread fazowy w postaci biegunowej: moduł, kąt, faza cyklu kwartalnego i kierunkowa; szukanie z protokołem |
| prognoza | `potwierdzenie_fazy.py` | dobór świeżych spółek według reguł z rejestracji, jednorazowy test cyklu kwartalnego, test poza czasem |
| ekonomia | `ekonomia.py` | reguły odcięcia i progu czasowego, Sharpe netto, maks. obsunięcie, obrót, koszt progowy |
| całość | `maszyna.py` | orkiestrator: `Maszyna(Konfiguracja(...)).run()` |

## Poprawki względem notatki

1. **Pełny rozkład czasu do obsunięcia** — odwrócenie transformaty Laplace’a (Taylor 1975, Lehoczky 1977; metoda
   stałego Talbota, Abate–Valkó 2004; błąd 3·10⁻¹²), a nie tylko średnia E[τ].
2. **Mediana do mediany** — mediany Kaplana–Meiera porównywane z medianą teorii, nie ze średnią.
3. **Korekta ciągłości Broadiego–Glassermana–Kou** (Mathematical Finance 1997; Asmussen, Glynn, Pitman 1995) dla
   dziennego monitoringu: β = −ζ(½)/√(2π) ≈ 0,5826. Dla obsunięcia działa dwukrotnie (zaniżone maksimum + przestrzał
   progu), więc efektywny próg to D + 2β·σ. Zgodność z Monte Carlo co do promila.
4. **Lead-lag względem poziomu ceny,** nie tylko prędkości — poziom opóźnia się o 90° − 180°/P.
5. **Detektor błędnych odczytów** nie tnie już prawdziwych krachów z odbiciem (AIG 2008, 13.03.2020).
6. **Całki przyczynowe** (jednostronne okno z korektą dopuszczalności) zamiast dwustronnej całki z Kartki C.
7. **Prognoza z uczciwym testem:** walk-forward, wybór modułów tylko na przeszłości z buforem H, bootstrap po datach,
   rejestracja przed potwierdzeniem, Bonferroni.

## Szczegóły wyników

### Maszyna (wszystkie moduły notatki) vs benchmarki, 125 spółek

| Zadanie | vs GBM z notatki | vs klimatologia | vs σ₆₀ (logit σ) |
|---|---|---|---|
| obsunięcie ≥ 10% w 21 sesji | **+24,5%** | **+13,4%** | −0,5% (remis) |
| obsunięcie ≥ 10% w 63 sesje | **+26,6%** | **+9,5%** | −1,4% (remis) |
| obsunięcie ≥ 20% w 126 sesji | **+19,1%** | +5,3% (remis) | −3,4% (remis) |

Moduły notatki (teoria pierwszego przejścia, pole płynności, mod rynkowy, obsunięcia) nie dodają nic ponad σ₆₀.
**VIX** (`--vix`) też nie: „logit σ+VIX” vs „logit σ” daje −0,1% / −0,6% / −2,8% (remisy).

### Całki ze spreadem fazowym (logit tylko na cechach całki) vs σ₆₀

| Całka | 21 sesji | 63 sesje | 126 sesji |
|---|---|---|---|
| Laplace | +0,6% (remis) | −0,9% (remis) | −0,6% (remis) |
| Paul | −0,2% (remis) | −1,1% (remis) | −1,6% (remis) |
| DOG | −0,5% (remis) | −1,3% (remis) | −1,8% (remis) |
| Haar | −1,6% (gorsza) | −2,2% (gorsza) | −2,2% (remis) |
| Morlet przyczynowy | −2,4% (gorsza) | −3,0% (gorsza) | −2,2% (remis) |
| *Morlet dwustronny z notatki ⚠ (przeciek)* | *„+4,9%”* | *„+3,0%”* | *„+3,2%”* |

### Szukanie z rejestracją (`wyniki_szukanie/`)
15 wariantów ze S_w wstawionym w różne wzory (HAR, EWMA, Miner, teoria pierwszego przejścia, czas zmiennościowy,
S_w z Abdiego–Ranaldo, nieliniowości) na 125 spółkach. Regułą ustaloną z góry wybrano „σ + EWMA(S_w)”, a następnie
potwierdzono jednorazowo na 190 nowych spółkach (Bonferroni na 3 zadania): +1,48% i +0,96% istotnie, +0,69% remis.
Rejestracja, dziennik wszystkich prób i rysunek 7 są w katalogu. Interpretacja tego wyniku — patrz „Najważniejsze wnioski”.

## Testy

```bash
pytest
```

114 testów, w tym:
- brak zaglądania w przyszłość dla całego potoku (także z VIX, całkami, GARCH-em, bankiem cech S_w i progiem
  czasowym reguły ryzyka);
- zwroty i koszty portfela reguły liczone ręcznie dla zadanego dnia; „wróżka” znająca wynik ma lift > 2, szum ≈ 1;
- postać biegunowa odtwarza α Corwina–Schultza co do 10⁻¹³; dla czystej dyfuzji faza ≈ 0, a spread 1% obraca ją
  poniżej osi i daje α ≈ 0,01; faza cyklu odzyskuje położenie szczytu, a płaski szereg nie ma cyklu;
- reguły doboru świeżych spółek (braki kursów, świece zdegenerowane, dni spoza sesji) i zgodność stałych testu
  z zapisaną rejestracją; kontrola sum przyjmuje kod bez komentarzy
  i docstringów, a odrzuca każdą zmianę kodu;
- bootstrap rzeczywiście grupuje po datach (przy wspólnym szoku przekroju przedział jest >3× szerszy niż naiwny);
- zgodność rozkładu z dokładnym szeregiem i z Monte Carlo przy dziennym próbkowaniu;
- dwustronna całka z notatki zależy od przyszłości, przyczynowa — nie;
- EDGE zgodny co do bitu z pakietem `bidask`; Yang–Zhang zgodny ze zmiennością z zamknięć na danych bez spreadu.

## Praca z AI

Przy pisaniu kodu, testów, analiz i tekstów korzystałem z asystenta AI (Claude). Wszystkie liczby w tym
README można odtworzyć komendami z sekcji „Uruchomienie”, a testy sprawdzają m.in. brak zaglądania
w przyszłość w całym potoku.

## Licencja

MIT — zob. [LICENSE](LICENSE). Dane rynkowe nie są objęte licencją repozytorium (patrz „Uruchomienie”).
