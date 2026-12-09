# Tahák k obhajobě SFC

Praktická příprava k přibližně tříminutové prezentaci a následné diskusi. Čísla a
ukázkový výstup níže odpovídají aktuálnímu přibalenému checkpointu a výsledkům projektu;
demo ukazuje jeden konkrétní příklad, ne průměrnou přesnost modelu.

## Co mít otevřené

1. **Prezentaci:** [slides/05-xvesela00.pdf](../slides/05-xvesela00.pdf). Má pět snímků
   včetně titulního: otázka a metoda, hlavní výsledky, prefixové predikce, závěr a limity.
2. **Hlavní tabulku výsledků:** [README.md, výsledky](../README.md#8-results).
3. **Grafy, na které se můžete během diskuse odkázat:**
   - [fig_main_comparison.pdf](../results/fig_main_comparison.pdf) – srovnání modelů,
   - [fig_data_efficiency.pdf](../results/fig_data_efficiency.pdf) – vliv velikosti trénovací
     množiny (graf na snímku s hlavním výsledkem),
   - [fig_early_classification.pdf](../results/fig_early_classification.pdf) – přesnost
     podle délky pozorovaného prefixu,
   - [inspect_sitting.pdf](../results/inspect_sitting.pdf) a
     [inspect_sitting_timesteps.pdf](../results/inspect_sitting_timesteps.pdf) – konkrétní
     ukázka průchodu modelem a vývoj rozhodnutí.
4. **Zdrojový kód jako karty v editoru:**
   - [src/attention.py](../src/attention.py) – maska, škálovaná attention, hlavy a blok,
   - [src/models.py](../src/models.py) – transformer, `forward`, `forward_positions`,
     `forward_prefix`, `readout_positions`,
   - [src/train.py](../src/train.py) – `train_torch`, anytime objective a early stopping,
   - [src/data.py](../src/data.py) – kanály, okna, split, standardizace.
5. **Terminál v kořeni projektu**, připravený na demo příkaz v poslední části. Pro rychlé
   předvedení stačí přibalený checkpoint `models/har_causal_transformer.pt`; není nutné
   trénovat model během obhajoby.
6. Volitelně otevřete [docs/defence-preparation.md](./defence-preparation.md) a
   [docs/figures-guide.tex](./figures-guide.tex), pokud čekáte podrobné otázky k interpretaci
   výsledků a grafů.

## Co říct a co musíte umět vysvětlit

### Krátká osnova prezentace

- **Problém:** Klasifikace šesti aktivit z dat telefonu nošeného v pase. Vstupem je okno
  128 časových vzorků a 9 senzorových kanálů.
- **Metoda:** Porovnání transformeru s 1D CNN, GRU a logistickou regresí. Transformer používá
  ručně implementovanou multi-head self-attention; v kauzální variantě lze předpovídat
  z prefixu okna.
- **Výsledek:** CNN má nejvyšší bodový odhad macro-F1 (0,915 proti 0,900 u kauzálního
  transformeru) a trénuje se rychleji (zhruba 20 s proti 375 s v naměřeném nastavení).
  Při pouhých třech seedech ale rozdíl CNN–transformer není rozlišitelný.
- **Přínos a závěr:** Kauzální model dává přesnou křivku predikce podle množství pozorovaných
  dat. To je přínos včasného rozhodování, nikoli důkaz vyšší celkové přesnosti.
- **Limity:** Jedna datová sada a jedno oficiální rozdělení, pouze tři seedy, šumová
  validace na čtyřech lidech. Výsledky nepřenášejte automaticky na jiné senzory nebo data.

### Attention a tvary tenzorů

Ve výchozí konfiguraci platí `B=32` (počet oken v batchi), `T=128` (počet časových kroků),
`C=9` (kanály), `D=64` (`d_model`), `H=4` (počet hlav) a `d_k=D/H=16`.

1. Vstup má tvar `(B,T,C) = (32,128,9)`. Lineární projekce převede devět čísel v každém
   časovém kroku na vektor šířky 64: `(B,T,D)`.
2. Přičte se poziční informace. Bez ní by attention sama neznala pořadí časových kroků.
3. Tři naučené projekce vytvoří `Q`, `K`, `V`. Rozdělení do čtyř hlav dá každému tvar
   `(B,H,T,d_k) = (32,4,128,16)`.
4. `Q Kᵀ` počítá podobnost každého dotazu s každým klíčem. Tvar skóre je
   `(B,H,T,T) = (32,4,128,128)`.
5. Skóre se dělí `sqrt(d_k)` – zde `sqrt(16)=4`. Bez škálování by skalární součiny rostly
   s rozměrem a softmax by se mohl saturovat; pak by jeho gradienty byly malé.
6. Kauzální maska před softmaxem zakáže budoucí pozice. Řádek pro čas `t` smí vidět jen
   `0..t`; v matici jsou zakázané prvky nad diagonálou. `softmax` běží přes poslední osu
   (`T` klíčových pozic), takže povolené váhy v každém řádku dávají dohromady 1.
7. Váhy násobí `V`, čímž vznikne vážená kombinace hodnot tvaru `(B,H,T,d_k)`. Hlavy se
   spojí zpět do `(B,T,D)` a projekce `W_O` je promíchá.
8. V každém encoder bloku následují reziduální spojení a position-wise feed-forward network
   (FFN). Attention míchá informace mezi časy; FFN transformuje vlastnosti každého času
   samostatně.

Proč je to důležité: attention skóre mají velikost `B × H × T × T`, tedy kvadratickou
závislost na délce sekvence. Při zdvojnásobení `T` se tato část zvětší čtyřikrát.
V `src/attention.py` spusťte `.venv/bin/python src/attention.py` a vysvětlete vypsané tvary.

### Readout, prefix a anytime loss

- **Readout** je způsob, jak z reprezentací časových kroků získat vektor pro klasifikaci.
  Bidirekční transformer zprůměruje všechny časové reprezentace. Kauzální transformer vezme
  poslední reprezentaci: díky masce obsahuje informace jen do tohoto času.
- **`forward_prefix(x, k)`** klasifikuje jen prvních `k` vzorků. Ořízne vstup na `x[:, :k]`
  a provede predikci. Kauzální maska zajišťuje, že model nevidí budoucnost. Ověřené chování
  je, že tato predikce odpovídá predikci z pozice `k-1` při zpracování celého okna.
- **`forward_positions`** vrací klasifikační skóre na více pozicích najednou; výstup má tvar
  `(B,K,6)`, kde `K` je počet pozic a šest je počet aktivit.
- **Anytime objective** je cíl naučit jeden model správně klasifikovat z různě dlouhých
  prefixů. **Anytime loss** je konkrétní průměr cross-entropy na pozicích po 16, 32, …, 128
  vzorcích. V implementaci se stejný štítek zopakuje pro každý prefix a cross-entropy se
  zprůměruje přes okna i pozice. Pojmy se v projektu často používají zaměnitelně.

### Protokol, výsledky a limity tvrzení

- **Subject-disjoint split:** všechna okna jednoho člověka zůstávají v jedné části. Oficiální
  test obsahuje devět lidí, kteří nejsou v tréninku; validace vybírá celé lidi z oficiální
  trénovací části. Okna se překrývají z 50 %, proto by náhodné rozdělení jednotlivých oken
  mohlo dát velmi podobná data do tréninku i validace.
- **Scaler on train only:** pro každý kanál se průměr a směrodatná odchylka spočítají pouze
  z trénovacích dat (u podmnožinového experimentu jen z použité trénovací podmnožiny).
  Stejné hodnoty se použijí na validaci a test. Test tak neovlivní předzpracování.
- **Tři seedy:** každý stochastický model se natrénuje třikrát. Výsledky kolísají kvůli
  náhodné inicializaci a trénování. Porovnání je párované: pro každý seed se odečtou výsledky
  modelů se stejným seedem.
- **Paired 95% bootstrap interval:** interval se počítá z bootstrapového převzorkování tří
  rozdílů mezi modely podle seedů, nikoli z 2 947 jednotlivých testovacích oken. Je velmi
  hrubý, protože jsou jen tři páry. Exaktní sign-flip test má při třech seedech nejmenší
  dosažitelnou oboustrannou p-hodnotu 0,25. Proto interval přes nulu znamená „rozdíl jsme
  s těmito daty/seedy nerozlišili“, nikoli „modely jsou stejné“.
- **Hlavní srovnání:** CNN má macro-F1 `0.9152 ± 0.0111`, kauzální transformer
  `0.9001 ± 0.0204`. Rozdíl transformer minus CNN je přibližně `−1.5` procentního bodu
  s 95% intervalem `[−4.1, +0.6]` a CNN vede v jednom ze tří seedů. Bodový odhad favorizuje
  CNN, ale interval protíná nulu; neprohlašujte statisticky jisté vítězství ani ekvivalenci.
- **Proč CNN může fungovat lépe:** konvoluce má přirozený předpoklad lokálních časových
  vzorů a sdílí stejné filtry v čase; tato struktura může být pro senzorové signály účinná
  i s menším množstvím dat. CNN dosáhne přibližně 90 % už s 5 % trénovacích oken. Transformer
  s daty postupně zlepšuje výsledek, ale zde CNN nedostihne. Jde o výsledek tohoto úkolu,
  ne univerzální tvrzení, že CNN je vždy lepší.
- **Graf efektivity dat (snímek 3):** CNN se drží přibližně v pásmu 0.90–0.92; kauzální
  transformer roste zhruba z 0.84 při 5 % dat na 0.90 při 100 %, s kolísáním mezi body.
  Nelze extrapolovat, že se křivky někde v budoucnu protnou.
- **Graf prefixů:** přesnost kauzálního modelu roste od přibližně 0.846 po 16 vzorcích
  (0,32 s) k přibližně 0.900 po 128 vzorcích (2,56 s). Jde o množství pozorovaných dat,
  nikoli o naměřenou latenci výpočtu. Kauzální maska zaručuje, že každý prefix nevidí
  budoucnost.
- **Leakage experiment:** očekávalo se, že náhodné rozdělení oken zvýší validační výsledek.
  Pozorované macro-F1 bylo 0.961 pro window split a 0.960 pro subject split – nárůst se
  neukázal. Rozdělení ale také změnilo obtížnost osob ve validaci, takže vliv úniku nelze
  od vlivu obtížnosti oddělit. Výsledek je neprůkazný, nikoli důkaz, že překryv nevadí.
- **Early stopping:** vybírá checkpoint podle validačního macro-F1. Validace na čtyřech
  osobách je téměř saturovaná a může být hlučná; to zvyšuje nejistotu výběru epochy. Dalším
  krokem by byla subject-wise cross-validation a více seedů.
- **Kapacita:** širší varianta měla asi 4,9× více parametrů než CNN, ale její srovnání
  současně měnilo i trénovací nastavení (např. learning rate, počet epoch a patience).
  Experiment proto čistě neizoluje samotný vliv kapacity.
- **Výpočetní časy:** jsou orientační naměřené trénovací časy na 16 CPU jádrech, ne garance
  obecné rychlosti ani čas inference na zařízení.

## Slovníček pojmů

| Pojem | Význam v tomto projektu |
|---|---|
| Vzorek / timestep | Jedno měření v čase; při 50 Hz je mezi vzorky 0,02 s. |
| Okno (window) | 128 po sobě jdoucích vzorků, tedy 2,56 s; každý vzorek má devět hodnot. Okna se překrývají o 50 %. |
| Kanál (channel) | Jedna měřená veličina: body acceleration x/y/z, gyroscope x/y/z a total acceleration x/y/z. |
| Body acceleration | Zrychlení těla po odečtení gravitace. |
| Total acceleration | Celkové zrychlení včetně gravitace. |
| Gyroscope | Úhlová rychlost ve třech osách. |
| Batch `B` | Počet nezávislých oken zpracovaných společně. |
| `d_model` (`D`) | Šířka skryté reprezentace jednoho časového kroku; zde 64. |
| Hlava (head) | Jedna naučená projekce/sada vah attention; zde jsou čtyři paralelní hlavy. |
| `d_k` | Šířka jedné hlavy, `D/H`; zde 16. |
| Query / Key / Value (`Q/K/V`) | Naučené projekce reprezentace; Q hledá, K určuje podobnost a V nese informaci váženou attention. |
| Softmax | Převod skóre na nezáporné váhy, jejichž součet na daném řádku je 1. |
| Kauzální maska | Zakáže pozici vidět budoucí časové kroky. |
| Readout | Způsob, jak se skryté stavy převedou na vstup klasifikační vrstvy. |
| Prefix | Začátek okna délky `k`; model může rozhodnout dříve než po všech 128 vzorcích. |
| Anytime objective/loss | Cíl / konkrétní loss učící správnou klasifikaci na několika délkách prefixu. |
| Logits | Ne-normalizovaná skóre šesti tříd před softmaxem. |
| Standardizace / scaler | Per-channel transformace `(x − mean) / std`. Statistiky se fitují jen na tréninku. |
| Seed | Číslo inicializující pseudonáhodné volby pro opakovatelnost; jiné seedy měří citlivost na náhodnost. |
| Subject-disjoint | Žádný člověk nemá okna zároveň v trénovací a testovací části. |
| Macro-F1 | F1 se spočítá pro každou třídu a pak se třídy zprůměrují se stejnou vahou. |
| Cross-entropy | Klasifikační loss, která penalizuje nízkou pravděpodobnost správné třídy. |
| Bootstrap interval | Interval nejistoty odhadnutý převzorkováním pozorovaných rozdílů; tady jsou jednotkami seedy. |
| CI (confidence interval) | Interval spolehlivosti; zde 95% bootstrap interval párovaného rozdílu. |
| p-hodnota | Míra slučitelnosti pozorovaného rozdílu s nulovým rozdílem za předpokladů daného testu; sama není pravděpodobností, že nulová hypotéza platí. |
| Sign-flip test | Test, který zkouší všechny změny znamének párovaných rozdílů; při třech párech má malou rozlišovací sílu. |
| „Nerozlišitelné“ | Data neukazují dost přesvědčivý rozdíl. Neznamená to, že jsou modely ekvivalentní. |
| Leakage (únik) | Informace z validačních/testovacích dat se nepřímo dostane do tréninku nebo rozhodování. |
| Inductive bias | Vlastnost architektury, která jí předem usnadňuje hledat určité vzory; u CNN lokální vzory a sdílení filtrů. |
| Reziduální spojení | Přičte vstup podvrstvy k jejímu výstupu (`x + f(x)`), což zachovává přímou cestu pro informace a gradient. |
| FFN | Position-wise feed-forward network: stejná malá MLP transformace aplikovaná zvlášť na každý časový krok. |
| LayerNorm / pre-LN | Normalizace vlastností; pre-LN znamená, že se normalizuje vstup podvrstvy před attention nebo FFN. |
| Early stopping / patience | Ukončení tréninku, pokud se validační metrika po určený počet epoch nezlepší. |
| Ablace | Změna jedné či více částí konfigurace za účelem zkoumání jejich vlivu; při více změnách najednou nelze účinky oddělit. |

## Demo: příkaz, skutečný výstup a jeho výklad

### Doporučený příkaz

Přibalený checkpoint umožňuje projít jeden skutečný testovací příklad, výpočet attention
a predikci z prefixů bez nového trénování:

```bash
bash run_explain.sh --class SITTING --timesteps --stride 16 --out /tmp/sfc-defense-demo
```

`--class SITTING` vybere okno této skutečné třídy z testovací množiny, `--timesteps` navíc
vypíše vývoj predikce a `--stride 16` vypíše každý šestnáctý prefix. Výstupní obrázky se
uloží do `/tmp/sfc-defense-demo/`.

### Ukázkový skutečný terminálový výstup

```text
[explain] har_causal_transformer.pt
[explain] test window #31, true class SITTING
==============================================================================
STEP-BY-STEP FORWARD PASS  (one real test window)
==============================================================================
model: mask=causal  norm=pre  depth=2  heads=4

[1] INPUT                      (1, T=128, C=9)
    first timestep, all 9 channels: [-0.006, +0.850, -0.000, -0.087, -0.249, +0.723, +0.474, -0.236, +0.148]

[2] TOKEN EMBEDDING            (1, 128, D)
    timestep 0 after Linear(9 -> D): [-0.020, -0.375, +0.217, -0.179, +0.140, +0.190, ...]
    positional vector added        : [+0.000, +1.000, +0.000, +1.000, +0.000, +1.000, ...]

[3] ATTENTION (layer 1)
    Q, K, V per head: q(1, 4, 128, 16) k(1, 4, 128, 16) v(1, 4, 128, 16)
    q for head 1 (CLI index 0), timestep 0: [+0.359, -0.292, -1.776, -0.402, +0.392, +0.171, ...]
    softmax row of the LAST query (head 1) sums to 1.000000
      top-5 attended keys: t=25 (0.028), t=24 (0.023), t=26 (0.023), t=27 (0.018), t=33 (0.017)
      a middle query (t=63) can see 64 of 128 keys, the other 64 weights are exactly 0 (masked future)
    weights reproduce the module's own attention: True
    head output -> W_O -> (1, 128, 64), residual added -> (1, 128, 64)

[4] FEED-FORWARD (position-wise MLP)
    hidden layer shape: (1, 128, 128)
    timestep 0 hidden:  [+1.179, -0.387, -1.030, -0.476, +0.852, +0.477, ...]
    after residual     : (1, 128, 64)

[5] READOUT
    last position (causal mask)
    pooled vector: [+1.494, +0.514, +1.444, -1.351, -0.940, +0.733, ...]

[6] CLASSIFIER
    #1 STANDING           p = 0.7009
    #2 SITTING            p = 0.2977
    #3 LAYING              p = 0.0008
    predicted: STANDING   true: SITTING
    logits: [-2.020, -3.764, -3.369, +4.669, +5.525, -1.242]

[explain] wrote /tmp/sfc-defense-demo/inspect_sitting.png (and .pdf)

[timesteps] classifying from every prefix, stride 16

   t    time predicted          p(final)   top key
   1   0.02s SITTING               0.073         0   (lag 0)
  17   0.34s STANDING              0.523        16   (lag 0)
  33   0.66s STANDING              0.555        25   (lag 7)
  49   0.98s STANDING              0.703        41   (lag 7)
  65   1.30s STANDING              0.657        57   (lag 7)
  81   1.62s STANDING              0.719        76   (lag 4)
  97   1.94s STANDING              0.673        76   (lag 20)
 113   2.26s STANDING              0.730        98   (lag 14)
 128   2.56s STANDING              0.701        98   (lag 29)
[explain] wrote /tmp/sfc-defense-demo/inspect_sitting_timesteps.png
```

### Jak výstup vysvětlit

- Model je kauzální, má pre-LayerNorm, dva bloky a čtyři hlavy. V ukázce je batch `B=1`,
  zatímco popisný příkaz `src/attention.py` výše používá `B=32`.
- Vstup `(1,128,9)` je jedno okno. Devět čísel prvního kroku je v pořadí
  body-acc x/y/z, body-gyro x/y/z, total-acc x/y/z. Jde již o standardizované hodnoty,
  nikoli přímo o původní jednotky senzoru.
- Projekce `Linear(9 -> D)` vytváří 64 čísel pro každý časový krok. Positional vector se
  přičte, aby reprezentace nesla pořadí.
- `q`, `k`, `v` mají tvar `(1,4,128,16)`: jedno okno, čtyři hlavy, 128 časů a 16 prvků
  na hlavu. `W_O` spojí hlavy zpět do 64 prvků pro každý čas.
- „Last query“ je poslední časový krok; jeho softmaxová řádka má v eval režimu součet 1.
  Pozice `t=63` vidí indexy 0 až 63, tedy 64 povolených klíčů; budoucích 64 je maskou
  nastaveno na nulovou attention.
- FFN rozšíří `D=64` na `d_ff=128` a zase zpět. Je position-wise: samo o sobě nemíchá
  informace mezi časovými kroky.
- Kauzální readout používá poslední časovou reprezentaci. Klasifikační vrstva vrátí šest
  logits; softmax z nich dává pravděpodobnosti tříd.
- Tento konkrétní příklad je **chybná klasifikace**: pravda je SITTING, predikce STANDING.
  To je užitečné pro ukázku, že demo není vybraný důkaz průměrného výkonu. Průměrná metrika
  se bere z tabulky výsledků, ne z jednoho okna.
- Sloupec `t` je počet vzorků použitých v prefixu; 50 Hz znamená 0,02 s na vzorek.
  `p(final)` je pravděpodobnost finální třídy (zde STANDING) i pro kratší prefixy, nikoli
  pravděpodobnost právě vypsané průběžné třídy.
- Čísla `top key` jsou indexy časových kroků s největší vahou attention, indexované od nuly.
  `lag` je rozdíl indexu dotazu a vybraného klíče. `top key` je pouze největší jednotlivá
  váha, samo o sobě nedokazuje, že daný krok je obecně důležitý.
- Demo vytvoří obrázky průchodu a prefixové křivky. Pro hlavní závěry však ukažte
  [agregované výsledky](../results/results.md) a [graf prefixů](../results/fig_early_classification.pdf).

### Alternativa: kontrola attention a celý smoke test

Rychlý výpis rozměrů bez načítání dat:

```bash
.venv/bin/python src/attention.py
```

Ukázkový výstup:

```text
Shapes for one encoder block
----------------------------
input x                (32, 128, 64)
Q, K, V per head       (32, 4, 128, 16)
similarity Q K^T       (32, 4, 128, 128)   <- the O(n^2) tensor: 8.4 MB in float32
attention weights      (32, 4, 128, 128)
head output            (32, 4, 128, 16)
after concat + W_O     (32, 128, 64)
FFN intermediate       (32, 128, 128)
----------------------------
Note: doubling n (128 -> 256) quadruples the attention tensors, not doubles them.
output shape: (2, 5, 8) | attention shape: (2, 2, 5, 5)
each attention row sums to 1: True
```

První část uvádí tvary pro projektovou konfiguraci; druhá je malý self-check s `B=2`,
`T=5`, `D=8`, dvěma hlavami. Poslední řádek potvrzuje, že každá softmaxová řádka má součet 1.

Kontrola modelových readoutů:

```bash
.venv/bin/python src/models.py
```

```text
transformer  params=  67718  output=(4, 6)  prefix32=(4, 6)
cnn          params=  54150  output=(4, 6)  prefix32=(4, 6)
gru          params=  54150  output=(4, 6)  prefix32=(4, 6)
causal       positions: (4, 2, 6)  prefix32: (4, 6)
```

`B=4` náhodná okna dávají šest logits každé, tedy `(4,6)`. Prefix délky 32 má stejný
výstupní tvar, protože stále jde o jednu predikci na okno. Kauzální `positions` vrací dvě
predikce pro každé okno (pozice 15 a 31), tedy `(4,2,6)`.

Celý připravený smoke test:

```bash
bash run_demo.sh
```

`run_demo.sh` spustí testy implementace, natrénuje tříepochový kauzální transformer na
20 % dat a vytvoří demonstrační obrázky. Je to kontrola, že pipeline funguje, **ne** běh,
ze kterého pocházejí výsledky v hlavní tabulce. Před obhajobou jej spusťte předem, protože
trénuje a může trvat několik minut.
