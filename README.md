# Прикладне ML · TrustScore AI (German Credit)

* **Лаба 1** — системний дизайн за CRISP-ML(Q), `DynamicPipelineBuilder`: звіт у [README_lab1.md](README_lab1.md), тег `lab1-v1.0`.
* **Лаба 2** — мультимодальна інженерія та відбір ознак (цей документ), тег `lab2-v1.0`.

---

# Лабораторна робота №2. Мультимодальна інженерія та відбір ознак

**Домен:** Fintech (TrustScore AI) · **захищена ознака:** стать (`Sex`) · **схема `model_family`:** `additive` / `partitioning`

| Модальність | Джерело | Як використано |
|---|---|---|
| Таблиця | Statlog German Credit (UCI #144) — з Лаби 1 | основний набір, ціль `Risk` |
| Текст | CFPB Consumer Complaint Database (експорт з сайту, 17 562 скарги за 03.06.2025) | `complaint_text` → TF-IDF(500) → SVD(5) |
| Сигнал / платежі | Home Credit Default Risk, `installments_payments.csv` | ряд затримок платежу → librosa; таблиця платежів → DFS |

Корпуси не мають спільного ключа з German Credit (ТЗ п. 3), тому з'єднані **за позицією**: кожен корпус перемішано з `seed=42`, i-й елемент → i-й рядок German Credit; кожен текст і кожен клієнт Home Credit використано рівно один раз.

## Запуск

```bash
py -m pip install featuretools mlxtend librosa statsmodels scikit-image matplotlib
py data/prepare_data.py          # Лаба 1: German Credit
py data/prepare_lab2.py          # CFPB (data/raw/cfpb_complaints.csv — експорт із сайту) + 1000 клієнтів Home Credit
py -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_multimodal_leakage.ipynb
py run_verification.py           # протокол Лаби 1 + перевірка захищених ознак після DFS
py make_report_lab2.py           # вписує результати в README, фіксує версії в requirements.txt
```

## Структура (нове в Лабі 2)

```
src/features.py      Крок 1: CyclicalEncoder, часові лаги/ковзні, RatioInteractions, CrossCategory,
                     OOFWoEEncoder; register_steps(); ExtendedPipelineBuilder (підклас Лаби 1)
src/extraction.py    Крок 2: TextExtractor (TF-IDF→SVD), SignalExtractor (librosa)
src/autofe.py        Крок 3: EntitySet + DFS (Featuretools)
src/selection.py     Крок 5: базова статистика (corr, describe, VIF), Filter, Hybrid (mlxtend SFS),
                     Embedded (L1), Tree (permutation), RFE, AIC
src/experiments.py   збирання простору ознак, Експерименти 1–3, DPR/EOR
config/config_{lr,rf}_lab2.yaml   розширені конфігурації (відрізняються одним рядком)
data/prepare_lab2.py              завантаження й з'єднання модальностей
notebooks/02_multimodal_leakage.ipynb   усі експерименти; Експеримент 4 — явно, з рядком витоку
reports/figures/                  графіки
```

**Клас `DynamicPipelineBuilder` з Лаби 1 не змінено.** Нові кроки додано в його `STEP_REGISTRY` функцією `register_steps()` і вмикаються лише через YAML. `ExtendedPipelineBuilder` — підклас, що розгортає шаблони `re:^dfs__`, `re:^signal_` у реальні назви колонок після DFS і **повторно** запускає `validate_config` (CACE).

### Виправлення за зауваженнями до Лаби 1 (діють і в Лабі 2)

* **Індикатор пропуску** (п. 3.4.6) створюється для **всіх** колонок групи, якщо політика групи його передбачає, а не лише для колонок, де правило його вимагає. Пропуск, що вперше з'явився в тесті, не губиться; розмірність визначається конфігурацією, а не даними.
* **`Job`** перенесено до порядкових ознак з порядком `unemployed_unskilled_nonres < unskilled_res < skilled < highly_qualified`.
* **`Installment_rate`** (шкала 1–4) винесено в групу `numeric_discrete` з власною політикою: мода шкали + індикатор, а не 0, що поза шкалою. Клас дозволяє групі мати власну секцію `imputation_policy` (інакше береться секція за префіксом).
* У похідних групах (`numeric_interactions`, `numeric_signal`, `numeric_dfs`) — власні політики без індикаторів: індикатори базових ознак уже є в `numeric_continuous`, а пропуски сигналу й DFS мають один спільний механізм (клієнт без платежів), який кодує `dfs__COUNT_payments`; ~130 ідентичних індикаторів дали б лише мультиколінеарність.
* **Таблиця метаданих Лаби 1** — обґрунтування окремо для кожної ознаки (`make_report.py`, `README_lab1.md`).
* **featuretools/woodwork несумісні з pandas 3** — середовище зафіксовано на pandas 2.3.3 (`requirements.txt`).

---

## Крок 1. Ручні ознаки й обґрунтування вибору методу

| Категорія | Обраний метод | Чому саме він для German Credit / родини моделі |
|---|---|---|
| **А. Часові** | `CyclicalEncoder` (sin/cos місяця платежу, період 12) + лаг-1 і ковзне середнє (вікно 3) затримки платежу в межах клієнта | У таблиці German Credit часової колонки немає; часовий вимір є в історії платежів (повторні спостереження по клієнту). Циклічне кодування — щоб грудень був поруч із січнем; лаги/ковзні вікна — щоб відобразити інерцію поведінки (`shift(1)` — лише минуле, без заглядання вперед). |
| **Б. Взаємодії / трансформації** | `RatioInteractions`: Credit_amount/Duration (місячне навантаження), Credit_amount/Age, Duration/Age; для `additive` далі `yeo_johnson` | Ризик визначає не сума і не строк окремо, а навантаження на місяць. Адитивна модель не будує відношень сама — їх треба подати явно; Yeo-Johnson (на відміну від Box-Cox) працює з нулями й від'ємними значеннями DFS-ознак. Для `partitioning` відношення дає дереву новий напрям розбиття, а стабілізація дисперсії не потрібна. Ділення на 0 → NaN → 0 (не ±inf). |
| **В. Висока кардинальність** | `CrossCategory` (Purpose × Credit_history × Job × Housing × Saving_accounts × Employment — «профіль заявки») → `OOFWoEEncoder` (out-of-fold WoE, 5 фолдів, + m-estimate, m = 10); також замінює `woe` Лаби 1 для номінальних ознак | Профіль має сотні рівнів на 1000 рядків — наївний WoE Лаби 1 рахував ваги на всьому train і запам'ятовував шум рідкісних рівнів. OOF: рядок кодується вагами з **інших** фолдів, тож модель не бачить власну мітку через ознаку; m-estimate стягує рідкісний рівень до 0. WoE підходить обом родинам: адитивній дає число з інтерпретованим внеском у суму, розбиваючій — одну впорядковану ознаку замість сотень one-hot колонок. |

## Крок 2. Мультимодальна екстракція

* **Текст скарги.** Експорт CFPB з сайту не містив поля наративу, тому `complaint_text` складено з текстових полів скарги: Product. Sub-product. Issue. Sub-issue. Company public response (у середньому ≈ 30 слів). Це справжній текст CFPB, але стандартизований (вибраний споживачем із переліку), тому інформативність блоку обмежена.
* **TextExtractor** — `TfidfVectorizer(max_features=500, stop_words="english")` → `TruncatedSVD(n_components=5)`. Залежить від даних (словник, IDF, базис SVD), тому стоїть **усередині** ColumnTransformer і вчиться лише на train. Порожній текст → нульовий вектор.
* **SignalExtractor** — ряд `DELAY = DAYS_ENTRY_PAYMENT − DAYS_INSTALMENT` клієнта (хронологічно) як 1-D сигнал: `librosa.feature.zero_crossing_rate`, `spectral_centroid`, `mfcc(n_mfcc=13)` (n_fft = 32, hop = 8, n_mels = 20 — ряди короткі), середнє по кадрах → 15 ознак. Безстановий (кожен ряд окремо). Порожній / закороткий ряд → NaN → імпутер.
* Обробка порожніх входів: <!--EMPTY-->порожніх текстів скарг — **0** з 1000; клієнтів без платежів / з закоротким рядом (сигнал = NaN) — **0**; платежів із неможливим PAY_RATIO (ділення на 0) — **14**<!--/EMPTY-->.

**Перевірка інформативності** (AIC логістичної регресії на train; ΔAIC < 0 — блок інформативний з урахуванням штрафу за кількість параметрів):
<!--AIC-->
| блок                 |   AIC |   ΔAIC до бази |   к-сть ознак |
|:---------------------|------:|---------------:|--------------:|
| база (Крок 1)        | 782.0 |            0.0 |            22 |
| + текст (TF-IDF/SVD) | 785.1 |            3.1 |            27 |
| + сигнал (librosa)   | 791.2 |            9.2 |            37 |
| + DFS                | 863.9 |           82.0 |           133 |
<!--/AIC-->

## Крок 3. AutoFE (Featuretools DFS)

`EntitySet`: `clients` (Duration, Credit_amount, Age) 1→N `payments` (AMT_INSTALMENT, AMT_PAYMENT, DELAY, PAY_RATIO, month_sin/cos, DELAY_lag1, DELAY_roll3). `ft.dfs(max_depth=2, agg_primitives=[mean, max, count], trans_primitives=[log, divide_numeric])`; `divide_numeric` обмежено таблицею платежів (`primitive_options` у YAML), щоб вибух розмірності лишався керованим.

<!--COUNTS-->
| етап                    |   ознак |
|:------------------------|--------:|
| Лаба 1 (таблиця)        |      11 |
| + сигнал (librosa)      |      26 |
| DFS вхід                |      11 |
| DFS вихід               |     113 |
| Увесь простір після DFS |     140 |
<!--/COUNTS-->

![Кількість ознак до і після DFS](reports/figures/features_before_after_dfs.png)

**Повторна перевірка захищених ознак після DFS.** `run_verification.py` (`test_protected_excluded_expanded`) і ноутбук будують конвеєр на розгорнутому просторі — захищених ознак у ньому немає. Додатково перевірено проксі:
<!--PROTECTED-->
Похідних від `Sex` / `personal_status_sex` за назвою: **0**. Максимальна |r| синтезованої ознаки зі статтю: **0.218**. Топ-5: `dfs__NATURAL_LOGARITHM_MEAN_payments_DELAY_roll3` (0.218), `dfs__NATURAL_LOGARITHM_MEAN_payments_DELAY_lag1` (0.202), `dfs__NATURAL_LOGARITHM_Age` (0.176), `dfs__MEAN_payments_AMT_PAYMENT___DELAY` (0.151), `dfs__MEAN_payments_AMT_INSTALMENT___DELAY` (0.149)
<!--/PROTECTED-->
Стать до EntitySet не передається, тому DFS не може агрегувати по ній; зв'язок синтезованих ознак зі статтю слабкий, проте контролюватиметься DPR/EOR у Лабі 3.

## Крок 4. Експерименти (LogisticRegression(max_iter=1000), RandomForest(200), спліт 70/30, ROC-AUC)

<!--EXPERIMENTS-->
| Експеримент           |   ROC-AUC LR |   ROC-AUC RF |
|:----------------------|-------------:|-------------:|
| 0. Non-ML Heuristic   |        0.674 |        0.674 |
| 1. Baseline           |        0.747 |        0.784 |
| 2. Manual FE          |        0.738 |        0.786 |
| 3. Extracted + AutoFE |        0.685 |        0.714 |
| 4. Leaky Pipeline     |        0.941 |        0.951 |
<!--/EXPERIMENTS-->

Рядок 0 — правило Лаби 1 на тій самій тестовій частині (бінарний прогноз, тому ROC-AUC = (TPR + TNR)/2); на всьому наборі — <!--AUC0FULL-->0.638<!--/AUC0FULL-->.

<!--CONCLUSIONS-->
* **LR:** Baseline 0.747 > евристики 0.674 — обґрунтування ML за REFORMS 1c підтверджено; ручні ознаки дають -0.009; збагачений простір із чесним відбором — -0.062 до Baseline; конвеєр із витоком — 0.941 (на +0.256 вище за чесний Експ. 3).
* **RF:** Baseline 0.784 > евристики 0.674 — обґрунтування ML за REFORMS 1c підтверджено; ручні ознаки дають +0.002; збагачений простір із чесним відбором — -0.070 до Baseline; конвеєр із витоком — 0.951 (на +0.237 вище за чесний Експ. 3).
<!--/CONCLUSIONS-->

![ROC-AUC експериментів](reports/figures/experiments_roc_auc.png)

### Експеримент 4 — де і що протекло

Ноутбук, розділ «Експеримент 4», два рядки:

```python
prep4.fit(X_all, y_all)     # <<< ВИТІК 1: WoE, TF-IDF/SVD, медіани, μ/σ — на ВСІХ рядках
...
sel4.fit(Z_all, y_all)      # <<< ВИТІК 2: SelectKBest + SFS обирають ознаки за мітками тесту
```

Той самий конвеєр і ті самі конфігурації, що в Експерименті 3, але препроцесинг і відбір навчено на всіх 1000 рядках, а розбиття на train/test (ті самі індекси) зроблено **після** них. Що саме протекло з тестових рядків у навчальні:

1. **WoE профілю заявки та номінальних ознак.** Після `fit` + `transform` (а не OOF-`fit_transform`) кожен рядок, включно з тестовим, кодується in-sample вагами: WoE(c) = logit((pos_c + m·p)/(n_c + m)) − logit(p), де pos_c містить **мітку самого тестового рядка**. Для рівня, що зустрічається 1–2 рази, знак WoE майже однозначно визначає мітку → ознака стає закодованою ціллю.
2. **Параметри TF-IDF/SVD:** IDF = log((1+N)/(1+df_t)) + 1 і базис SVD пораховані з урахуванням тестових текстів.
3. **Відбір ознак:** F-статистики SelectKBest і ROC-AUC у SFS обчислено з мітками тестових рядків → обрано ознаки, що найкраще пояснюють саме тест.
4. Медіани/частки пропусків адаптивного імпутера, μ/σ StandardScaler, λ Yeo-Johnson — з усіх рядків.

Виправлення (герметизація через `imblearn.pipeline` і nested CV) — Лаба 3.

### DPR / EOR за статтю (female — непривілейована група; позитивне рішення = схвалення)

<!--FAIRNESS-->
| модель   | експеримент   |   DPR |   EOR |   approve_female |   approve_male |
|:---------|:--------------|------:|------:|-----------------:|---------------:|
| LR       | 1. Baseline   | 0.940 | 0.979 |            0.822 |          0.874 |
| LR       | 4. Leaky      | 0.939 | 0.982 |            0.713 |          0.759 |
| RF       | 1. Baseline   | 0.956 | 0.956 |            0.822 |          0.859 |
| RF       | 4. Leaky      | 0.904 | 0.987 |            0.663 |          0.734 |
<!--/FAIRNESS-->

> **Застереження.** Результат ненадійний: тестова частина мала (300 рядків, жінок ≈ 30 %), а Експеримент 4 містить витік — різниця між Експ. 1 і 4 показує, наскільки витік спотворює метрики справедливості, а не властивість моделі. Довірчий розрахунок — у Лабі 3 (nested CV).

## Крок 5. Базова статистика → відбір (лише train, упорядковано за вартістю)

Базова статистика (кореляційна матриця, `describe` + асиметрія, VIF) виконується **до** формальних методів. Для tree-based permutation importance train додатково поділено 75/25.

<!--SELECTION-->
* Простір після препроцесингу (train): **151** ознак; константних: 0; пар із |r| ≥ 0.9: 89.
* Filter (SelectKBest, f_classif): 151 → **30**.
* Hybrid (Filter → mlxtend SFS, forward): → **15**: `numeric_continuous__Duration`, `categorical_nominal__oofwoe_Purpose`, `categorical_nominal__oofwoe_Housing`, `categorical_nominal__oofwoe_Credit_history`, `categorical_ordinal__Checking_account`, `categorical_ordinal__Employment`, `numeric_interactions__Duration`, `text_complaint__text_svd0`, `numeric_signal__signal_mfcc6`, `numeric_signal__signal_mfcc9`, `numeric_dfs__dfs__MAX_payments_DELAY_roll3___AMT_PAYMENT`, `numeric_dfs__dfs__MAX_payments_DELAY_roll3___PAY_RATIO`, `numeric_dfs__dfs__MEAN_payments_AMT_INSTALMENT___DELAY_roll3`, `numeric_dfs__dfs__MEAN_payments_PAY_RATIO___DELAY_roll3`, `numeric_dfs__dfs__NATURAL_LOGARITHM_Duration`
* Embedded (L1-логістична): ненульових коефіцієнтів **22**.
* Tree-based (permutation importance, RF): топ-15: `categorical_ordinal__Checking_account`, `categorical_nominal__oofwoe_Credit_history`, `numeric_interactions__ratio_Duration_over_Age`, `numeric_interactions__ratio_Credit_amount_over_Duration`, `categorical_nominal__oofwoe_Purpose`, `numeric_dfs__dfs__NATURAL_LOGARITHM_MEAN_payments_AMT_PAYMENT`, `categorical_ordinal__Employment`, `numeric_continuous__Duration`, `numeric_dfs__dfs__MEAN_payments_month_sin`, `numeric_signal__signal_mfcc2`
* Бонус RFE: спільних із SFS — **3** з 15.
<!--/SELECTION-->

![Кореляції топ-20](reports/figures/corr_top20.png)

---

## REFORMS, Модулі 3, 4, 6

### Модуль 3. Якість даних

**3a. Джерела.** (1) *German Credit* — UCI #144, банк Південної Німеччини, 1973–1975 рр. (за документацією набору; реконструкція Grömping, 2019), мітки good/bad — фактичне повернення кредиту за даними банку. (2) *CFPB Consumer Complaint Database* — скарги споживачів США до Бюро фінансового захисту споживачів; CSV-експорт із сайту (API блокує автоматичні запити, HTTP 403), 17 562 скарги з датою надходження <!--CFPBDATES-->2025-06-03 – 2025-06-03<!--/CFPBDATES-->, з них випадково (seed 42) відібрано 1000. Експорт не містив поля наративу, тому текст складено з полів Product / Sub-product / Issue / Sub-issue / Company public response; міток ризику немає. (3) *Home Credit Default Risk* — Kaggle (2018), історія платежів клієнтів Home Credit Group, `installments_payments.csv`; використано <!--NPAY-->47500<!--/NPAY--> платежів 1000 випадкових клієнтів (seed 42); власна ціль Home Credit не використовується. Навчальна й тестова вибірки — стратифікований спліт 70/30 того самого об'єднаного набору (random_state = 42), окремого оцінювального набору немає.

**3b. Вибіркова рамка.** German Credit — схвалені кредити одного банку (див. Лаба 1, 1a). CFPB — споживачі США, що самі подали скаргу (самовідбір, переважно кредитна звітність і стягнення боргів). Home Credit — клієнти міжнародного споживчого кредитора з обмеженою кредитною історією (переважно Східна Європа / Азія).

**3f. Пропуски за класом цільової змінної** (train; частка — з аудиторського сліду імпутера):
<!--MISSING-->
| ознака           |   bad |   good |   share_train (audit_) |
|:-----------------|------:|-------:|-----------------------:|
| Saving_accounts  | 0.076 |  0.051 |                  0.059 |
| Employment       | 0.200 |  0.200 |                  0.200 |
| Installment_rate | 0.471 |  0.439 |                  0.449 |
| Age              | 0.162 |  0.143 |                  0.149 |
<!--/MISSING-->
Приховані пропуски сирих джерел: див. Крок 2 (порожні тексти, порожні ряди, ділення на 0).

**3g. Репрезентативність.** Не забезпечена, і це головний результат пункту: три вибіркові рамки (німецький банк 1970-х; американські скаржники 2020-х; клієнти Home Credit) описують **різні** популяції, а з'єднання за позицією не створює реального зв'язку між текстом/платежами і заявником German Credit. Наукове твердження Лаби 1 (1a) стосується лише заявників German Credit; ознаки з паралельних корпусів слугують відпрацюванню екстракції і не можуть підтверджувати причинних висновків про цю популяцію. Відсутність приросту від цих блоків (Крок 2–3) очікувана саме з цієї причини.

### Модуль 4. Препроцесинг

**4b. Неможливі / зіпсовані спостереження.** DFS-ознак із пропусками: <!--DFSMISS-->61, середня частка пропусків 0.428<!--/DFSMISS--> (переважно `log` від від'ємних затримок). Ділення на 0 у `RatioInteractions` і `PAY_RATIO` → NaN, далі 0 або імпутер (без ±inf); ±inf після DFS → NaN → імпутер; `log` від'ємних DFS-значень → NaN → імпутер; порожній текст → нульовий SVD-вектор; порожній або коротший за 3 точки ряд платежів → NaN-вектор → імпутер (з індикатором). Рядки не видаляються (4a не застосовується: усі 1000 спостережень збережено).

**4c. Усі трансформації від сирих даних до моделі** (З = залежить від даних, має `fit` зі станом; Н = не залежить):

| № | Трансформація | З/Н |
|---|---|---|
| 1 | Розкодування A-кодів, виведення `Sex`, MCAR-інжектування (Лаба 1) | Н |
| 2 | З'єднання модальностей за позицією | Н |
| 3 | Часові ознаки платежів (sin/cos, лаг, ковзне) | Н |
| 4 | SignalExtractor (librosa) | Н |
| 5 | DFS (агрегати й трансформації в межах клієнта) | Н |
| 6 | AdaptiveImputer (частка пропусків, медіана/мода) | З |
| 7 | log1p | Н |
| 8 | Winsorizer (перцентилі) | З |
| 9 | StandardScaler, Yeo-Johnson (μ, σ, λ) | З |
| 10 | OrdinalEncoder / OneHotEncoder (перелік рівнів) | З |
| 11 | RatioInteractions, CrossCategory | Н |
| 12 | OOFWoEEncoder (ваги WoE) | З |
| 13 | TextExtractor (словник, IDF, SVD) | З |
| 14 | SelectKBest (F-статистики), SFS (вибір за ROC-AUC) — Експ. 3 | З |

### Модуль 6. Витік даних

**6a.** Експерименти 1–3: розбиття виконується до будь-якого `fit`; усі «З»-кроки (6, 8–10, 12–14) — усередині одного `sklearn.Pipeline`, що навчається `pipe.fit(X_tr, y_tr)`; «Н»-кроки (1–5, 7, 11) обробляють кожне спостереження окремо й не використовують статистик інших рядків, тому можуть стояти до розбиття. Експеримент 4: ті самі «З»-кроки 6, 8–10, 12–14 навчено на всьому наборі (`leaky.fit(X_all, y_all)`) до розбиття — механізм описано вище.

**6b.** Кожен текст CFPB і кожен клієнт Home Credit приєднано рівно до одного рядка German Credit (вибірка без повторів), тож одне джерело не може потрапити у два спостереження й опинитися одночасно в train і test. Дублікати всередині German Credit не перевірялися як окремий крок: набір не містить ідентифікаторів заявників.

**6c. Легітимність груп ознак.** (1) Табличні ознаки Лаби 1 — відомі на момент подання заявки. (2) Ручні ознаки — функції тих самих полів. (3) Текст і платежі — з паралельних корпусів; витоку цілі German Credit не несуть (з'єднання за позицією, а не за міткою), але й не є реальною інформацією про заявника — легітимні лише як навчальна демонстрація. (4) DFS — агрегати платежів; ціль Home Credit не використовується. (5) Захищені `Sex`, `personal_status_sex` виключені архітектурно (перевірено після DFS). Фінальний перелік після відбору — Крок 5.

**Не заповнюються:** 3c, 3d — без змін з Лаби 1; 3e — 1000 спостережень, мультимодальний блок рядків не скоротив; 4a — виключень немає (див. 4b).
