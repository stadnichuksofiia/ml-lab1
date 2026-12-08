"""Генерує notebooks/01_quality_gate.ipynb (без залежності від nbformat)."""
import json
from pathlib import Path

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.strip("\n")})


md("""
# Лабораторна робота №1 — Quality Gate 1
**TrustScore AI · Statlog German Credit**

1. Розвідувальний аналіз (для рішень; у конфігурацію не вноситься)
2. Non-ML евристичний бейзлайн: Accuracy / Recall / Precision
3. Захищена ознака та аналіз проксі
4. Вхідні ворота якості: спрацювання `validate_config` на зіпсованій конфігурації
5. Протокол верифікації
6. Аудиторський слід адаптивного імпутера (fit лише на train) і таблиця метаданих

> Жоден класифікатор у цьому ноутбуці не навчається.
""")

code("""
import sys, os, tempfile
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, yaml
from src.dynamic_pipeline_builder import DynamicPipelineBuilder, validate_config
from src.quality_gate import HEURISTIC_TEXT, heuristic_rule, baseline_metrics, split, metadata_table

if not Path("data/german_credit.csv").exists():
    import runpy; runpy.run_path("data/prepare_data.py", run_name="__main__")

clean = pd.read_csv("data/german_credit_clean.csv")   # оригінал без пропусків
df = pd.read_csv("data/german_credit.csv")            # зі штучними MCAR-пропусками
print(clean.shape, df.shape)
""")

md("## 1. Розвідувальний аналіз")
code("""
display(clean.head())
print(clean.dtypes.value_counts())
print("\\nЦільова змінна:"); print(clean["Risk"].value_counts(normalize=True).round(3))
""")
code("""
print("Числові ознаки:"); display(clean.describe().T.round(2))
print("Асиметрія (skew):"); print(clean.select_dtypes("number").skew().round(2))
""")
code("""
print("Частки пропусків після MCAR-інжектування (весь набір — лише довідково,"
      " у конфігурацію НЕ вносяться):")
print(df.isna().mean()[lambda s: s > 0].round(3))
""")
code("""
print("Захищена ознака: розкодування personal_status_sex → Sex")
display(pd.crosstab(clean["personal_status_sex"], clean["Sex"]))
print("Частка Bad за статтю:")
print(clean.groupby("Sex")["Risk"].apply(lambda s: (s == "bad").mean()).round(3))
""")

md("## 2. Non-ML Heuristic Benchmark")
code("""
print("Правило:", HEURISTIC_TEXT)
m = baseline_metrics(clean)
for k, v in m.items():
    print(f"{k:>14}: {v:.3f}")
""")
code("""
from sklearn.metrics import confusion_matrix
y_true = (clean["Risk"] == "bad").astype(int)
print(pd.DataFrame(confusion_matrix(y_true, heuristic_rule(clean)),
                   index=["true Good", "true Bad"], columns=["pred Good", "pred Bad"]))
""")

md("## 3. Проксі-ознаки статі (V Крамера, без навчання)")
code("""
def cramers_v(a, b):
    t = pd.crosstab(a, b).to_numpy().astype(float)
    n = t.sum(); exp = t.sum(1, keepdims=True) @ t.sum(0, keepdims=True) / n
    chi2 = ((t - exp) ** 2 / exp).sum()
    return np.sqrt(chi2 / (n * (min(t.shape) - 1)))

age_bins = pd.cut(clean["Age"], [0, 25, 35, 50, 100])
cands = {"Age (бакети)": age_bins, "Job": clean["Job"], "Housing": clean["Housing"],
         "Purpose": clean["Purpose"], "Employment": clean["Employment"],
         "Foreign_worker": clean["Foreign_worker"], "Telephone": clean["Telephone"]}
print(pd.Series({k: cramers_v(v, clean["Sex"]) for k, v in cands.items()})
        .sort_values(ascending=False).round(3))
""")

md("## 4. Вхідні ворота якості: зіпсована конфігурація")
code("""
cfg = yaml.safe_load(open("config/config_lr.yaml", encoding="utf-8"))
cfg["features"]["categorical_nominal"].append("Sex")      # навмисна помилка
broken = Path(tempfile.gettempdir()) / "config_broken.yaml"
yaml.safe_dump(cfg, open(broken, "w", encoding="utf-8"), allow_unicode=True)

try:
    DynamicPipelineBuilder(str(broken))
    print("ПОМИЛКА: ворота не спрацювали")
except ValueError as e:
    print("Ворота якості спрацювали, конвеєр НЕ зібрано:")
    print("  ValueError:", e)
""")

md("## 5. Протокол верифікації")
code("""
import run_verification as rv
for path in ("config/config_lr.yaml", "config/config_rf.yaml"):
    rv.test_idempotent(path); rv.test_protected_excluded(path)
    print(f"{path}: перевірки пройдено")
""")
code("""
import difflib
a = open("config/config_lr.yaml", encoding="utf-8").readlines()
b = open("config/config_rf.yaml", encoding="utf-8").readlines()
diff = [l for l in difflib.unified_diff(a, b, n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
print("Відмінні рядки конфігурацій:", len(diff) // 2); print("".join(diff))
""")
code("""
ct = DynamicPipelineBuilder("config/config_lr.yaml").build()
print(ct)   # ненавчений ColumnTransformer
""")

md("## 6. Аудиторський слід (fit лише на train-підвибірці)")
code("""
X_train, X_test, y_train, y_test = split(df)
print("train:", X_train.shape, " test:", X_test.shape)

for path in ("config/config_lr.yaml", "config/config_rf.yaml"):
    ct = DynamicPipelineBuilder(path).build()
    ct.fit(X_train, y_train)                   # статистики — лише з train
    Z_tr, Z_te = ct.transform(X_train), ct.transform(X_test)
    print(f"\\n{path}: train → {Z_tr.shape}, test → {Z_te.shape}, NaN у test: "
          f"{int(np.isnan(Z_te.astype(float)).sum())}")
    display(DynamicPipelineBuilder.collect_audit(ct))
""")
code("""
# transform нічого не переобчислює: тест повністю без Duration -> ті ж правила й розмірність
X_bad = X_test.copy(); X_bad["Duration"] = np.nan
print(ct.transform(X_bad).shape, "— розмірність збережено, правило для Duration не змінилось:",
      ct.named_transformers_["numeric_continuous"].named_steps["impute"].audit_["Duration"])
""")

md("## Таблиця метаданих (п. 5.3)")
code("""
table = metadata_table("config/config_lr.yaml", "config/config_rf.yaml", X_train, y_train)
display(table)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                  "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).with_name("01_quality_gate.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
