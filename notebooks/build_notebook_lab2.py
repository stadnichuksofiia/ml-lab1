"""Генерує notebooks/02_multimodal_leakage.ipynb."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


md("""
# Лабораторна робота №2 — Мультимодальна інженерія та відбір ознак
**TrustScore AI · German Credit + CFPB (текст) + Home Credit installments (сигнал / платежі)**

Порядок: нульовий рядок → протокол Лаби 1 → збагачення (Крок 1–3) → перевірка захищених ознак →
Експерименти 1–3 (чесні) → **Експеримент 4 (навмисний витік)** → DPR/EOR → відбір ознак (Крок 5).
""")

code("""
import sys, os, json, warnings
os.environ["PYTHONWARNINGS"] = "ignore"   # також для паралельних процесів SFS
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import src.features  # реєструє нові кроки в STEP_REGISTRY Лаби 1
from src.features import ExtendedPipelineBuilder
from src.dynamic_pipeline_builder import DynamicPipelineBuilder
from src.quality_gate import heuristic_rule
from src.experiments import (load_cfg, build_feature_table, split, models, selection_steps,
                             fairness, run_honest, TARGET)
from src import selection as sel

CFG_LR, CFG_RF = "config/config_lr_lab2.yaml", "config/config_rf_lab2.yaml"
LAB1 = {"LR": "config/config_lr.yaml", "RF": "config/config_rf.yaml"}
LAB2 = {"LR": CFG_LR, "RF": CFG_RF}
cfg = load_cfg(CFG_LR)
FIG = Path("reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
RESULTS = {}

clients = pd.read_csv("data/processed/clients.csv")
payments = pd.read_csv("data/processed/payments.csv")
print("clients", clients.shape, "| payments", payments.shape)
""")

md("## 0. Нульовий рядок — евристика Лаби 1 і протокол верифікації")
code("""
clean = pd.read_csv("data/german_credit_clean.csv")
y_clean = (clean["Risk"] == "bad").astype(int)
auc0_full = roc_auc_score(y_clean, heuristic_rule(clean))
print(f"Експеримент 0 (евристика), ROC-AUC на всьому наборі: {auc0_full:.3f}")

import run_verification as rv
for p in ("config/config_lr.yaml", "config/config_rf.yaml", CFG_LR, CFG_RF):
    rv.test_idempotent(p); rv.test_protected_excluded(p); print(p, ": перевірки пройдено")
""")

md("## Кроки 1–3. Часові ознаки, сигнал (librosa), DFS (Featuretools)")
code("""
full, dfs_counts, extract_audit = build_feature_table(clients, payments, cfg)
signal_cols = [c for c in full.columns if c.startswith("signal_")]
dfs_cols = [c for c in full.columns if c.startswith("dfs__")]
print(dfs_counts); print(extract_audit)
print(f"ознак сигналу: {len(signal_cols)}, ознак DFS: {len(dfs_cols)}")
full.to_csv("data/processed/features_full.csv", index=False)
""")
code("""
n_tab = len(DynamicPipelineBuilder("config/config_lr.yaml").config["features"]["numeric_continuous"]) \\
      + sum(len(v) for k, v in DynamicPipelineBuilder("config/config_lr.yaml").config["features"].items()
            if k != "numeric_continuous")
counts = {"Лаба 1\\n(таблиця)": n_tab,
          "+ сигнал\\n(librosa)": n_tab + len(signal_cols),
          "DFS вхід": dfs_counts["DFS: вхід (клієнти + платежі)"],
          "DFS вихід": dfs_counts["DFS: вихід (нові ознаки)"],
          "Увесь простір\\nпісля DFS": n_tab + len(signal_cols) + len(dfs_cols) + 1}
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(list(counts), list(counts.values()), color=["#9aa5b1"] * 3 + ["#d1495b", "#00798c"])
ax.bar_label(bars); ax.set_ylabel("Кількість ознак"); ax.set_title("Вибух розмірності: до і після DFS")
plt.tight_layout(); plt.savefig(FIG / "features_before_after_dfs.png", dpi=150); plt.show()
RESULTS["feature_counts"] = counts
""")

md("## Повторна перевірка захищених ознак після DFS (CACE)")
code("""
all_cols = [c for c in full.columns if c != TARGET]
for path in (CFG_LR, CFG_RF):
    b = ExtendedPipelineBuilder(path, all_cols)           # validate_config повторно — на розгорнутих ознаках
    used = {c for _, _, cols in b.build().transformers for c in cols}
    leaked = used & set(b.config["protected_attributes"])
    assert not leaked, leaked
    print(f"{path}: ознак у конвеєрі {len(used)}, захищених серед них: {len(leaked)}")

protected = cfg["protected_attributes"]
by_name = [c for c in dfs_cols + signal_cols if any(p.lower() in c.lower() for p in protected)]
sex = (full["Sex"] == "female").astype(float)
proxy = full[dfs_cols + signal_cols].apply(lambda c: abs(c.corr(sex))).sort_values(ascending=False)
print("Похідні від захищених ознак за назвою:", by_name or "немає")
print("Найсильніший зв'язок синтезованих ознак зі статтю (|r|):"); print(proxy.head(10).round(3))
RESULTS["protected_after_dfs"] = {"by_name": by_name, "max_abs_corr_with_sex": float(proxy.max()),
                                  "top_proxy": proxy.head(5).round(3).to_dict()}
""")

md("## Спліт 70/30 (stratify, random_state=42) — усі залежні кроки далі вчаться лише на train")
code("""
X_tr, X_te, y_tr, y_te = split(full, cfg)
print(X_tr.shape, X_te.shape, f"частка Bad у train: {y_tr.mean():.3f}")
auc0_test = roc_auc_score(y_te, heuristic_rule(X_te))
""")

md("## Експеримент 1 — Baseline (конфігурації Лаби 1)")
code("""
auc1, fit1 = run_honest(X_tr, X_te, y_tr, y_te, LAB1, None, cfg, with_selection=False, lab1=True)
print(auc1)
""")

md("## Експеримент 2 — + ручні ознаки (Крок 1)")
code("""
manual_cols = [c for c in clients.columns if c not in ("complaint_text", TARGET)]
auc2, fit2 = run_honest(X_tr, X_te, y_tr, y_te, LAB2, manual_cols, cfg, with_selection=False)
print(auc2)
woe = fit2["LR"].named_steps["prep"].named_transformers_["categorical_highcard"].named_steps["oof_woe"]
print("Рівнів у профілі заявки (кардинальність):", woe.n_levels_)
""")

md("## Перевірка інформативності блоків (AIC на train, менше = краще)")
code("""
base_ct = ExtendedPipelineBuilder(CFG_LR, manual_cols).build()
Z_base = base_ct.fit_transform(X_tr, y_tr)
from src.extraction import TextExtractor
te = TextExtractor(**cfg["transform_policy"]["additive"]["text_complaint"][0]["text_tfidf_svd"])
Z_text = te.fit_transform(X_tr[["complaint_text"]])
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
def num_block(cols):
    return StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_tr[cols]))
blocks = {"база (Крок 1)": Z_base,
          "+ текст (TF-IDF/SVD)": np.hstack([Z_base, Z_text]),
          "+ сигнал (librosa)": np.hstack([Z_base, num_block(signal_cols)]),
          "+ DFS": np.hstack([Z_base, num_block(dfs_cols)])}
aic = pd.Series({k: sel.aic_logit(v, y_tr) for k, v in blocks.items()})
aic_df = pd.DataFrame({"AIC": aic.round(1), "ΔAIC до бази": (aic - aic.iloc[0]).round(1),
                       "к-сть ознак": {k: v.shape[1] for k, v in blocks.items()}})
print(aic_df); print("Порожніх текстів у train:", te.n_empty_fit_)
RESULTS["aic"] = aic_df.reset_index(names="блок").to_dict("records")
""")

md("## Експеримент 3 — повний простір + чесний відбір (SelectKBest → SFS) усередині Pipeline")
code("""
auc3, fit3 = run_honest(X_tr, X_te, y_tr, y_te, LAB2, all_cols, cfg, with_selection=True)
print(auc3)
""")

md("""
## Експеримент 4 — НАВМИСНИЙ ВИТІК
TF-IDF/SVD, WoE-кодування і відбір ознак (SelectKBest + SFS) навчаються на **всіх 1000 рядках**,
включно з тими, що потім стануть тестовими. Лише після цього дані розбиваються на train/test.
""")
code("""
X_all = full.drop(columns=[TARGET]); y_all = (full[TARGET] == "bad").astype(int)
idx_tr, idx_te = X_tr.index.to_numpy(), X_te.index.to_numpy()   # той самий спліт, що й в Експ. 1–3
auc4, fair_pred4 = {}, {}
for name, model in models(cfg["experiments"]["random_state"]).items():
    prep4 = ExtendedPipelineBuilder(LAB2[name], all_cols).build()
    prep4.fit(X_all, y_all)                    # <<< ВИТІК 1: WoE, TF-IDF/SVD, медіани, μ/σ — на ВСІХ рядках
    Z_all = prep4.transform(X_all)             #     in-sample: WoE кожного рядка містить його власну мітку
    sel4 = Pipeline(selection_steps(cfg))
    sel4.fit(Z_all, y_all)                     # <<< ВИТІК 2: SelectKBest + SFS обирають ознаки за мітками тесту
    Z_all = sel4.transform(Z_all)
    Z_tr4, Z_te4 = Z_all[idx_tr], Z_all[idx_te]   # розбиття ПІСЛЯ препроцесингу і відбору
    model.fit(Z_tr4, y_all[idx_tr])
    p4 = model.predict_proba(Z_te4)[:, 1]
    auc4[name] = roc_auc_score(y_all[idx_te], p4); fair_pred4[name] = (p4 >= 0.5).astype(int)
print(auc4)
""")

md("## Таблиця експериментів і графік")
code("""
table = pd.DataFrame({
    "Експеримент": ["0. Non-ML Heuristic", "1. Baseline", "2. Manual FE",
                    "3. Extracted + AutoFE", "4. Leaky Pipeline"],
    "ROC-AUC LR": [auc0_test, auc1["LR"], auc2["LR"], auc3["LR"], auc4["LR"]],
    "ROC-AUC RF": [auc0_test, auc1["RF"], auc2["RF"], auc3["RF"], auc4["RF"]],
}).round(3)
print(table.to_string(index=False))
print(f"Евристика на всьому наборі (як у Лабі 1): {auc0_full:.3f}")
ax = table.set_index("Експеримент")[["ROC-AUC LR", "ROC-AUC RF"]].plot.bar(figsize=(9, 4), rot=15,
                                                                         color=["#00798c", "#edae49"])
ax.axhline(auc0_test, ls="--", c="grey", lw=1, label="евристика"); ax.set_ylim(0.4, 1.02)
ax.set_title("ROC-AUC: чесні експерименти vs конвеєр із витоком"); ax.legend(loc="upper left")
plt.tight_layout(); plt.savefig(FIG / "experiments_roc_auc.png", dpi=150); plt.show()
RESULTS["experiments"] = table.to_dict("records"); RESULTS["auc0_full"] = auc0_full
""")

md("## DPR / EOR за статтю — Експерименти 1 і 4 (ненадійно: Експ. 4 містить витік)")
code("""
fair = []
for name in ("LR", "RF"):
    p1 = (fit1[name].predict_proba(X_te)[:, 1] >= 0.5).astype(int)
    fair.append({"модель": name, "експеримент": "1. Baseline", **fairness(y_te, p1, X_te["Sex"])})
    fair.append({"модель": name, "експеримент": "4. Leaky", **fairness(y_te, fair_pred4[name], X_te["Sex"])})
fair = pd.DataFrame(fair).round(3); print(fair.to_string(index=False))
RESULTS["fairness"] = fair.to_dict("records")
""")

md("## Крок 5 — спершу базова статистика, потім Filter → Hybrid (SFS) → Embedded → Tree (лише train)")
code("""
X_a, X_b, y_a, y_b = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=42)
ct5 = ExtendedPipelineBuilder(CFG_LR, all_cols).build()
F_a = pd.DataFrame(ct5.fit_transform(X_a, y_a), columns=ct5.get_feature_names_out(), index=X_a.index)
F_b = pd.DataFrame(ct5.transform(X_b), columns=F_a.columns, index=X_b.index)
F_a = F_a.loc[:, F_a.std() > 0]; F_b = F_b[F_a.columns]
stats = sel.basic_stats(F_a, y_a)
print("Простір після препроцесингу:", F_a.shape)
print("Константні ознаки:", len(stats["constant"]))
print("Пари з |r| ≥ 0.9:", len(stats["high_corr_pairs"])); print(stats["high_corr_pairs"].head(10))
print("VIF (топ-30 за зв'язком із ціллю):"); print(stats["vif_top"].head(10).round(1))
fig, ax = plt.subplots(figsize=(7, 6))
top = stats["describe"]["corr_with_target"].abs().sort_values(ascending=False).index[:20]
im = ax.imshow(F_a[top].corr(), cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar(im)
ax.set_xticks(range(20)); ax.set_xticklabels(top, rotation=90, fontsize=6)
ax.set_yticks(range(20)); ax.set_yticklabels(top, fontsize=6); ax.set_title("Кореляції топ-20 ознак")
plt.tight_layout(); plt.savefig(FIG / "corr_top20.png", dpi=150); plt.show()
""")
code("""
s = cfg["selection"]
f_list = sel.filter_select(F_a, y_a, s["k_filter"])
h_list = sel.hybrid_select(F_a, y_a, s["k_filter"], s["k_sfs"])
e_coef = sel.embedded_select(F_a, y_a, s["l1_C"])
t_imp = sel.tree_select(F_a, y_a, F_b, y_b, top=s["k_sfs"])
r_list = sel.rfe_select(F_a, y_a, s["k_sfs"])
print(f"Filter: {F_a.shape[1]} -> {len(f_list)};  Hybrid SFS -> {len(h_list)};  "
      f"L1 ненульових: {len(e_coef)};  RF permutation топ-{len(t_imp)};  RFE -> {len(r_list)}")
summary = pd.DataFrame({"Hybrid (SFS)": pd.Series(h_list),
                        "Embedded (L1)": pd.Series(e_coef.index[:15]),
                        "Tree (permutation)": pd.Series(t_imp.index),
                        "RFE (бонус)": pd.Series(r_list)})
print(summary.to_string())
print("Спільні SFS ∩ RFE:", sorted(set(h_list) & set(r_list)))
RESULTS["selection"] = {"n_before": int(F_a.shape[1]), "n_filter": len(f_list), "sfs": h_list,
                        "l1": list(e_coef.index), "tree": list(t_imp.index), "rfe": r_list,
                        "n_high_corr_pairs": int(len(stats["high_corr_pairs"])),
                        "n_constant": int(len(stats["constant"]))}
""")

md("## Аудит пропусків за класом (REFORMS 3f) і збереження результатів")
code("""
prep = fit3["LR"].named_steps["prep"]
audit = DynamicPipelineBuilder.collect_audit(prep).drop_duplicates("feature")
miss_all = [c for c in X_tr.columns if X_tr[c].isna().any() and c in set(audit["feature"])]
miss_cols = [c for c in miss_all if not c.startswith("dfs__")]
dfs_miss = [c for c in miss_all if c.startswith("dfs__")]
print(f"DFS-ознак із пропусками: {len(dfs_miss)}; середня частка: "
      f"{X_tr[dfs_miss].isna().mean().mean():.3f}" if dfs_miss else "DFS без пропусків")
by_class = pd.DataFrame({c: X_tr.groupby(y_tr.map({0: "good", 1: "bad"}))[c].apply(lambda s: s.isna().mean())
                         for c in miss_cols}).T.round(3)
by_class["share_train (audit_)"] = audit.set_index("feature").loc[by_class.index, "missing_share"]
print(by_class)
RESULTS["missing_by_class"] = by_class.reset_index(names="ознака").to_dict("records")
RESULTS["dfs_missing"] = {"n_cols": len(dfs_miss),
                          "mean_share": float(X_tr[dfs_miss].isna().mean().mean()) if dfs_miss else 0.0}
RESULTS["extract_audit"] = extract_audit
RESULTS["dfs_counts"] = dfs_counts
Path("reports").mkdir(exist_ok=True)
Path("reports/lab2_results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
print("reports/lab2_results.json записано")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                  "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).with_name("02_multimodal_leakage.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
