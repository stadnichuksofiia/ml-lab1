"""Вписує результати Лаби 2 (reports/lab2_results.json) у README.md і фіксує версії пакетів.

Запуск після виконання ноутбука:  py make_report_lab2.py
"""
import json
import re
from importlib import metadata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"
RES = json.loads((ROOT / "reports" / "lab2_results.json").read_text(encoding="utf-8"))
PREP = json.loads((ROOT / "data" / "processed" / "prep_audit.json").read_text(encoding="utf-8"))

PACKAGES = ["numpy", "pandas", "scikit-learn", "PyYAML", "tabulate", "matplotlib", "featuretools",
            "woodwork", "mlxtend", "librosa", "scikit-image", "statsmodels", "notebook", "nbconvert"]


def put(text, key, value):
    pat = re.compile(rf"(<!--{key}-->)(.*?)(<!--/{key}-->)", re.S)
    if not pat.search(text):
        raise KeyError(key)
    return pat.sub(lambda m: m.group(1) + value + m.group(3), text)


def md(records, **kw):
    return "\n" + pd.DataFrame(records).to_markdown(index=False, **kw) + "\n"


def conclusions():
    ex = {r["Експеримент"][:1]: r for r in RES["experiments"]}
    out = []
    for m in ("LR", "RF"):
        c = f"ROC-AUC {m}"
        e0, e1, e2, e3, e4 = (ex[k][c] for k in "01234")
        out.append(
            f"* **{m}:** Baseline {e1:.3f} {'>' if e1 > e0 else '≤'} евристики {e0:.3f} — "
            f"обґрунтування ML за REFORMS 1c {'підтверджено' if e1 > e0 else '**не підтверджено** на цьому етапі'}; "
            f"ручні ознаки дають {e2 - e1:+.3f}; збагачений простір із чесним відбором — {e3 - e1:+.3f} до Baseline; "
            f"конвеєр із витоком — {e4:.3f} (на {e4 - e3:+.3f} вище за чесний Експ. 3)."
        )
    return "\n" + "\n".join(out) + "\n"


def main():
    t = README.read_text(encoding="utf-8")
    t = put(t, "EXPERIMENTS", md(RES["experiments"], floatfmt=".3f"))
    t = put(t, "AUC0FULL", f"{RES['auc0_full']:.3f}")
    t = put(t, "CONCLUSIONS", conclusions())
    t = put(t, "FAIRNESS", md(RES["fairness"], floatfmt=".3f"))
    fc = RES["feature_counts"]
    t = put(t, "COUNTS", md([{"етап": k.replace("\n", " "), "ознак": v} for k, v in fc.items()]))
    t = put(t, "AIC", md(RES["aic"], floatfmt=".1f"))
    p = RES["protected_after_dfs"]
    t = put(t, "PROTECTED", (
        f"\nПохідних від `Sex` / `personal_status_sex` за назвою: **{len(p['by_name'])}**. "
        f"Максимальна |r| синтезованої ознаки зі статтю: **{p['max_abs_corr_with_sex']:.3f}**. "
        f"Топ-5: " + ", ".join(f"`{k}` ({v})" for k, v in p["top_proxy"].items()) + "\n"))
    s = RES["selection"]
    t = put(t, "SELECTION", (
        f"\n* Простір після препроцесингу (train): **{s['n_before']}** ознак; константних: {s['n_constant']}; "
        f"пар із |r| ≥ 0.9: {s['n_high_corr_pairs']}.\n"
        f"* Filter (SelectKBest, f_classif): {s['n_before']} → **{s['n_filter']}**.\n"
        f"* Hybrid (Filter → mlxtend SFS, forward): → **{len(s['sfs'])}**: " + ", ".join(f"`{c}`" for c in s["sfs"]) + "\n"
        f"* Embedded (L1-логістична): ненульових коефіцієнтів **{len(s['l1'])}**.\n"
        f"* Tree-based (permutation importance, RF): топ-{len(s['tree'])}: " + ", ".join(f"`{c}`" for c in s["tree"][:10]) + "\n"
        f"* Бонус RFE: спільних із SFS — **{len(set(s['sfs']) & set(s['rfe']))}** з {len(s['sfs'])}.\n"))
    t = put(t, "MISSING", md(RES["missing_by_class"], floatfmt=".3f"))
    a = RES["extract_audit"]
    t = put(t, "EMPTY", (f"порожніх текстів скарг — **{PREP['n_empty_text']}** з {PREP['n_clients']}; "
                         f"клієнтів без платежів / з закоротким рядом (сигнал = NaN) — **{a['signal_empty_series']}**; "
                         f"платежів із неможливим PAY_RATIO (ділення на 0) — **{a['ratio_invalid_payments']}**"))
    t = put(t, "CFPBDATES", f"{PREP.get('cfpb_date_min')} – {PREP.get('cfpb_date_max')}")
    t = put(t, "NPAY", str(PREP["n_payments"]))
    dm = RES.get("dfs_missing", {"n_cols": 0, "mean_share": 0})
    t = put(t, "DFSMISS", f"{dm['n_cols']}, середня частка пропусків {dm['mean_share']:.3f}")
    README.write_text(t, encoding="utf-8")

    lines = []
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pass
    (ROOT / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("README.md і requirements.txt оновлено")


if __name__ == "__main__":
    main()
