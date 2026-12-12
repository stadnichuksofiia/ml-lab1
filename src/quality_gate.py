"""Допоміжні функції Quality Gate 1: евристичний бейзлайн і таблиця метаданих.

Ці функції не є частиною препроцесора; вони використовуються ноутбуком
01_quality_gate.ipynb та скриптом make_report.py.
"""
from __future__ import annotations

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.dynamic_pipeline_builder import DynamicPipelineBuilder

TARGET = "Risk"
POSITIVE = "bad"          # позитивний клас = поганий кредит
SPLIT_SEED = 42           # перше (і єдине) джерело випадковості в Лабі 1
TEST_SIZE = 0.2

HEURISTIC_TEXT = (
    "Якщо Checking_account = '<0' (від'ємний баланс рахунку) "
    "АБО (Duration > 24 міс. І Saving_accounts ∈ {'<100', 'unknown'}) → Bad"
)


def heuristic_rule(df: pd.DataFrame) -> pd.Series:
    """Детерміноване правило без ML: 1 = Bad, 0 = Good. Параметри не підбираються."""
    overdrawn = df["Checking_account"] == "<0"
    long_no_savings = (df["Duration"] > 24) & df["Saving_accounts"].isin(["<100", "unknown"])
    return (overdrawn | long_no_savings).astype(int)


def baseline_metrics(df_clean: pd.DataFrame) -> dict:
    y_true = (df_clean[TARGET] == POSITIVE).astype(int)
    y_pred = heuristic_rule(df_clean)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Recall_bad": recall_score(y_true, y_pred, pos_label=1),
        "Precision_bad": precision_score(y_true, y_pred, pos_label=1),
        "bad_rate": float(y_true.mean()),
    }


def split(df: pd.DataFrame):
    y = (df[TARGET] == POSITIVE).astype(int)
    X = df.drop(columns=[TARGET])
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED)


def _steps_text(spec_list) -> str:
    names = [s if isinstance(s, str) else next(iter(s)) for s in spec_list]
    return " → ".join(names) if names else "без трансформацій (лише імпутація)"


def metadata_table(cfg_a: str, cfg_b: str, X_train, y_train) -> pd.DataFrame:
    """Таблиця п. 5.3: частки й правила — з аудиторського сліду імпутера (train)."""
    ct = DynamicPipelineBuilder(cfg_a).build().fit(X_train, y_train)
    audit = DynamicPipelineBuilder.collect_audit(ct)
    with open(cfg_a, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    fam_a, fam_b = sorted(cfg["transform_policy"])  # additive, partitioning
    rows = []
    for _, r in audit.iterrows():
        rule = r["rule"]
        rule_txt = ", ".join(f"{k}: {v}" for k, v in rule.items())
        rows.append({
            "Ознака": r["feature"],
            "Тип": r["group"],
            "Частка пропусків (train)": f"{r['missing_share']:.3f}",
            "Застосоване правило": rule_txt,
            f"Стратегія А ({fam_a})": _steps_text(cfg["transform_policy"][fam_a][r["group"]]),
            f"Стратегія Б ({fam_b})": _steps_text(cfg["transform_policy"][fam_b][r["group"]]),
        })
    return pd.DataFrame(rows)
