"""Збирання збагаченого простору ознак і експерименти 1–3 Лаби 2 (чесні).

Експеримент 4 (навмисний витік) свідомо НЕ винесено сюди: він написаний явно в
notebooks/02_multimodal_leakage.ipynb, щоб рядок із витоком було видно на захисті.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.autofe import prefix_new, run_dfs
from src.dynamic_pipeline_builder import DynamicPipelineBuilder
from src.extraction import SignalExtractor
from src.features import ExtendedPipelineBuilder, add_payment_temporal_features
from src.selection import make_sfs

TARGET, POSITIVE, ID = "Risk", "bad", "client_id"
PROTECTED_GROUP_COL = "Sex"


def load_cfg(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# --- збагачення -------------------------------------------------------------
def build_feature_table(clients: pd.DataFrame, payments: pd.DataFrame, cfg: Dict
                        ) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    """Клієнти + ознаки сигналу + DFS. Усе безстанове щодо вибірки (див. REFORMS 4c)."""
    t = cfg["temporal"]
    pay = add_payment_temporal_features(payments, ID, "DAYS_INSTALMENT", "DELAY",
                                        period=t["period"], rolling_window=t["rolling_window"])

    # Крок 2: сигнал — ряд затримок платежів кожного клієнта в хронологічному порядку
    series = pay.groupby(ID)["DELAY"].apply(lambda s: s.to_numpy())
    series = [series.get(i, np.array([])) for i in clients[ID]]
    sig = SignalExtractor(**cfg["signal"])
    sig_feats = pd.DataFrame(sig.transform(series), columns=sig.get_feature_names_out(),
                             index=clients.index)

    # Крок 3: DFS — клієнти (базові числові) + платежі
    base_cols = ["Duration", "Credit_amount", "Age"]
    pay_cols = [ID, "AMT_INSTALMENT", "AMT_PAYMENT", "DELAY", "PAY_RATIO",
                "month_sin", "month_cos", "DELAY_lag1", f"DELAY_roll{t['rolling_window']}"]
    fm = run_dfs(clients[[ID] + base_cols], pay[pay_cols], ID, "payment_id", cfg["dfs"])
    dfs_new = prefix_new(fm, base_cols).reindex(clients[ID]).reset_index(drop=True)
    dfs_new.index = clients.index

    full = pd.concat([clients, sig_feats, dfs_new], axis=1)
    counts = {"DFS: вхід (клієнти + платежі)": len(base_cols) + len(pay_cols) - 1,
              "DFS: вихід (нові ознаки)": dfs_new.shape[1]}
    audit = {"signal_empty_series": int(sig.n_empty_),
             "ratio_invalid_payments": int(payments["PAY_RATIO"].isna().sum())}
    return full, counts, audit


# --- спліт, моделі, метрики -------------------------------------------------
def split(df: pd.DataFrame, cfg: Dict):
    y = (df[TARGET] == POSITIVE).astype(int)
    X = df.drop(columns=[TARGET])
    e = cfg["experiments"]
    return train_test_split(X, y, test_size=e["test_size"], stratify=y, random_state=e["random_state"])


def models(random_state: int = 42) -> Dict[str, object]:
    return {"LR": LogisticRegression(max_iter=1000),
            "RF": RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)}


def selection_steps(cfg: Dict) -> List[Tuple[str, object]]:
    s = cfg["selection"]
    return [("filter", SelectKBest(f_classif, k=s["k_filter"])),
            ("sfs", make_sfs(k=s["k_sfs"], cv=s["sfs_cv"]))]


def fairness(y_true, y_pred_bad, group: pd.Series, unprivileged="female", privileged="male"):
    """Позитивне рішення = схвалення (прогноз Good).
    DPR = P(схв.|unpriv)/P(схв.|priv);  EOR = TPR_good(unpriv)/TPR_good(priv)."""
    y_true, y_pred_bad, g = np.asarray(y_true), np.asarray(y_pred_bad), np.asarray(group)
    approve = y_pred_bad == 0

    def rate(mask):
        return approve[mask].mean() if mask.any() else np.nan

    u, p = g == unprivileged, g == privileged
    dpr = rate(u) / rate(p)
    eor = rate(u & (y_true == 0)) / rate(p & (y_true == 0))
    return {"DPR": float(dpr), "EOR": float(eor),
            "approve_female": float(rate(u)), "approve_male": float(rate(p))}


def run_honest(X_tr, X_te, y_tr, y_te, cfg_paths: Dict[str, str], columns: List[str] | None,
               cfg: Dict, with_selection: bool, lab1: bool = False):
    """Експерименти 1–3: усе, що вчиться, вчиться лише на X_tr (Pipeline.fit)."""
    res, fitted = {}, {}
    for name, model in models(cfg["experiments"]["random_state"]).items():
        path = cfg_paths[name]
        builder = DynamicPipelineBuilder(path) if lab1 else ExtendedPipelineBuilder(path, columns)
        steps = [("prep", builder.build())]
        if with_selection:
            steps += selection_steps(cfg)
        pipe = Pipeline(steps + [("clf", model)]).fit(X_tr, y_tr)
        res[name] = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
        fitted[name] = pipe
    return res, fitted
