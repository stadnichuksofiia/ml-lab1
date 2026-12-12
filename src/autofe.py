"""Крок 3 Лаби 2 — AutoFE через Featuretools DFS.

DFS тут безстановий щодо вибірки: кожна ознака клієнта обчислюється лише з його власних
рядків (агрегати по його платежах, log/ділення його ж значень). Статистик по інших
спостереженнях немає, тому синтез можна виконати до train/test split (REFORMS 4c/6a).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def run_dfs(clients: pd.DataFrame, payments: pd.DataFrame, client_index: str,
            payment_index: str, cfg: Dict) -> pd.DataFrame:
    """Повертає матрицю ознак DFS (індекс = client_index). Параметри — з cfg (YAML)."""
    import featuretools as ft

    available = set(ft.list_primitives()["name"])
    aliases = {"log": "natural_logarithm"}
    trans = [p if p in available else aliases.get(p, p) for p in cfg["trans_primitives"]]
    agg = list(cfg["agg_primitives"])

    import woodwork  # noqa: F401  реєструє accessor .ww

    cl = clients.copy().reset_index(drop=True)
    pay = payments.copy().reset_index(drop=True)
    pay.insert(0, payment_index, range(len(pay)))
    cl.ww.init(name="clients", index=client_index)        # явна ініціалізація типів woodwork
    pay.ww.init(name="payments", index=payment_index)
    es = ft.EntitySet(id="credit")
    es = es.add_dataframe(dataframe=cl, dataframe_name="clients")
    es = es.add_dataframe(dataframe=pay, dataframe_name="payments")
    es = es.add_relationship("clients", client_index, "payments", client_index)

    kwargs = dict(entityset=es, target_dataframe_name="clients", max_depth=cfg["max_depth"],
                  agg_primitives=agg, trans_primitives=trans, verbose=False)
    opts = cfg.get("primitive_options")
    try:
        fm, _defs = ft.dfs(primitive_options=opts, **kwargs) if opts else ft.dfs(**kwargs)
    except Exception as exc:  # несумісна версія primitive_options -> без них, з обмеженням
        print(f"primitive_options не застосовано ({type(exc).__name__}: {exc}); "
              f"обмеження max_features={cfg.get('max_features_fallback', 300)}")
        fm, _defs = ft.dfs(max_features=cfg.get("max_features_fallback", 300), **kwargs)

    fm = fm.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return fm


def prefix_new(fm: pd.DataFrame, base_cols: List[str], prefix: str = "dfs__") -> pd.DataFrame:
    """Відкидає вихідні колонки й додає префікс до синтезованих (безпечні назви)."""
    new = fm.drop(columns=[c for c in base_cols if c in fm.columns])
    new.columns = [prefix + "".join(ch if ch.isalnum() else "_" for ch in c).strip("_")
                   for c in new.columns]
    return new.loc[:, ~new.columns.duplicated()]
