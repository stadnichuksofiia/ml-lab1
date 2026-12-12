"""Крок 5 Лаби 2 — спершу статистика, потім відбір (упорядкований за вартістю).

basic_stats       — describe, сильні кореляції, VIF (мультиколінеарність)
filter_select     — SelectKBest(f_classif, k)            (найдешевший)
hybrid_select     — Filter -> mlxtend SFS(forward, k)    (обгортка на звуженому просторі)
embedded_select   — LogisticRegression(L1, liblinear)    (нульові коефіцієнти відкидаються)
tree_select       — permutation_importance на RandomForest
rfe_select        — бонус: RFE(n_features_to_select)
aic_logit         — AIC простої логістичної моделі (перевірка інформативності блоку)
Усі функції викликаються ЛИШЕ на train-підвибірці.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler


# --- базова статистика ------------------------------------------------------
def vif(df: pd.DataFrame) -> pd.Series:
    """VIF_j = 1 / (1 - R²_j), R²_j — регресія ознаки j на решту."""
    X = StandardScaler().fit_transform(df.to_numpy(float))
    out = {}
    for j, col in enumerate(df.columns):
        others = np.delete(X, j, axis=1)
        if others.shape[1] == 0:
            out[col] = 1.0
            continue
        r2 = LinearRegression().fit(others, X[:, j]).score(others, X[:, j])
        out[col] = np.inf if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)
    return pd.Series(out).sort_values(ascending=False)


def top_correlated_pairs(df: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    corr = df.corr().abs()
    iu = np.triu_indices_from(corr, k=1)
    pairs = pd.DataFrame({"a": corr.index[iu[0]], "b": corr.columns[iu[1]],
                          "abs_corr": corr.to_numpy()[iu]})
    return pairs[pairs["abs_corr"] >= threshold].sort_values("abs_corr", ascending=False)


def basic_stats(df: pd.DataFrame, y: pd.Series, vif_top: int = 30) -> Dict[str, pd.DataFrame]:
    desc = df.describe().T
    desc["skew"] = df.skew()
    desc["corr_with_target"] = df.apply(lambda c: np.corrcoef(c, y)[0, 1] if c.std() > 0 else 0)
    constant = desc.index[desc["std"].fillna(0) == 0].tolist()
    use = df.drop(columns=constant)
    target_rank = use.apply(lambda c: abs(np.corrcoef(c, y)[0, 1])).sort_values(ascending=False)
    vif_cols = target_rank.index[:vif_top]
    return {
        "describe": desc,
        "constant": pd.DataFrame({"constant_features": constant}),
        "high_corr_pairs": top_correlated_pairs(use),
        "vif_top": vif(use[vif_cols]).to_frame("VIF"),
    }


# --- формальний відбір ------------------------------------------------------
def filter_select(X: pd.DataFrame, y, k: int = 30) -> List[str]:
    sel = SelectKBest(f_classif, k=min(k, X.shape[1])).fit(X, y)
    return list(X.columns[sel.get_support()])


def make_sfs(k: int = 15, cv: int = 3, scoring: str = "roc_auc"):
    from mlxtend.feature_selection import SequentialFeatureSelector as SFS

    return SFS(LogisticRegression(max_iter=1000), k_features=k, forward=True, floating=False,
               scoring=scoring, cv=cv, n_jobs=-1)


def hybrid_select(X: pd.DataFrame, y, k_filter: int = 30, k_sfs: int = 15) -> List[str]:
    cols = filter_select(X, y, k_filter)
    Xs = StandardScaler().fit_transform(X[cols])
    sfs = make_sfs(min(k_sfs, len(cols))).fit(Xs, np.asarray(y))
    return [cols[i] for i in sfs.k_feature_idx_]


def embedded_select(X: pd.DataFrame, y, C: float = 0.1) -> pd.Series:
    Xs = StandardScaler().fit_transform(X)
    lr = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=1000).fit(Xs, y)
    coef = pd.Series(lr.coef_[0], index=X.columns)
    return coef[coef != 0].sort_values(key=np.abs, ascending=False)


def tree_select(X: pd.DataFrame, y, X_val: pd.DataFrame, y_val, top: int = 15,
                random_state: int = 42) -> pd.Series:
    """Permutation importance оцінюється на валідаційній частині ВСЕРЕДИНІ train."""
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1).fit(X, y)
    pi = permutation_importance(rf, X_val, y_val, scoring="roc_auc", n_repeats=10,
                                random_state=random_state, n_jobs=-1)
    return pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).head(top)


def rfe_select(X: pd.DataFrame, y, n: int = 15) -> List[str]:
    Xs = StandardScaler().fit_transform(X)
    rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=n).fit(Xs, y)
    return list(X.columns[rfe.support_])


# --- перевірка інформативності блоку ---------------------------------------
def aic_logit(X: np.ndarray, y) -> float:
    """AIC = 2k − 2·lnL для логістичної регресії (майже без регуляризації)."""
    X = np.asarray(X, dtype=float)
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
    ll = -log_loss(y, lr.predict_proba(X)[:, 1], normalize=False)
    k = X.shape[1] + 1
    return 2 * k - 2 * ll
