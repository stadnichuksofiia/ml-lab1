"""Крок 1 Лаби 2 — ручний дизайн ознак.

Категорія А (часові):          CyclicalEncoder, add_payment_temporal_features
Категорія Б (взаємодії):       RatioInteractions (+ yeo_johnson як стабілізація дисперсії)
Категорія В (висока кардин.):  CrossCategory -> OOFWoEEncoder (out-of-fold WoE + m-estimate)

Клас DynamicPipelineBuilder із Лаби 1 НЕ змінюється: нові кроки реєструються в його
STEP_REGISTRY функцією register_steps() і далі вмикаються лише через YAML.
Також тут ExtendedPipelineBuilder — підклас, що розгортає шаблони колонок (re:...)
у реальні назви після DFS і ПОВТОРНО запускає validate_config (CACE).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted

from src import dynamic_pipeline_builder as dpb


# ---------------------------------------------------------------------------
# Категорія А. Часові ознаки
# ---------------------------------------------------------------------------
class CyclicalEncoder(BaseEstimator, TransformerMixin):
    """sin/cos-кодування циклічної величини з періодом `period`.

    Безстанова трансформація (нічого не вчить у fit): 11-й і 0-й місяць поруч.
    """

    def __init__(self, period: float = 12.0):
        self.period = period

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).reshape(len(X), -1).shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).reshape(len(X), -1)
        ang = 2 * np.pi * arr / self.period
        return np.hstack([np.sin(ang), np.cos(ang)])

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else ["x"]
        return np.asarray([f"{n}_sin" for n in names] + [f"{n}_cos" for n in names], dtype=object)


def add_payment_temporal_features(payments: pd.DataFrame, client_col: str, time_col: str,
                                  value_col: str, period: float = 12.0,
                                  days_per_period_unit: float = 30.44,
                                  rolling_window: int = 3) -> pd.DataFrame:
    """Часові ознаки на рівні платежів (повторні спостереження по клієнту).

    * місяць платежу (циклічний sin/cos) — сезонність;
    * лаг-1 і ковзне середнє значення `value_col` у межах клієнта (лише минуле — shift(1)).
    Обчислення ведеться всередині одного клієнта, статистик по вибірці немає ->
    трансформація не залежить від даних інших спостережень (безпечна до split).
    """
    p = payments.sort_values([client_col, time_col]).copy()
    month = np.floor(-p[time_col].to_numpy(float) / days_per_period_unit) % period
    sc = CyclicalEncoder(period=period).fit_transform(month.reshape(-1, 1))
    p["month_sin"], p["month_cos"] = sc[:, 0], sc[:, 1]
    g = p.groupby(client_col)[value_col]
    p[f"{value_col}_lag1"] = g.shift(1)
    p[f"{value_col}_roll{rolling_window}"] = g.transform(
        lambda s: s.shift(1).rolling(rolling_window, min_periods=1).mean()
    )
    return p


# ---------------------------------------------------------------------------
# Категорія Б. Взаємодії числових ознак
# ---------------------------------------------------------------------------
class RatioInteractions(BaseEstimator, TransformerMixin):
    """Відношення пар колонок (напр. сума / тривалість = місячне навантаження).

    pairs — індекси колонок (чисельник, знаменник). Ділення на 0 або на NaN дає NaN,
    а не inf (REFORMS 4b: «неможливі» значення не потрапляють у модель як ±inf).
    Повертає вихідні колонки + відношення.
    """

    def __init__(self, pairs: Sequence[Sequence[int]] = ()):
        self.pairs = pairs

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        ratios = []
        for i, j in self.pairs:
            den = arr[:, j]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(np.isfinite(den) & (den != 0), arr[:, i] / den, np.nan)
            ratios.append(r)
        self.n_invalid_ = int(np.isnan(np.column_stack(ratios)).sum()) if ratios else 0
        out = np.column_stack([arr] + ratios) if ratios else arr
        # Якщо після ділення з'явився NaN — заміна 0 (детерміновано, без статистик)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else [
            f"x{k}" for k in range(self.n_features_in_)]
        extra = [f"ratio_{names[i]}_over_{names[j]}" for i, j in self.pairs]
        return np.asarray(names + extra, dtype=object)


# ---------------------------------------------------------------------------
# Категорія В. Висока кардинальність
# ---------------------------------------------------------------------------
class CrossCategory(BaseEstimator, TransformerMixin):
    """Склеює кілька категоріальних колонок в одну («профіль заявки»).

    Безстанова. Дає ознаку високої кардинальності (сотні рівнів на 1000 рядків),
    для якої наївний WoE перенавчається — тому далі йде OOFWoEEncoder.
    """

    def __init__(self, sep: str = "|"):
        self.sep = sep

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        df = pd.DataFrame(np.asarray(X, dtype=object)).astype(str)
        return df.agg(self.sep.join, axis=1).to_numpy(dtype=object).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        names = [] if input_features is None else list(input_features)
        return np.asarray(["cross_" + "_".join(map(str, names))], dtype=object)


class OOFWoEEncoder(BaseEstimator, TransformerMixin):
    """Out-of-fold Weight of Evidence зі згладжуванням m-estimate.

    WoE(c) = logit(r_c) - logit(p),  r_c = (pos_c + m·p) / (n_c + m),  p — частка класу 1 у train.
    * m-estimate стягує рідкісні категорії до глобального середнього (WoE -> 0).
    * fit_transform (навчання) повертає OOF-значення: кожен рядок кодується вагами,
      порахованими на ІНШИХ фолдах, — модель не бачить власну мітку через ознаку.
    * transform (тест / інференс) застосовує ваги, пораховані на всьому train.
    Невідома категорія -> 0 (нейтрально).
    """

    def __init__(self, n_splits: int = 5, m: float = 10.0, random_state: int = 42):
        self.n_splits = n_splits
        self.m = m
        self.random_state = random_state

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def _mapping(self, col: pd.Series, y: np.ndarray) -> Dict[Any, float]:
        prior = y.mean()
        stats = pd.DataFrame({"c": col.to_numpy(), "y": y}).groupby("c")["y"].agg(["sum", "count"])
        rate = (stats["sum"] + self.m * prior) / (stats["count"] + self.m)
        return dict(zip(stats.index, self._logit(rate.to_numpy()) - self._logit(prior)))

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("OOFWoEEncoder потребує y")
        df = pd.DataFrame(np.asarray(X, dtype=object))
        y = np.asarray(y).astype(int)
        self.n_features_in_ = df.shape[1]
        self.mapping_ = [self._mapping(df[j], y) for j in df.columns]
        self.n_levels_ = [len(m) for m in self.mapping_]
        return self

    def _apply(self, df: pd.DataFrame, mappings) -> np.ndarray:
        return np.column_stack(
            [df[j].map(mappings[k]).fillna(0.0).to_numpy(float) for k, j in enumerate(df.columns)]
        )

    def transform(self, X):
        check_is_fitted(self, "mapping_")
        return self._apply(pd.DataFrame(np.asarray(X, dtype=object)), self.mapping_)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        df = pd.DataFrame(np.asarray(X, dtype=object))
        y = np.asarray(y).astype(int)
        out = np.zeros(df.shape, dtype=float)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, va in skf.split(df, y):
            maps = [self._mapping(df.iloc[tr][j], y[tr]) for j in df.columns]
            out[va] = self._apply(df.iloc[va], maps)
        return out

    def get_feature_names_out(self, input_features=None):
        names = [] if input_features is None else list(input_features)
        return np.asarray([f"oofwoe_{c}" for c in names], dtype=object)


# ---------------------------------------------------------------------------
# Реєстрація нових кроків у реєстрі Лаби 1 (клас не змінюється)
# ---------------------------------------------------------------------------
def _ratio_factory(columns, params, cfg):
    pairs = [(columns.index(a), columns.index(b)) for a, b in params.get("pairs", [])]
    return RatioInteractions(pairs=pairs)


def register_steps() -> None:
    from src.extraction import TextExtractor  # локальний імпорт: уникаємо циклу

    dpb.STEP_REGISTRY.update({
        "ratio_interactions": _ratio_factory,
        "yeo_johnson": lambda cols, p, cfg: PowerTransformer(method="yeo-johnson", **p),
        "cross_category": lambda cols, p, cfg: CrossCategory(**p),
        "oof_woe": lambda cols, p, cfg: OOFWoEEncoder(**p),
        "text_tfidf_svd": lambda cols, p, cfg: TextExtractor(**p),
    })


register_steps()


# ---------------------------------------------------------------------------
# Розширений конфігуратор: шаблони колонок + повторні ворота якості
# ---------------------------------------------------------------------------
PATTERN_PREFIX = "re:"


class ExtendedPipelineBuilder(dpb.DynamicPipelineBuilder):
    """Підклас Лаби 1: розгортає `re:<regex>` у features за переліком наявних колонок.

    Після розгортання ворота якості (validate_config + структурні перевірки)
    запускаються повторно — склад ознак змінився (CACE).
    Літерали, відсутні серед колонок, відкидаються й фіксуються в `dropped_`.
    """

    def __init__(self, config_path: str, available_columns: Sequence[str] | None = None):
        super().__init__(config_path)
        self.dropped_: List[str] = []
        if available_columns is not None:
            self.config["features"] = self._expand(self.config["features"], list(available_columns))
            dpb.validate_config(self.config)
            self._check_structure()

    def _expand(self, features: Dict[str, List[str]], cols: List[str]) -> Dict[str, List[str]]:
        out = {}
        for group, items in features.items():
            resolved: List[str] = []
            for item in items:
                if isinstance(item, str) and item.startswith(PATTERN_PREFIX):
                    rx = re.compile(item[len(PATTERN_PREFIX):])
                    resolved += sorted(c for c in cols if rx.search(c))
                elif item in cols:
                    resolved.append(item)
                else:
                    self.dropped_.append(item)
            out[group] = list(dict.fromkeys(resolved))
        return out
