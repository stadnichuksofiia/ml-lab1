"""Динамічний конфігуратор препроцесингу (Лабораторна робота №1, CRISP-ML(Q)).

Модуль містить:
  * validate_config        — вхідні ворота якості (готова функція з ТЗ, п. 3.4.9);
  * AdaptiveImputer        — імпутер, що обирає правило за часткою пропусків,
                             обчисленою ВИКЛЮЧНО у fit, і веде аудиторський слід;
  * Winsorizer, WoEEncoder — трансформери, що оцінюють свої параметри лише у fit;
  * DynamicPipelineBuilder — збирає ненавчений ColumnTransformer за YAML-конфігурацією.

Код не містить назв колонок, порогів часток пропусків чи значень model_family:
усе це читається з конфігурації (розділення політики й механізму).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted


# ---------------------------------------------------------------------------
# 1. Вхідні ворота якості (код наданий у ТЗ без змін)
# ---------------------------------------------------------------------------
def validate_config(config: dict) -> None:
    """Блокує потрапляння protected_attributes до features."""
    protected = set(config.get("protected_attributes", []))
    features = set()
    for group in config.get("features", {}).values():
        features.update(group)
    leaked = protected & features
    if leaked:
        raise ValueError(f"Захищені ознаки потрапили у features: {leaked}")


# ---------------------------------------------------------------------------
# 2. Адаптивний імпутер з аудиторським слідом
# ---------------------------------------------------------------------------
class AdaptiveImputer(BaseEstimator, TransformerMixin):
    """Маршрутизує колонки за часткою пропусків згідно з політикою з конфігурації.

    policy — впорядкований список правил виду
        {max_share: <поріг>, strategy: <стратегія SimpleImputer>,
         fill_value: <опційно>, add_indicator: <опційно>}
    Для кожної колонки обирається ПЕРШЕ правило, у якого частка <= max_share.

    Після fit доступний атрибут audit_ — аудиторський слід:
        {колонка: {"missing_share": float, "rule": dict}}
    """

    def __init__(self, policy: List[Dict[str, Any]]):
        self.policy = policy

    # --- службові методи -------------------------------------------------
    @staticmethod
    def _to_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X).rename(columns=str)

    def _select_rule(self, share: float) -> Dict[str, Any]:
        for rule in self.policy:
            if share <= rule["max_share"]:
                return rule
        raise ValueError(
            f"Політика імпутації не покриває частку пропусків {share:.3f}: "
            "останнє правило має max_share < частки"
        )

    @staticmethod
    def _make_imputer(rule: Dict[str, Any]) -> SimpleImputer:
        # Індикатор пропуску формує сам AdaptiveImputer (див. indicator_cols_).
        return SimpleImputer(
            strategy=rule["strategy"],
            fill_value=rule.get("fill_value"),
            keep_empty_features=True,
        )

    # --- API scikit-learn -------------------------------------------------
    def fit(self, X, y=None):
        # y присутній лише для сумісності з API; в імпутації не використовується.
        df = self._to_frame(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = df.shape[1]
        self.audit_: Dict[str, Dict[str, Any]] = {}
        self.imputers_: Dict[str, SimpleImputer] = {}
        for col in df.columns:
            column = df[[col]].astype(object).where(df[[col]].notna(), np.nan)
            share = float(column.iloc[:, 0].isna().mean())  # ЄДИНЕ місце обчислення
            rule = self._select_rule(share)
            imputer = self._make_imputer(rule)
            imputer.fit(column)
            self.imputers_[col] = imputer
            self.audit_[col] = {"missing_share": round(share, 4), "rule": dict(rule)}
        # П. 3.4.6: якщо хоч одне правило політики групи вимагає індикатор, індикатор
        # створюється для ВСІХ колонок групи — незалежно від того, яке правило обрано
        # і чи були пропуски в train. Тоді пропуск, що вперше з'явився в тесті там,
        # де в train його не було, не губиться, а розмірність не залежить від даних.
        group_needs_indicator = any(r.get("add_indicator", False) for r in self.policy)
        self.indicator_cols_ = list(df.columns) if group_needs_indicator else []
        return self

    def transform(self, X):
        check_is_fitted(self, "imputers_")
        df = self._to_frame(X)
        values, indicators = [], []
        for col in self.feature_names_in_:
            column = df[[col]].astype(object).where(df[[col]].notna(), np.nan)
            values.append(self.imputers_[col].transform(column))
            if col in self.indicator_cols_:
                indicators.append(column.isna().to_numpy().astype(float))
        out = np.hstack(values + indicators)
        # Числові колонки повертаємо як float, категоріальні — як object.
        try:
            return out.astype(float)
        except (TypeError, ValueError):
            return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "imputers_")
        names = [str(c) for c in self.feature_names_in_]
        names += [f"missingindicator_{c}" for c in self.indicator_cols_]
        return np.asarray(names, dtype=object)

    def audit_frame(self) -> pd.DataFrame:
        """Аудиторський слід у табличному вигляді (джерело для таблиці п. 5.3)."""
        check_is_fitted(self, "audit_")
        return pd.DataFrame(
            [
                {"feature": c, "missing_share": a["missing_share"], "rule": a["rule"]}
                for c, a in self.audit_.items()
            ]
        )


# ---------------------------------------------------------------------------
# 3. Трансформери, що вчаться лише у fit
# ---------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Вінсоризація: межі-перцентилі оцінюються у fit (на train), у transform лише clip."""

    def __init__(self, lower: float = 0.05, upper: float = 0.95):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        self.lower_ = np.nanquantile(arr, self.lower, axis=0)
        self.upper_ = np.nanquantile(arr, self.upper, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_")
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class WoEEncoder(BaseEstimator, TransformerMixin):
    """Weight of Evidence: WoE = ln(%pos / %neg) зі згладжуванням.

    Статистики рахуються лише у fit (на train). Невідома категорія -> 0
    (нейтральний внесок). Позитивним класом вважається 1.
    """

    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("WoEEncoder потребує y під час fit")
        df = pd.DataFrame(np.asarray(X, dtype=object))
        y = np.asarray(y).astype(int)
        n_pos, n_neg = (y == 1).sum(), (y == 0).sum()
        self.n_features_in_ = df.shape[1]
        self.mapping_: List[Dict[Any, float]] = []
        for j in range(df.shape[1]):
            mapping = {}
            for cat in pd.unique(df[j]):
                mask = (df[j] == cat).to_numpy()
                pos = (y[mask] == 1).sum() + self.smoothing
                neg = (y[mask] == 0).sum() + self.smoothing
                mapping[cat] = float(np.log((pos / n_pos) / (neg / n_neg)))
            self.mapping_.append(mapping)
        return self

    def transform(self, X):
        check_is_fitted(self, "mapping_")
        df = pd.DataFrame(np.asarray(X, dtype=object))
        cols = [df[j].map(self.mapping_[j]).fillna(0.0).to_numpy(float) for j in range(df.shape[1])]
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"woe_{c}" for c in input_features], dtype=object)


# ---------------------------------------------------------------------------
# 4. Реєстр кроків: назва з transform_policy -> фабрика трансформера.
#    Фабрика отримує (columns, params, config) і нічого не знає про конкретний датасет.
# ---------------------------------------------------------------------------
def _ordinal_encoder(columns, params, config):
    orders = config.get("ordinal_categories", {})
    if all(c in orders for c in columns):
        categories = [list(orders[c]) for c in columns]
    else:
        categories = "auto"
    return OrdinalEncoder(
        categories=categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        **params,
    )


STEP_REGISTRY: Dict[str, Callable[..., Any]] = {
    "log1p": lambda cols, p, cfg: FunctionTransformer(
        np.log1p, feature_names_out="one-to-one", **p
    ),
    "standard_scaler": lambda cols, p, cfg: StandardScaler(**p),
    "winsorize": lambda cols, p, cfg: Winsorizer(**p),
    "one_hot": lambda cols, p, cfg: OneHotEncoder(handle_unknown="ignore", **p),
    "ordinal_encoder": _ordinal_encoder,
    "woe": lambda cols, p, cfg: WoEEncoder(**p),
}


def _parse_step(spec) -> tuple[str, Dict[str, Any]]:
    """Крок у transform_policy — рядок 'name' або словник {name: {params}}."""
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict) and len(spec) == 1:
        (name, params), = spec.items()
        return name, dict(params or {})
    raise ValueError(f"Некоректний опис кроку трансформації: {spec!r}")


# ---------------------------------------------------------------------------
# 5. Конфігуратор
# ---------------------------------------------------------------------------
class DynamicPipelineBuilder:
    """Читає YAML і збирає ненавчений ColumnTransformer.

    Три осі маршрутизації для кожної колонки:
      1) тип даних        -> група з секції features (гілка ColumnTransformer);
      2) частка пропусків -> AdaptiveImputer (обчислюється при fit, policy з imputation_policy);
      3) родина моделі    -> transform_policy[model_family].
    """

    def __init__(self, config_path: str):
        with open(config_path, encoding="utf-8") as f:
            self.config: Dict[str, Any] = yaml.safe_load(f)
        validate_config(self.config)  # вхідні ворота: ДО будь-якого збирання
        self._check_structure()

    # Структурні перевірки конфігурації (fail fast, fail loud)
    def _check_structure(self) -> None:
        cfg = self.config
        family = cfg.get("model_family")
        policies = cfg.get("transform_policy", {})
        if family not in policies:
            raise ValueError(
                f"model_family={family!r} відсутня в transform_policy "
                f"(доступні: {sorted(policies)})"
            )
        for group, cols in cfg.get("features", {}).items():
            if cols and group not in policies[family]:
                raise ValueError(f"Для групи {group!r} немає кроків у transform_policy[{family!r}]")
            if cols and self._imputation_kind(group) not in cfg.get("imputation_policy", {}):
                raise ValueError(f"Для групи {group!r} немає секції в imputation_policy")
            for step in policies[family].get(group, []):
                name, _ = _parse_step(step)
                if name not in STEP_REGISTRY:
                    raise ValueError(f"Невідомий крок {name!r} у групі {group!r}")

    def _imputation_kind(self, group: str) -> str:
        # Якщо для групи є власна секція (напр. 'numeric_discrete') — вона;
        # інакше секція за префіксом: 'numeric_continuous' -> 'numeric'.
        if group in self.config.get("imputation_policy", {}):
            return group
        return group.split("_", 1)[0]

    def build(self) -> ColumnTransformer:
        """Повертає ненавчений ColumnTransformer. До даних не звертається."""
        cfg = self.config
        family_policy = cfg["transform_policy"][cfg["model_family"]]
        transformers = []
        for group, columns in cfg["features"].items():
            if not columns:
                continue
            steps = [
                (
                    "impute",
                    AdaptiveImputer(policy=cfg["imputation_policy"][self._imputation_kind(group)]),
                )
            ]
            for spec in family_policy[group]:
                name, params = _parse_step(spec)
                steps.append((name, STEP_REGISTRY[name](list(columns), params, cfg)))
            transformers.append((group, Pipeline(steps), list(columns)))
        return ColumnTransformer(transformers=transformers, remainder="drop")

    # Зручний доступ до аудиторського сліду після навчання конвеєра
    @staticmethod
    def collect_audit(fitted_ct: ColumnTransformer) -> pd.DataFrame:
        frames = []
        for group, pipe, _cols in fitted_ct.transformers_:
            if isinstance(pipe, Pipeline) and "impute" in pipe.named_steps:
                fr = pipe.named_steps["impute"].audit_frame()
                fr.insert(1, "group", group)
                frames.append(fr)
        return pd.concat(frames, ignore_index=True)
