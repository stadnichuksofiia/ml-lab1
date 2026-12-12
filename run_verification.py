import yaml

from src.dynamic_pipeline_builder import DynamicPipelineBuilder
import src.features  # noqa: F401  Лаба 2: реєструє нові кроки (oof_woe, text_tfidf_svd, ...)


def test_idempotent(config_path):
    """Два послідовні збирання з тією самою конфігурацією дають ідентичну структуру."""
    a = DynamicPipelineBuilder(config_path).build()
    b = DynamicPipelineBuilder(config_path).build()
    assert repr(a) == repr(b), "Збирання не ідемпотентне"


def test_protected_excluded(config_path):
    """Жодна захищена ознака не потрапила до жодної гілки конвеєра."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ct = DynamicPipelineBuilder(config_path).build()
    used = {col for _, _, cols in ct.transformers for col in cols}
    leaked = used & set(cfg.get("protected_attributes", []))
    assert not leaked, f"Захищені ознаки в конвеєрі: {leaked}"


def test_protected_excluded_expanded(config_path, features_csv="data/processed/features_full.csv"):
    """Лаба 2: та сама перевірка на розгорнутому просторі ознак ПІСЛЯ DFS (CACE)."""
    from pathlib import Path
    import pandas as pd
    from src.features import ExtendedPipelineBuilder

    if not Path(features_csv).exists():
        print(f"  ({features_csv} ще немає — перевірка після DFS пропущена)")
        return
    cols = list(pd.read_csv(features_csv, nrows=1).columns)
    b = ExtendedPipelineBuilder(config_path, cols)
    used = {col for _, _, c in b.build().transformers for col in c}
    leaked = used & set(b.config.get("protected_attributes", []))
    assert not leaked, f"Захищені ознаки в конвеєрі після DFS: {leaked}"
    print(f"  після DFS: {len(used)} ознак у конвеєрі, захищених немає")


if __name__ == "__main__":
    for path in ("config/config_lr.yaml", "config/config_rf.yaml"):
        test_idempotent(path)
        test_protected_excluded(path)
        print(f"{path}: перевірки пройдено")
    for path in ("config/config_lr_lab2.yaml", "config/config_rf_lab2.yaml"):
        test_idempotent(path)
        test_protected_excluded(path)
        test_protected_excluded_expanded(path)
        print(f"{path}: перевірки пройдено")
