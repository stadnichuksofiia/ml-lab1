"""Вписує в README.md реальні числа: метрики бейзлайну й таблицю метаданих (п. 5.3).

Запуск (після python data/prepare_data.py):  python make_report.py
Скрипт ідемпотентний: замінює вміст між маркерами <!--KEY--> ... <!--/KEY-->.
"""
import re
from pathlib import Path

import pandas as pd

from src.quality_gate import baseline_metrics, metadata_table, split

ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"

RATIONALE = {
    "numeric_continuous": "адитивна модель чутлива до масштабу й асиметрії (сума з вагами), "
                          "тому log1p + стандартизація; розбиваюча інваріантна до монотонних "
                          "перетворень, лише обрізаємо екстремуми",
    "categorical_nominal": "WoE дає одне число з інтерпретованим внеском у зважену суму; "
                           "дереву достатньо бінарних індикаторів one-hot",
    "categorical_ordinal": "порядок рівнів зберігається в обох; шкалювання потрібне лише "
                           "адитивній моделі, для дерева воно — порожня операція",
}


def put(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(<!--{key}-->)(.*?)(<!--/{key}-->)", re.S)
    if not pattern.search(text):
        raise KeyError(f"Маркер {key} не знайдено в README.md")
    return pattern.sub(lambda m: m.group(1) + value + m.group(3), text)


def main():
    clean = pd.read_csv(ROOT / "data" / "german_credit_clean.csv")
    noisy = pd.read_csv(ROOT / "data" / "german_credit.csv")
    m = baseline_metrics(clean)
    X_tr, X_te, y_tr, y_te = split(noisy)
    table = metadata_table(
        str(ROOT / "config" / "config_lr.yaml"), str(ROOT / "config" / "config_rf.yaml"), X_tr, y_tr
    )
    table["Обґрунтування розбіжності"] = table["Тип"].map(RATIONALE)

    text = README.read_text(encoding="utf-8")
    for key, val in {
        "ACC": f"{m['Accuracy']:.3f}",
        "REC": f"{m['Recall_bad']:.3f}",
        "PREC": f"{m['Precision_bad']:.3f}",
        "BADRATE": f"{m['bad_rate']:.2f}",
    }.items():
        text = put(text, key, val)
    text = put(text, "META", "\n" + table.to_markdown(index=False) + "\n")
    README.write_text(text, encoding="utf-8")
    print("README.md оновлено:", {k: round(v, 3) for k, v in m.items()})


if __name__ == "__main__":
    main()
