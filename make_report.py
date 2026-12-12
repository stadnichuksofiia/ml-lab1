"""Вписує в README.md реальні числа: метрики бейзлайну й таблицю метаданих (п. 5.3).

Запуск (після python data/prepare_data.py):  python make_report.py
Скрипт ідемпотентний: замінює вміст між маркерами <!--KEY--> ... <!--/KEY-->.
"""
import re
from pathlib import Path

import pandas as pd

from src.quality_gate import baseline_metrics, metadata_table, split

ROOT = Path(__file__).resolve().parent
README = ROOT / "README_lab1.md" if (ROOT / "README_lab1.md").exists() else ROOT / "README.md"

# Обґрунтування розбіжності стратегій — окремо для КОЖНОЇ ознаки (за її розподілом і змістом).
RATIONALE = {
    "Duration": "строк 4–72 міс. з правою асиметрією й кластерами на 12/24/36: для LR log1p "
                "вирівнює хвіст і робить ефект «ще +12 міс.» сумірним на коротких і довгих строках; "
                "дереву достатньо порогу (напр. > 24 міс.), лише обрізаємо рідкісні 60–72 міс.",
    "Credit_amount": "сума 250–18 424 DM, найсильніша асиметрія в наборі (кілька кредитів > 15 000): "
                     "без log1p такі заявки домінували б у зваженій сумі LR; для дерева вінсоризація "
                     "відсікає вплив викидів на вибір порогу, монотонне log нічого б не змінило",
    "Age": "19–75 років, помірна асиметрія; 15 % пропусків -> медіана + індикатор. LR: log1p + "
           "масштаб, щоб коефіцієнт був порівнюваний з іншими; дерево: поріг на кшталт < 25 років "
           "інваріантний до масштабу, тому лише обрізаємо краї",
    "Installment_rate": "дискретна шкала 1–4 (частка доходу на платіж): log1p для 4 рівнів не має "
                        "сенсу, лише стандартизація для LR; дерево ділить рівні напряму. Пропуски "
                        "(45 %) -> мода шкали + індикатор, бо 0 поза шкалою не має змісту",
    "Purpose": "10 цілей без порядку, частина рідкісна (retraining — 9 заявок, appliances і other — по 12): WoE дає LR одне число "
               "з інтерпретованим внеском і не роздуває простір; дереву one-hot дозволяє відокремити "
               "окремі ризикові цілі (напр. car_new)",
    "Housing": "3 рівні без порядку (rent / own / for_free): WoE для LR — одна ознака з напрямком "
               "ризику; для дерева one-hot з 3 колонок дешевий і прозорий",
    "Credit_history": "5 рівнів, зв'язок з ризиком немонотонний (critical часто має нижчий ризик): "
                      "WoE фіксує реальний напрямок ефекту кожного рівня для LR; дерево саме знайде "
                      "немонотонність через one-hot",
    "Checking_account": "стан рахунку впорядкований за балансом (<0 < 0–200 < ≥200; no_account окремо "
                        "на початку): порядковий код зберігає порядок для обох; LR додатково потребує "
                        "масштабу, бо код 0–3 інакше змішується зі шкалами інших ознак",
    "Saving_accounts": "заощадження впорядковані (<100 … ≥1000), unknown — окремий нижній рівень; "
                       "6 % пропусків -> мода. Порядок важливий обом моделям; масштаб — лише LR",
    "Employment": "стаж роботи впорядкований (unemployed … ≥7 років); 20 % пропусків -> окрема "
                  "категорія Missing (у кодуванні -1). Масштаб для LR, дереву достатньо порядку",
    "Job": "рівні кваліфікації впорядковані (unemployed/unskilled < unskilled resident < skilled < "
           "highly qualified), тому порядкове кодування, а не номінальне; масштаб — лише для LR",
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
    table["Обґрунтування розбіжності"] = table["Ознака"].map(RATIONALE)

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
