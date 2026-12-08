"""Підготовка Statlog German Credit (UCI, dataset 144).

1. Завантажує data/raw/german.data з UCI (якщо файла ще немає).
2. Розкодовує A-коди в читабельні значення, виводить захищену ознаку Sex
   з конфаундного поля personal_status_sex.
3. Зберігає:
   data/german_credit_clean.csv — без пропусків (для евристичного бейзлайну);
   data/german_credit.csv       — зі штучними пропусками MCAR (для конвеєра).

Параметри інжектування пропусків (REFORMS 2a) зафіксовані нижче.
Запуск:  python data/prepare_data.py
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "german.data"

# --- параметри MCAR-інжектування ------------------------------------------
MCAR_SEED = 42
MCAR_SHARES = {
    "Saving_accounts": 0.06,   # категоріальна, <=10%      -> most_frequent
    "Employment": 0.20,        # категоріальна, >10%       -> категорія "Missing"
    "Age": 0.15,               # числова, 10–40%           -> медіана + індикатор
    "Installment_rate": 0.45,  # числова, >40%             -> константа 0 + індикатор
}

COLUMNS = [
    "Checking_account", "Duration", "Credit_history", "Purpose", "Credit_amount",
    "Saving_accounts", "Employment", "Installment_rate", "personal_status_sex",
    "Other_debtors", "Residence_since", "Property", "Age", "Other_installment_plans",
    "Housing", "Existing_credits", "Job", "Num_dependents", "Telephone",
    "Foreign_worker", "Risk",
]

DECODE = {
    "Checking_account": {"A11": "<0", "A12": "0-200", "A13": ">=200", "A14": "no_account"},
    "Credit_history": {"A30": "no_credits_all_paid", "A31": "all_paid_this_bank",
                       "A32": "existing_paid", "A33": "delay_in_past", "A34": "critical"},
    "Purpose": {"A40": "car_new", "A41": "car_used", "A42": "furniture", "A43": "radio_tv",
                "A44": "appliances", "A45": "repairs", "A46": "education", "A47": "vacation",
                "A48": "retraining", "A49": "business", "A410": "other"},
    "Saving_accounts": {"A61": "<100", "A62": "100-500", "A63": "500-1000",
                        "A64": ">=1000", "A65": "unknown"},
    "Employment": {"A71": "unemployed", "A72": "<1", "A73": "1-4", "A74": "4-7", "A75": ">=7"},
    "personal_status_sex": {"A91": "male_div_sep", "A92": "female_div_sep_mar",
                            "A93": "male_single", "A94": "male_mar_wid", "A95": "female_single"},
    "Other_debtors": {"A101": "none", "A102": "co_applicant", "A103": "guarantor"},
    "Property": {"A121": "real_estate", "A122": "savings_insurance", "A123": "car_other",
                 "A124": "unknown_none"},
    "Other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "Housing": {"A151": "rent", "A152": "own", "A153": "for_free"},
    "Job": {"A171": "unemployed_unskilled_nonres", "A172": "unskilled_res",
            "A173": "skilled", "A174": "highly_qualified"},
    "Telephone": {"A191": "none", "A192": "yes"},
    "Foreign_worker": {"A201": "yes", "A202": "no"},
}
SEX = {"A91": "male", "A93": "male", "A94": "male", "A92": "female", "A95": "female"}


def load_raw() -> pd.DataFrame:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"Завантаження {URL}")
        urllib.request.urlretrieve(URL, RAW)
    return pd.read_csv(RAW, sep=r"\s+", header=None, names=COLUMNS)


def decode(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["Sex"] = df["personal_status_sex"].map(SEX)
    for col, mapping in DECODE.items():
        unknown = set(df[col]) - set(mapping)
        if unknown:
            raise ValueError(f"Невідомі коди в {col}: {unknown}")
        df[col] = df[col].map(mapping)
    df["Risk"] = df["Risk"].map({1: "good", 2: "bad"})
    return df


def inject_mcar(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(MCAR_SEED)
    out = df.copy()
    for col, share in MCAR_SHARES.items():
        idx = rng.choice(len(out), size=int(round(share * len(out))), replace=False)
        out[col] = out[col].astype(object)
        out.loc[out.index[idx], col] = np.nan
    return out


def main():
    clean = decode(load_raw())
    clean.to_csv(ROOT / "german_credit_clean.csv", index=False)
    noisy = inject_mcar(clean)
    noisy.to_csv(ROOT / "german_credit.csv", index=False)
    print(f"Записано {len(clean)} рядків. Частки пропусків (весь набір, довідково):")
    print(noisy[list(MCAR_SHARES)].isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
