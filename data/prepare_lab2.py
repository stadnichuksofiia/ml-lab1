"""Підготовка даних Лаби 2 (Fintech, German Credit + паралельні корпуси).

Вхід:
  data/german_credit.csv                 — з Лаби 1 (python data/prepare_data.py)
  data/raw/installments_payments.csv     — Home Credit Default Risk (Kaggle), завантажити вручну
  data/raw/cfpb_complaints.csv           — CFPB; якщо файла немає, завантажується через публічне API

Вихід (data/processed/):
  clients.csv   — German Credit + client_id + complaint_text (текст скарги)
  payments.csv  — історія платежів 1000 клієнтів Home Credit, client_id = рядок German Credit

З'єднання модальностей — ЗА ПОЗИЦІЄЮ (нативного ключа немає, ТЗ п. 3):
кожен корпус перемішується з фіксованим seed, i-й елемент корпусу -> i-й рядок German Credit.
Кожен текст і кожен клієнт Home Credit використовується РІВНО ОДИН раз (REFORMS 6b).
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW, PROC = ROOT / "raw", ROOT / "processed"
SEED = 42
N_CLIENTS = 1000

CFPB_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
CFPB_FILE = RAW / "cfpb_complaints.csv"
HC_FILE = RAW / "installments_payments.csv"
# Якщо в експорті немає поля наративу — текст збирається з цих полів (у цьому порядку)
TEXT_FIELDS = ["product", "Sub-product", "Issue", "Sub-issue", "Company public response"]
HC_COLS = ["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
           "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]


# --- текст: CFPB ------------------------------------------------------------
def fetch_cfpb(n: int = N_CLIENTS, page: int = 100) -> pd.DataFrame:
    """Останні n скарг (з текстом і без — порожні тексти лишаються як є)."""
    rows = []
    for frm in range(0, n, page):
        q = urllib.parse.urlencode({"size": page, "frm": frm, "no_aggs": "true",
                                    "sort": "created_date_desc"})
        req = urllib.request.Request(f"{CFPB_URL}?{q}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
        hits = data["hits"]["hits"] if isinstance(data, dict) else data
        for h in hits:
            s = h.get("_source", h)
            rows.append({"complaint_id": s.get("complaint_id"),
                         "date_received": s.get("date_received"),
                         "product": s.get("product"),
                         "complaint_text": s.get("complaint_what_happened") or ""})
        print(f"  CFPB: {len(rows)} скарг")
        time.sleep(0.3)
    return pd.DataFrame(rows).head(n)


def load_cfpb() -> pd.DataFrame:
    if not CFPB_FILE.exists():
        print("Завантаження скарг CFPB через API…")
        RAW.mkdir(parents=True, exist_ok=True)
        try:
            fetch_cfpb().to_csv(CFPB_FILE, index=False)
        except Exception as exc:
            raise RuntimeError(
                f"API CFPB недоступне ({exc}). Альтернатива: на "
                "https://www.consumerfinance.gov/data-research/consumer-complaints/search/ "
                "увімкніть фільтр 'Has narrative', експортуйте CSV і збережіть як "
                "data/raw/cfpb_complaints.csv"
            ) from exc
    df = pd.read_csv(CFPB_FILE)
    if "Date received" in df.columns:                                         # CSV-експорт сайту
        df = df.rename(columns={"Date received": "date_received", "Product": "product"})
        df["date_received"] = df["date_received"].astype(str).str[:10]
    if "complaint_text" not in df.columns and "Consumer complaint narrative" in df.columns:
        df = df.rename(columns={"Consumer complaint narrative": "complaint_text"})
    if "complaint_text" not in df.columns:
        # Експорт без наративу: текст скарги = короткі текстові поля CFPB, склеєні в речення.
        fields = [c for c in TEXT_FIELDS if c in df.columns]
        df["complaint_text"] = df[fields].apply(
            lambda r: ". ".join(str(v) for v in r if pd.notna(v) and str(v).strip()), axis=1)
    return df


# --- сигнал / платежі: Home Credit -------------------------------------------
def load_home_credit() -> pd.DataFrame:
    if not HC_FILE.exists():
        raise FileNotFoundError(
            f"Немає {HC_FILE}. Завантажте installments_payments.csv з "
            "https://www.kaggle.com/competitions/home-credit-default-risk/data "
            "(потрібен вхід у Kaggle і прийняття правил змагання) і покладіть у data/raw/."
        )
    rng = np.random.default_rng(SEED)
    first = pd.read_csv(HC_FILE, usecols=["SK_ID_CURR"], nrows=200_000)
    pool = np.sort(first["SK_ID_CURR"].unique())
    chosen = set(rng.choice(pool, size=N_CLIENTS, replace=False).tolist())
    parts = [ch[ch["SK_ID_CURR"].isin(chosen)]
             for ch in pd.read_csv(HC_FILE, usecols=HC_COLS, chunksize=500_000)]
    pay = pd.concat(parts, ignore_index=True)
    order = rng.permutation(sorted(chosen))
    pay["client_id"] = pay["SK_ID_CURR"].map({sk: i for i, sk in enumerate(order)})
    pay["DELAY"] = pay["DAYS_ENTRY_PAYMENT"] - pay["DAYS_INSTALMENT"]          # >0 — прострочка
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pay["AMT_PAYMENT"] / pay["AMT_INSTALMENT"]
    pay["PAY_RATIO"] = ratio.where(np.isfinite(ratio))                         # 0/0 -> NaN
    return pay


def main():
    import sys

    PROC.mkdir(parents=True, exist_ok=True)
    if "--payments-only" in sys.argv:
        # Лише вибірка 1000 клієнтів із великого файла Home Credit -> невеликий payments.csv
        pay = load_home_credit()
        pay.to_csv(PROC / "payments.csv", index=False)
        print(f"payments.csv: {pay.shape} -> {PROC / 'payments.csv'}")
        return
    if (PROC / "payments.csv").exists() and not HC_FILE.exists():
        pay = pd.read_csv(PROC / "payments.csv")       # уже підготовлена вибірка
    else:
        pay = None
    german = pd.read_csv(ROOT / "german_credit.csv")
    german.insert(0, "client_id", np.arange(len(german)))

    cfpb = load_cfpb()
    cfpb = cfpb.sample(frac=1.0, random_state=SEED).reset_index(drop=True).head(len(german))
    german["complaint_text"] = cfpb["complaint_text"].fillna("").astype(str).str.strip().replace("", np.nan)

    if pay is None:
        pay = load_home_credit()
        pay.to_csv(PROC / "payments.csv", index=False)
    german.to_csv(PROC / "clients.csv", index=False)

    n_empty_text = int(german["complaint_text"].isna().sum())
    no_pay = len(set(german["client_id"]) - set(pay["client_id"]))
    print(f"clients: {german.shape}, порожніх текстів: {n_empty_text}")
    print(f"payments: {pay.shape}, клієнтів без платежів: {no_pay}")
    (PROC / "prep_audit.json").write_text(json.dumps({
        "n_clients": int(len(german)), "n_payments": int(len(pay)),
        "n_empty_text": n_empty_text, "n_clients_without_payments": int(no_pay),
        "cfpb_date_min": str(cfpb["date_received"].min()) if "date_received" in cfpb else None,
        "cfpb_date_max": str(cfpb["date_received"].max()) if "date_received" in cfpb else None,
    }, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
