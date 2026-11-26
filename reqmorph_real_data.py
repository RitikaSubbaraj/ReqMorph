"""
reqmorph_real_data.py
=====================
Grounds ReqMorph in REAL public procurement data.

Source: Karnataka Public Procurement Portal (kppp.karnataka.gov.in)
        via Vonter/karnataka-tenders, Open Database License (ODbL 1.0)
        ~93,775 real tender records.

REAL      : categories, departments, locations, contract values, titles,
            observed failure/re-tender rates
SIMULATED : the negotiation itself, reservation prices, specification
            bounds, supplier capability envelopes (never published)
"""

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

DATA_FILE = "karnataka_tenders.csv"
FAILURE_STATUSES = ["NO_BIDS_RECIEVED", "RETENDERED", "RECALLED"]


@dataclass
class RealTenderRecord:
    """A single real tender, used as the basis for a scenario."""
    tender_number: str
    title: str
    department: str
    location: str
    category: str
    estimated_value: float
    status: str


def load_real_tenders(path: str = DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", quotechar='"',
                     on_bad_lines="skip", low_memory=False)
    df["Estimated Value"] = pd.to_numeric(df["Estimated Value"], errors="coerce")
    return df


def failure_statistics(df: pd.DataFrame) -> Dict[str, float]:
    """Real observed procurement failure rates (empirical motivation)."""
    total = len(df)
    counts = df["Status"].value_counts().to_dict()
    no_bids = counts.get("NO_BIDS_RECIEVED", 0)
    retendered = counts.get("RETENDERED", 0)
    recalled = counts.get("RECALLED", 0)
    return {
        "total_tenders": total,
        "no_bids_received": no_bids,
        "no_bids_pct": round(no_bids / total * 100, 2),
        "retendered": retendered,
        "retendered_pct": round(retendered / total * 100, 2),
        "recalled": recalled,
        "recalled_pct": round(recalled / total * 100, 2),
        "total_failed_or_retried": no_bids + retendered + recalled,
        "total_failed_pct": round((no_bids + retendered + recalled) / total * 100, 2),
        "awarded": counts.get("AWARDED", 0),
    }


def category_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cat in df["Category"].dropna().unique():
        sub = df[df["Category"] == cat]
        failed = sub["Status"].isin(FAILURE_STATUSES).sum()
        rows.append({
            "category": cat,
            "n_tenders": len(sub),
            "failed_or_retried": int(failed),
            "failure_pct": round(failed / len(sub) * 100, 2),
            "median_value_inr": round(sub["Estimated Value"].median(), 0),
        })
    return pd.DataFrame(rows).sort_values("n_tenders", ascending=False)


def sample_real_tenders(
    df: pd.DataFrame,
    category: str = "GOODS",
    n: int = 10,
    min_value: float = 100_000,
    max_value: float = 50_000_000,
    seed: int = 42,
) -> List[RealTenderRecord]:
    """Sample real tenders in a sensible value band."""
    sub = df[
        (df["Category"] == category)
        & (df["Estimated Value"] >= min_value)
        & (df["Estimated Value"] <= max_value)
        & (df["Title"].notna())
    ].copy()

    sampled = sub.sample(n=min(n, len(sub)), random_state=seed)

    records = []
    for _, r in sampled.iterrows():
        records.append(RealTenderRecord(
            tender_number=str(r["Tender Number"]),
            title=str(r["Title"])[:110],
            department=str(r.get("Department", "n/a"))[:60],
            location=str(r.get("Location", "n/a"))[:40],
            category=str(r["Category"]),
            estimated_value=float(r["Estimated Value"]),
            status=str(r["Status"]),
        ))
    return records
