"""
partition.py — Account generation, customer profiles, and bank partition lookups.

What this file does:
    Generates the synthetic account registry (account_id, bank_id, customer_segment)
    across the five uneven banks (Contract A) and builds per-account latent baseline
    spending/activity profiles used internally by genuine.py and fraud_scenarios.py
    without exposing synthetic generator parameters in accounts.csv.

Overall design:
    generate_accounts() creates the immutable account->bank mapping (Contract B)
    plus customer segments. generate_account_latents() derives per-account baseline
    amount_mu and tx_lambda from bank + segment + account noise using the shared RNG.
    Pure lookup helpers expose per-bank and cross-bank account lists.

Elements:
    generate_accounts(rng, n_accounts, cfg=None) -> pd.DataFrame
    generate_account_latents(accounts_df, rng, cfg=None) -> dict[str, dict]
    get_bank_accounts(accounts_df, bank_id) -> list[str]
    get_other_bank_accounts(accounts_df, bank_id) -> list[str]

Final output:
    accounts_df ([account_id, bank_id, customer_segment]) and in-memory latent
    profile map keyed by account_id.
"""

from typing import Optional
import numpy as np
import pandas as pd

from data.generators.config import (
    BANKS, CUSTOMER_SEGMENTS, SEGMENT_NAMES, TARGET_ACCOUNTS,
)


def generate_accounts(
    rng: np.random.Generator,
    n_accounts: int = TARGET_ACCOUNTS,
    cfg: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Generate the accounts table with fixed bank ownership and customer segments.

    Use:
        Produces accounts.csv consumed by Person 1 (feature baselines), Person 2
        (bank client partitioning), and Person 3 (database seeding/validation).
    How it works:
        1. Allocates accounts per bank using BANKS[bank]["share"]; last bank absorbs
           integer rounding remainder so total == n_accounts.
        2. Samples a customer_segment for each account using bank segment_weights.
        3. Prefixes account_id with optional cfg["population_tag"] when non-empty
           so disjoint populations never collide; preserves exact legacy IDs when empty.
        4. Shuffles rows deterministically with rng.
    Concepts:
        Contract A (uneven Non-IID bank sizes), Contract B (immutable bank ownership),
        FedShield Phase 1.3 (diverse customer profiles), population-disjoint isolation.
    Places used:
        data/generators/__main__.py, tests/unit/test_dataset_generation.py.
    Output:
        Before: empty state.
        After: pd.DataFrame([account_id, bank_id, customer_segment]) with n_accounts rows.
    """
    banks_cfg = cfg["banks"] if cfg else BANKS
    bank_names = list(banks_cfg.keys())
    seg_names = list(cfg["customer_segments"].keys()) if cfg else SEGMENT_NAMES
    prefixes = {"SBI": "SBI", "HDFC": "HDFC", "ICICI": "ICICI", "Axis": "AXIS", "Kotak": "KOTAK"}
    pop_tag = str(cfg.get("population_tag", "")).strip() if cfg else ""

    records: list[dict] = []
    remaining = n_accounts

    for i, bank in enumerate(bank_names):
        count = remaining if i == len(bank_names) - 1 else round(banks_cfg[bank]["share"] * n_accounts)
        remaining -= count
        prefix = prefixes.get(bank, bank.upper())
        id_prefix = f"{pop_tag}_{prefix}" if pop_tag else prefix
        seg_w = banks_cfg[bank].get("segment_weights", [1.0 / len(seg_names)] * len(seg_names))
        seg_w = np.array(seg_w, dtype=float)
        seg_w = seg_w / seg_w.sum()
        segs = rng.choice(seg_names, size=count, p=seg_w)
        for j in range(count):
            records.append({
                "account_id": f"{id_prefix}_{j + 1:06d}",
                "bank_id": bank,
                "customer_segment": str(segs[j]),
            })

    df = pd.DataFrame(records)
    perm = rng.permutation(len(df))
    return df.iloc[perm].reset_index(drop=True)


def generate_account_latents(
    accounts_df: pd.DataFrame,
    rng: np.random.Generator,
    cfg: Optional[dict] = None,
) -> dict:
    """
    Build per-account latent spending and frequency parameters (generator-internal only).

    Use:
        Gives every customer account an individualized normal spending baseline and
        activity rate so abnormal_spending is defined relative to the account's own
        behaviour while keeping latent parameters out of exported accounts.csv.
    How it works:
        For each account, shifts bank amount_mu by segment amount_mu_offset + N(0, 0.25)
        and scales bank tx_lambda by segment tx_rate_mult * Uniform(0.7, 1.3).
    Concepts:
        Hierarchical generative modelling (bank -> segment -> account heterogeneity).
    Places used:
        data/generators/__main__.py -> genuine.py & fraud_scenarios.py.
    Output:
        Before: accounts_df without latent parameters.
        After: dict {account_id: {"bank_id", "segment", "amount_mu", "tx_lambda"}}.
    """
    banks_cfg = cfg["banks"] if cfg else BANKS
    segs_cfg = cfg["customer_segments"] if cfg else CUSTOMER_SEGMENTS
    n = len(accounts_df)
    mu_noise = rng.normal(0.0, 0.25, size=n)
    rate_noise = rng.uniform(0.70, 1.30, size=n)

    latents: dict[str, dict] = {}
    for idx, row in enumerate(accounts_df.itertuples(index=False)):
        b_cfg = banks_cfg[row.bank_id]
        s_cfg = segs_cfg[row.customer_segment]
        latents[row.account_id] = {
            "bank_id": row.bank_id,
            "segment": row.customer_segment,
            "amount_mu": float(b_cfg["amount_mu"] + s_cfg["amount_mu_offset"] + mu_noise[idx]),
            "tx_lambda": max(2.0, float(b_cfg["tx_lambda"] * s_cfg["tx_rate_mult"] * rate_noise[idx])),
        }
    return latents


def get_bank_accounts(accounts_df: pd.DataFrame, bank_id: str) -> list:
    """
    Return all account_ids belonging to a given bank.

    Use:
        Fast lookup for per-bank sampling in genuine.py and fraud_scenarios.py.
    How it works:
        Filters accounts_df where bank_id matches and returns a Python list.
    Concepts:
        Contract B permanent account-to-bank ownership lookup.
    Places used:
        data/generators/genuine.py, data/generators/fraud_scenarios.py.
    Output:
        Before: accounts_df. After: list[str] of matching account_ids.
    """
    return accounts_df.loc[accounts_df["bank_id"] == bank_id, "account_id"].tolist()


def get_other_bank_accounts(accounts_df: pd.DataFrame, bank_id: str) -> list:
    """
    Return all account_ids whose bank differs from bank_id.

    Use:
        Cross-bank beneficiary sampling for genuine transfers and cross-bank fraud.
    How it works:
        Filters accounts_df where bank_id != given bank_id.
    Concepts:
        Contract C cross-bank interaction support.
    Places used:
        data/generators/genuine.py, data/generators/fraud_scenarios.py.
    Output:
        Before: accounts_df. After: list[str] of non-sender-bank account_ids.
    """
    return accounts_df.loc[accounts_df["bank_id"] != bank_id, "account_id"].tolist()
