"""Data loading. Enforces the leakage rule: a studio is only ever loaded with ONE design."""
import json
import os

import pandas as pd

SUPPORTED_DESIGNS = ["day_5050", "day_2of3", "week_pairs", "aa_day_5050"]
UNSUPPORTED_DESIGNS = {
    "slot_8020": "Only the at-risk badge is randomized; premiums and offers are not, and the spec "
                 "rejects forecast-only attribution for the unrandomized levers.",
    "customer_5050": "The spec randomizes prices by day (Assumption 1); a customer-level pricing test "
                     "is listed only as a future change, not specified.",
    "always_on": "Nothing is randomized; the spec rejects forecast-only (predicted vs. actual) attribution.",
}

SHARED = ["customers", "schedule", "bookings_history"]
SHARED_SMALL = ["calendar", "promo_log"]


def studios_table(root):
    return pd.read_csv(os.path.join(root, "studios.csv"))


def load_studio(root, sid, design=None):
    """Load studio `sid` shared files plus (optionally) exactly one design folder."""
    d = os.path.join(root, "studios", sid)
    with open(os.path.join(d, "studio.json")) as f:
        S = {"meta": json.load(f), "sid": sid, "design": design}
    for name in SHARED:
        S[name] = pd.read_csv(os.path.join(d, f"{name}.csv.gz"))
    for name in SHARED_SMALL:
        S[name] = pd.read_csv(os.path.join(d, f"{name}.csv"))
    if design is not None:
        dd = os.path.join(d, "designs", design)
        S["pilot"] = pd.read_csv(os.path.join(dd, "bookings_pilot.csv.gz"))
        for f in os.listdir(dd):
            key = f.split(".")[0]
            if key not in ("bookings_pilot", "transactions_pilot", "waitlist_pilot"):
                S[key] = pd.read_csv(os.path.join(dd, f))
    return S
