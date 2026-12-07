"""Data loading for the pilot benchmark (one design: pricer days vs normal days, 60/40 offer holdout)."""
import json
import os

import pandas as pd

SHARED = ["customers", "schedule", "bookings_history"]
SHARED_SMALL = ["calendar", "promo_log"]
PILOT = ["bookings_pilot", "day_assignments", "customer_assignments", "incentive_decisions", "price_decisions"]


def studios_table(root):
    return pd.read_csv(os.path.join(root, "studios.csv"))


def load_studio(root, sid, with_pilot=True):
    d = os.path.join(root, "studios", sid)
    with open(os.path.join(d, "studio.json")) as f:
        S = {"meta": json.load(f), "sid": sid}
    for name in SHARED:
        S[name] = pd.read_csv(os.path.join(d, f"{name}.csv.gz"))
    for name in SHARED_SMALL:
        S[name] = pd.read_csv(os.path.join(d, f"{name}.csv"))
    if with_pilot:
        for name in PILOT:
            ext = ".csv" if name == "day_assignments" else ".csv.gz"
            S[name] = pd.read_csv(os.path.join(d, "pilot", name + ext))
        S["pilot"] = S.pop("bookings_pilot")
    return S
