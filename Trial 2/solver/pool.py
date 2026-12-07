"""Leave-one-out pooling inputs: studio X's prior is learned from the OTHER studios' studio-only estimates."""
import numpy as np


def tag_indices(preps):
    fam = {f: i for i, f in enumerate(sorted({p["meta"]["family"] for p in preps}))}
    typ = {t: i for i, t in enumerate(sorted({p["meta"]["business_type"] for p in preps}))}
    cmean = float(np.mean([np.log2(p["meta"]["city_population"]) for p in preps]))
    return fam, typ, cmean


def pooled_inputs(prep, others, fam_idx, typ_idx, cmean):
    """Layer-1 data for studio `prep`: the other studios' (estimate, se, tags). X itself is never included."""
    assert all(o["sid"] != prep["sid"] for o in others), "leave-one-out violated"
    J = len(others)
    yth = np.array([o["contrast"]["alpha"] for o in others], float)
    sth = np.array([o["contrast"]["alpha_se"] for o in others], float)
    wth = (np.isfinite(yth) & np.isfinite(sth) & (sth > 0)).astype(float)
    a = dict(yth=np.where(wth > 0, yth, 0.0), sth=np.where(wth > 0, sth, 1.0), wth=wth,
             fam=np.array([fam_idx[o["meta"]["family"]] for o in others], "int64"),
             typ=np.array([typ_idx[o["meta"]["business_type"]] for o in others], "int64"),
             c=np.array([np.log2(o["meta"]["city_population"]) - cmean for o in others]),
             famX=np.array([fam_idx[prep["meta"]["family"]]], "int64"),
             typX=np.array([typ_idx[prep["meta"]["business_type"]]], "int64"),
             cX=np.array([np.log2(prep["meta"]["city_population"]) - cmean]))
    if prep["offers"] is not None:
        yph = np.array([o["offers"]["alpha"] if o["offers"] else np.nan for o in others], float)
        sph = np.array([o["offers"]["se"] if o["offers"] else np.nan for o in others], float)
        wph = (np.isfinite(yph) & np.isfinite(sph) & (sph > 0)).astype(float)
        a.update(yph=np.where(wph > 0, yph, 0.0), sph=np.where(wph > 0, sph, 1.0), wph=wph)
    return a, J
