"""Process-pool entry points (must live in an importable module for spawn)."""
import traceback


def _prep(args):
    root, sid = args
    from .pipeline import prepare
    try:
        return prepare(root, sid)
    except Exception as e:  # report and skip the studio rather than crash the run
        return dict(sid=sid, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc())


def _fit(job):
    import logging
    logging.getLogger("pymc").setLevel(logging.ERROR)
    from .pipeline import fit_studio
    try:
        return fit_studio(job)
    except Exception as e:
        return dict(sid=job[0]["sid"], error=f"{type(e).__name__}: {e}", tb=traceback.format_exc())
