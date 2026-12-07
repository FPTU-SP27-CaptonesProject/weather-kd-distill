"""Shared CLI bootstrap for the distill scripts."""
from __future__ import annotations

import argparse

from wkd_data.config import add_common_args, resolve_config
from wkd_data.utils import seed_everything, setup_logging


def parse(doc: str, extra=None) -> dict:
    ap = add_common_args(argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter))
    if extra:
        extra(ap)
    args = ap.parse_args()
    setup_logging()
    cfg = resolve_config(args)
    seed_everything(int(cfg["seed"]))
    cfg["_args"] = vars(args)
    return cfg
