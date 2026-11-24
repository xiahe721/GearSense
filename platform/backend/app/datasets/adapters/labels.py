"""Guess labels and metadata from file names so import forms start filled in."""

from __future__ import annotations

import re
from pathlib import Path


def suggest_label(filename: str) -> str:
    value = filename.lower()
    rules = [
        (r"(?:^|[/_])chipped(?:[_./-]|$)", "chipped"),
        (r"(?:^|[/_])surface(?:[_./-]|$)", "surface"),
        (r"(?:^|[/_])miss(?:[_./-]|$)", "miss"),
        (r"(?:^|[/_])root(?:[_./-]|$)", "teeth_crack"),
        (r"teeth[_ -]?break[_ -]?and[_ -]?bearing[_ -]?(?:outer|inner)", None),
        (r"gear[_ -]?pitting", "gear_pitting"),
        (r"gear[_ -]?wear", "gear_wear"),
        (r"miss[_ -]?teeth|missing[_ -]?teeth", "miss_teeth"),
        (r"teeth[_ -]?break", "teeth_break"),
        (r"teeth[_ -]?crack|tooth[_ -]?crack|gear[_ -]?crack|root[_ -]?crack", "teeth_crack"),
        (r"bearing[_ -]?inner", "bearing_inner"),
        (r"bearing[_ -]?outer", "bearing_outer"),
        (r"pitting", "gear_pitting"),
        (r"wear", "gear_wear"),
        (r"tooth[_ -]?break|broken[_ -]?tooth", "teeth_break"),
        (r"inner[_ -]?race", "inner_race"),
        (r"outer[_ -]?race", "outer_race"),
        (r"healthy|normal|health", "normal"),
    ]
    for pattern, label in rules:
        if re.search(pattern, value):
            if label is not None:
                return label
            return re.search(r"teeth[_ -]?break[_ -]?and[_ -]?bearing[_ -]?(?:outer|inner)", value).group(0).replace("-", "_").replace(" ", "_")
    return ""

def suggest_labels(filename: str) -> list[str]:
    """Suggest every fault token present in a filename (MCC5 compound names).

    Unlike :func:`suggest_label`, which returns one legacy class string, this
    returns the atomic fault set so the multi-label import can offer
    ``teeth_break＋bearing_inner`` for a compound file.
    """
    value = filename.lower()
    rules = [
        (r"(?:^|[/_])chipped(?:[_./-]|$)", "chipped"),
        (r"(?:^|[/_])surface(?:[_./-]|$)", "surface"),
        (r"(?:^|[/_])root(?:[_./-]|$)", "teeth_crack"),
        (r"teeth[_ -]?break|tooth[_ -]?break|broken[_ -]?tooth", "teeth_break"),
        (r"teeth[_ -]?crack|tooth[_ -]?crack|gear[_ -]?crack|root[_ -]?crack", "teeth_crack"),
        (r"miss(?:ing)?[_ -]?teeth", "miss_teeth"),
        (r"gear[_ -]?pitting", "gear_pitting"),
        (r"gear[_ -]?wear", "gear_wear"),
        (r"pitting", "gear_pitting"),
        (r"wear", "gear_wear"),
        (r"bearing[_ -]?inner|inner[_ -]?race", "bearing_inner"),
        (r"bearing[_ -]?outer|outer[_ -]?race", "bearing_outer"),
    ]
    tokens = {label for pattern, label in rules if re.search(pattern, value)}
    return sorted(tokens, key=lambda token: (token.casefold(), token))

def suggest_metadata(filename: str) -> dict[str, str]:
    lower = filename.lower()
    result: dict[str, str] = {}
    mode = re.search(r"(?:^|_)(speed|torque)_circulation(?:_|$)", lower)
    severity = re.search(r"_([lmh])_(?:speed|torque)_", lower)
    rpm = re.search(r"(\d+)rpm", lower)
    load = re.search(r"(\d+)nm", lower)
    if mode: result["condition"] = mode.group(1) + "_circulation"
    if severity: result["severity"] = severity.group(1).upper()
    if rpm: result["speed_rpm"] = rpm.group(1)
    if load: result["load_nm"] = load.group(1)
    condition = re.search(r"(?:^|[/_])((?:20|30)_(?:0|2))(?:[._/-]|$)", lower)
    if condition:
        result["condition"] = condition.group(1)
        result.setdefault("speed_rpm", "1200" if condition.group(1).startswith("20_") else "1800")
        result.setdefault("load_nm", "0" if condition.group(1).endswith("_0") else "7.32")
        parent = Path(filename).parent.name
        result.setdefault("group", f"{parent}_{condition.group(1)}" if parent not in {"", "."} else condition.group(1))
    return result
