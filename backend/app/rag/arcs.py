"""Canonical arc order, used for the spoiler filter.

Every section in the knowledge base has a "Spoiler level" naming the latest arc
whose events it reveals. A reader who has seen up to arc N only gets chunks whose
spoiler index is <= N. "None" (index 0) means the section is spoiler-free.
"""
from __future__ import annotations

ARCS: list[tuple[str, str]] = [
    ("Romance Dawn", "East Blue"),
    ("Orange Town", "East Blue"),
    ("Syrup Village", "East Blue"),
    ("Baratie", "East Blue"),
    ("Arlong Park", "East Blue"),
    ("Loguetown", "East Blue"),
    ("Reverse Mountain", "Alabasta"),
    ("Whisky Peak", "Alabasta"),
    ("Little Garden", "Alabasta"),
    ("Drum Island", "Alabasta"),
    ("Alabasta", "Alabasta"),
    ("Jaya", "Sky Island"),
    ("Skypiea", "Sky Island"),
    ("Long Ring Long Land", "Water 7"),
    ("Water 7", "Water 7"),
    ("Enies Lobby", "Water 7"),
    ("Post-Enies Lobby", "Water 7"),
    ("Thriller Bark", "Thriller Bark"),
    ("Sabaody Archipelago", "Summit War"),
    ("Amazon Lily", "Summit War"),
    ("Impel Down", "Summit War"),
    ("Marineford", "Summit War"),
    ("Post-War", "Summit War"),
    ("Return to Sabaody", "Fish-Man Island"),
    ("Fish-Man Island", "Fish-Man Island"),
    ("Punk Hazard", "Dressrosa"),
    ("Dressrosa", "Dressrosa"),
    ("Zou", "Whole Cake Island"),
    ("Whole Cake Island", "Whole Cake Island"),
    ("Reverie", "Wano Country"),
    ("Wano Country", "Wano Country"),
    ("Egghead", "Final"),
    ("Elbaf", "Final"),
]

# 0 = spoiler-free; arcs are numbered from 1 in story order.
_INDEX = {name.lower(): i + 1 for i, (name, _) in enumerate(ARCS)}
_ALIASES = {"none": 0, "wano": _INDEX["wano country"], "sabaody": _INDEX["sabaody archipelago"],
            "drum": _INDEX["drum island"], "whole cake": _INDEX["whole cake island"]}
MAX_INDEX = len(ARCS)


def arc_index(name: str | None) -> int:
    """Map an arc name to its story position. Unknown names count as the latest arc,
    so an unrecognized spoiler tag is treated as a spoiler rather than leaked."""
    if not name:
        return 0
    key = name.strip().lower().removesuffix(" arc")
    if key in _INDEX:
        return _INDEX[key]
    if key in _ALIASES:
        return _ALIASES[key]
    return MAX_INDEX


def arc_list() -> list[dict]:
    return [{"index": i + 1, "name": name, "saga": saga} for i, (name, saga) in enumerate(ARCS)]
