"""Load a --personalities TOML file: KEY -> Personality.

Three value forms are accepted::

    CASUAL = "Relaxed, types in lowercase..."                                  # one prompt, always sent whole
    GLITCHED_AI = { prompt = "Respond in fragmented...", manual_only = true }  # inline table
    CHEF = { style = "Friendly, plain lowercase", interests = "cooking and fishing",
             keywords = ["cook", "recipe"], weight = 100 }                     # split (one line in TOML)

A split personality sends ``style`` every time and ``interests`` only when the message contains one of the
``keywords``, or now and then at random. ``prompt`` may be left out: it is then the style (the text a module build
without the split uses). ``weight`` is the share in the random assignment to bots, 100 when left out.

The old trailing ``# manual_only`` comment is invisible to a TOML parser and is not read.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import NamedTuple


class Personality(NamedTuple):
    prompt: str
    manual_only: bool = False
    style: str = ""
    interests: str = ""
    keywords: tuple[str, ...] = ()
    weight: int = 100

    @property
    def is_split(self) -> bool:
        return bool(self.style or self.interests or self.keywords) or self.weight != 100


Personalities = dict[str, Personality]
_FIELDS = {"prompt", "manual_only", "style", "interests", "keywords", "weight"}


def _parse_table(value: dict, name: str) -> Personality:
    unknown = sorted(set(value) - _FIELDS)
    if unknown:
        raise ValueError(f"{name} has unknown field(s): {', '.join(unknown)}")
    for key in ("prompt", "style", "interests"):
        if key in value and not isinstance(value[key], str):
            raise ValueError(f"{name}: '{key}' must be a string")
    style = value.get("style", "")
    prompt = value.get("prompt", style)
    if not prompt:
        raise ValueError(f"{name} is a table without 'prompt' or 'style'")
    manual = value.get("manual_only", False)
    if not isinstance(manual, bool):
        raise ValueError(f"{name}: 'manual_only' must be true or false")
    keywords = value.get("keywords", [])
    if not isinstance(keywords, list) or not all(isinstance(k, str) and k.strip() and "," not in k for k in keywords):
        raise ValueError(f"{name}: 'keywords' must be a list of words without commas")
    weight = value.get("weight", 100)
    if isinstance(weight, bool) or not isinstance(weight, int) or weight < 0:
        raise ValueError(f"{name}: 'weight' must be a whole number of 0 or more")
    if (value.get("interests") or keywords) and not style:
        raise ValueError(f"{name}: 'interests' and 'keywords' need a 'style'")
    return Personality(prompt, manual, style, value.get("interests", ""), tuple(k.strip() for k in keywords), weight)


def parse_personalities(data: dict, where: str = "personalities") -> Personalities:
    out: Personalities = {}
    for key, value in data.items():
        if isinstance(value, str):
            out[key] = Personality(value)
        elif isinstance(value, dict):
            out[key] = _parse_table(value, f"{where}: personality '{key}'")
        else:
            raise ValueError(f"{where}: personality '{key}' must be a string or a table with 'prompt', "
                             f"not {type(value).__name__}")
    return out


def load_personalities(path: Path) -> Personalities:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return parse_personalities(data, str(path))


def describe(p: Personality) -> str:
    """One line for the eval report."""
    if not p.style:
        return p.prompt
    return p.style + (f" _Interests:_ {p.interests}" if p.interests else "")
