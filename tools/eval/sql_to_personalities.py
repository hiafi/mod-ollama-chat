#!/usr/bin/env python3
"""Turn the personality INSERT rows in the module's SQL into the TOML file run_eval.py reads.

    sql_to_personalities.py data/sql/characters/base/2025_05_31_personality_template.sql > personalities.toml

Reads ``('KEY', 'prompt'[, manual_only[, 'style', 'interests', 'keywords', weight]]),`` tuples (SQL '' escapes a
quote, \\ a backslash). Output is one ``KEY = "text"`` line per row, or an inline table for a row that uses more than
the prompt, which is the format of --personalities.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from personalities import Personality   # noqa: E402

_STR = r"'((?:[^']|'')*)'\s*"
# ('KEY', 'prompt'[, manual_only[, 'style', 'interests', 'keywords', weight]])
ROW = re.compile(rf"\(\s*{_STR},\s*{_STR}(?:,\s*(\d+)\s*(?:,\s*{_STR},\s*{_STR},\s*{_STR},\s*(\d+)\s*)?)?\)")


def parse_rows(sql: str) -> list[tuple[str, Personality]]:
    rows = []
    for key, prompt, manual, style, interests, keywords, weight in ROW.findall(sql):
        words = tuple(w.strip() for w in _unescape(keywords).split(",") if w.strip())
        rows.append((_unescape(key), Personality(_unescape(prompt), manual == "1", _unescape(style),
                                                 _unescape(interests), words, int(weight or 100))))
    return rows


def _unescape(s: str) -> str:
    return re.sub(r"''|\\\\", lambda m: "'" if m.group() == "''" else "\\", s)


_TOML_ESC = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}


def toml_string(s: str) -> str:
    return '"' + "".join(_TOML_ESC.get(c) or (f"\\u{ord(c):04x}" if ord(c) < 0x20 or ord(c) == 0x7F else c)
                         for c in s) + '"'


def to_toml(rows: list[tuple[str, Personality]]) -> str:
    lines = ["# Personality prompts: KEY = \"prompt text\". A key the module never assigns at random is written",
             "# KEY = { prompt = \"prompt text\", manual_only = true }; see eval/README.md for the split form."]
    for key, p in rows:
        fields = []
        if p.style:
            fields.append(f"style = {toml_string(p.style)}")
        if p.interests:
            fields.append(f"interests = {toml_string(p.interests)}")
        if p.keywords:
            fields.append("keywords = [" + ", ".join(toml_string(k) for k in p.keywords) + "]")
        if p.weight != 100:
            fields.append(f"weight = {p.weight}")
        if p.manual_only:
            fields.append("manual_only = true")
        if p.prompt != p.style or not p.style:
            fields.insert(0, f"prompt = {toml_string(p.prompt)}")
        lines.append(f"{key} = {toml_string(p.prompt)}" if fields == [f"prompt = {toml_string(p.prompt)}"]
                     else f"{key} = {{ " + ", ".join(fields) + " }")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    rows: list[tuple[str, Personality]] = []
    for path in argv[1:]:
        with open(path, encoding="utf-8") as fh:
            rows += parse_rows(fh.read())
    sys.stdout.write(to_toml(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
