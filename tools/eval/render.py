"""Prompt renderer: builds the text the module would send, from a config and a case.

Mirrors, function by function:

* reply  - ``GenerateBotPrompt``            (src/mod-ollama-chat_handler.cpp)
           ``GetBotHistoryPrompt``           (same file)
           ``GetSentimentPromptAddition``    (src/mod-ollama-chat_sentiment.cpp)
* random - ``BuildRandomChatterPrompt``      (src/mod-ollama-chat_random.cpp)
           the topic text (``Topics_Pick``)  (src/mod-ollama-chat_topics.cpp)
* the personality text (``BuildPersonalityText``, src/mod-ollama-chat_personality.cpp) and the length hint
  (``BuildLengthHint``, src/mod-ollama-chat_style.cpp)
* opener, reaction - ``AskOpener`` and ``AskReaction`` (src/mod-ollama-chat_rooms.cpp)
* event  - ``OllamaBotEventChatter::BuildPrompt`` (src/mod-ollama-chat_events.cpp)

Anything the C++ reads from a live ``Player`` comes from the case file instead.
"""

from __future__ import annotations

import hashlib
import random
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from build_conf import ALLOWED_PLACEHOLDERS, parse_template
from personalities import Personality
from rag import RagSystem


class CaseError(Exception):
    """A case (or the config) cannot be rendered. Fatal for the run: fix the input."""


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


MISSING = _Missing()
FORMAT_ERROR = "[Format Error]"


# ---------------------------------------------------------------------------
# Config access, with the C++ defaults for keys the .dist might not carry
# ---------------------------------------------------------------------------


class Config:
    def __init__(self, values: Mapping[str, str]):
        self.values = dict(values)

    def raw(self, key: str, default: str | None = None) -> str:
        v = self.values.get("OllamaChat." + key)
        if v is None:
            if default is None:
                raise CaseError(f"config key OllamaChat.{key} is missing from the .dist")
            return default
        return v

    def text(self, key: str, default: str | None = None) -> str:
        return self.raw(key, default)

    def boolean(self, key: str, default: bool) -> bool:
        # AzerothCore StringTo<bool>: 1/y/on/yes/true and 0/n/off/no/false; anything else -> the default
        v = (self.values.get("OllamaChat." + key) or "").strip().lower()
        if v in ("1", "y", "on", "yes", "true"):
            return True
        if v in ("0", "n", "off", "no", "false"):
            return False
        return default

    def integer(self, key: str, default: int) -> int:
        v = self.values.get("OllamaChat." + key)
        if v is None or v.strip() == "":
            return default
        try:
            return int(float(v))
        except ValueError:
            return default

    def number(self, key: str, default: float) -> float:
        v = self.values.get("OllamaChat." + key)
        if v is None or v.strip() == "":
            return default
        try:
            return float(v)
        except ValueError:
            return default

    def pipe_list(self, key: str) -> list[str]:
        """std::getline split on '|', empty tokens dropped, NOT trimmed (config.cpp variations)."""
        return [t for t in self.values.get("OllamaChat." + key, "").split("|") if t]

    def env_list(self, key: str) -> list[str]:
        """LoadEnvCommentVector: split on '|', trimmed, empties dropped."""
        return [t.strip(" \t\r\n") for t in self.values.get("OllamaChat." + key, "").split("|")
                if t.strip(" \t\r\n")]


# C++ fallbacks (config.cpp) used when the config value is empty.
DEFAULT_MEMORY_TEMPLATE = " Things you remember:\n{memories}"
DEFAULT_RELATIONSHIP_TEMPLATE = " How you feel about people you know:\n{relationships}"
DEFAULT_SENTIMENT_TEMPLATE = ("Your relationship sentiment with {player_name} is {sentiment_value} "
                              "(0.0=hostile, 0.5=neutral, 1.0=friendly). Use this to guide your tone and response.")


# ---------------------------------------------------------------------------
# fmt::vformat equivalent
# ---------------------------------------------------------------------------


def f32_repr(x: float) -> str:
    """How fmt prints a float: shortest text that round-trips as float32.

    {fmt} writes the shortest round-trip digits in fixed notation when the decimal
    exponent E of the first digit satisfies -4 <= E < 16, otherwise in scientific
    notation (``1e+16``, ``1e-05``). Integral values print without ``.0``.
    """
    packed = struct.unpack("f", struct.pack("f", float(x)))[0]
    if packed != packed or packed in (float("inf"), float("-inf")):
        return {"nan": "nan", "inf": "inf", "-inf": "-inf"}[repr(packed)]
    if packed == 0:
        return "-0" if str(packed).startswith("-") else "0"
    for digits in range(1, 10):
        sci = f"{packed:.{digits - 1}e}"
        if struct.unpack("f", struct.pack("f", float(sci)))[0] == packed:
            break
    mantissa, _, exp_text = sci.partition("e")
    exponent = int(exp_text)
    if not -4 <= exponent < 16:
        return sci
    sign = "-" if mantissa.startswith("-") else ""
    digit_str = mantissa.lstrip("-").replace(".", "")
    if exponent >= 0:
        int_part = digit_str[: exponent + 1].ljust(exponent + 1, "0")
        frac_part = digit_str[exponent + 1:]
    else:
        int_part = "0"
        frac_part = "0" * (-exponent - 1) + digit_str
    frac_part = frac_part.rstrip("0")
    return sign + int_part + ("." + frac_part if frac_part else "")


def _stringify(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f32_repr(v)
    return str(v)


def safe_format(template: str, args: Mapping[str, Any], where: str) -> str:
    """SafeFormat. ``args`` holds every name the C++ call site passes; MISSING values are case gaps."""
    tokens, errors = parse_template(template)
    if errors:
        return FORMAT_ERROR
    out: list[str] = []
    for tok in tokens:
        if tok.kind == "lit":
            out.append(tok.text)
            continue
        if tok.text not in args:
            return FORMAT_ERROR           # unknown {name}: fmt throws, SafeFormat returns this
        value = args[tok.text]
        if value is MISSING:
            raise CaseError(f"{where}: placeholder {{{tok.text}}} needs a value the case does not provide")
        if tok.spec:
            try:
                out.append(format(value, tok.spec))
            except (ValueError, TypeError):
                return FORMAT_ERROR
        else:
            out.append(_stringify(value))
    return "".join(out)


# ---------------------------------------------------------------------------
# Case access
# ---------------------------------------------------------------------------


class CaseView:
    def __init__(self, case: Mapping[str, Any], cid: str):
        self.case = case
        self.id = cid
        # Sweep mode renders one case once per personality; the key joins the seed so baseline and
        # candidate still get the same dice for the same (case, key, sample).
        salt = case.get("_seed_salt")
        self.seed = f"{cid}|{salt}" if salt else cid

    def section(self, name: str) -> Mapping[str, Any]:
        sec = self.case.get(name)
        if not isinstance(sec, dict):
            raise CaseError(f"case '{self.id}': needs a [{name}] table")
        return sec

    def args(self, section: str, names: list[str], prefix: str, *, optional: bool = False) -> dict[str, Any]:
        sec = self.case.get(section)
        sec = sec if isinstance(sec, dict) else {}
        out: dict[str, Any] = {}
        for n in names:
            out[prefix + n] = sec.get(n, MISSING)
        return out


def rng_for(case_id: str, sample: int, purpose: str) -> random.Random:
    """Seeded by case id + sample index (+ what it is used for), identical for baseline and candidate."""
    digest = hashlib.sha256(f"{case_id}|{sample}|{purpose}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# ---------------------------------------------------------------------------
# Optional blocks
# ---------------------------------------------------------------------------

_GESTURE_SAMPLES = [
    ["wave", "bow", "salute", "greet", "thank"],
    ["nod", "no", "shrug", "disagree", "doubt"],
    ["laugh", "chuckle", "giggle", "cheer", "applaud"],
    ["cry", "mourn", "plead", "cower", "blush"],
    ["angry", "growl", "roar", "taunt", "rude"],
    ["ponder", "confused", "curious", "point", "gasp"],
    ["pray", "drink", "flex", "victory", "toast"],
]


def build_gesture_prompt(cfg: Config, rng: random.Random) -> str:
    """Expression_BuildGesturePrompt. Same logic; the dice come from a seeded RNG, not urand."""
    if not cfg.boolean("EnableBotEmotes", True) or cfg.integer("GestureChance", 40) <= 0:
        return ""
    if rng.randint(1, 100) > cfg.integer("GestureChance", 40):
        return ""
    order = list(range(len(_GESTURE_SAMPLES)))
    for i in range(len(order) - 1, 0, -1):
        j = rng.randint(0, i)
        order[i], order[j] = order[j], order[i]
    take = min(4, len(order))
    tags = ""
    for i in range(take):
        bucket = _GESTURE_SAMPLES[order[i]]
        name = bucket[rng.randint(0, len(bucket) - 1)]
        if tags:
            tags += " or " if i + 1 == take else ", "
        tags += f"[emote:{name}]"
    return (" You may end your reply with a single gesture tag such as " + tags +
            " when one genuinely fits -- any common emote name works. Omit it otherwise.")


def estimate_tokens(text: str) -> int:
    return (len(text.encode("utf-8")) + 3) // 4


def build_memory_section(cfg: Config, view: CaseView, *, about_name: str | None) -> str:
    """Memory_BuildPromptSection. The case supplies ``memories`` and ``relationships`` (both optional)."""
    if not cfg.boolean("Memory.Enable", True):
        return ""
    memories = view.case.get("memories") or []
    relationships = view.case.get("relationships") or []
    if not memories and not relationships:
        return ""          # no per-bot state: the C++ returns ""
    out = ""

    if cfg.boolean("Relationship.Enable", True) and relationships:
        rels = [r for r in relationships if r.get("description")]
        # whoever we are talking to first; the rest keep the order given (newest first by convention)
        rels.sort(key=lambda r: 0 if about_name and r.get("name") == about_name else 1)
        max_rel = cfg.integer("Relationship.MaxPerPrompt", 3)
        lines = ""
        taken = 0
        for r in rels:
            if max_rel > 0 and taken >= max_rel:
                break
            lines += f" - {r['name']}: {r['description']}\n"
            taken += 1
        tpl = cfg.text("Relationship.PromptTemplate", "") or DEFAULT_RELATIONSHIP_TEMPLATE
        if lines:
            out += safe_format(tpl, {"relationships": lines}, f"case '{view.id}' Relationship.PromptTemplate")

    tpl = cfg.text("Memory.PromptTemplate", "") or DEFAULT_MEMORY_TEMPLATE
    if memories:
        ordered = sorted(memories, key=lambda m: -int(m.get("importance", 0)))
        budget = cfg.integer("Memory.PromptTokenBudget", 400)
        used = 0
        lines = ""
        for m in ordered:
            cost = estimate_tokens(m["text"]) + 4
            if budget > 0 and used + cost > budget:
                continue
            lines += f" - {m['text']}\n"
            used += cost
        if lines:
            out += safe_format(tpl, {"memories": lines}, f"case '{view.id}' Memory.PromptTemplate")
    return out


def build_roleplay_voice(cfg: Config, view: CaseView) -> str:
    if not cfg.boolean("Roleplay.Enable", False):
        return ""
    voice = view.case.get("roleplay_voice")
    if not isinstance(voice, str):
        raise CaseError(f"case '{view.id}': Roleplay.Enable is on, so the case must give the text the "
                        f"module would append as roleplay_voice (not re-implemented here)")
    return voice


# Bot actions (OllamaActions_BuildPromptSection, src/mod-ollama-chat_actions.cpp). The live checks (same group,
# class, spell known and ready, reagents, range, cooldowns) cannot run here, so the case lists the verbs those checks
# would leave on the menu as ``actions`` (in any order; the menu keeps the module's order).
ACTION_VERB_ORDER = ("water", "food", "healthstone", "soulstone", "buff", "summon")
DEFAULT_ACTIONS_TEMPLATE = (" You can do these things for {player_name} right now: {bot_actions}. If they ask you for "
                            "one of them, reply with a short line and end it with that tag. Use a tag only when "
                            "asked, and at most one.")
DEFAULT_ACTION_TEXT = {
    "water": "conjure water and trade it to them",
    "food": "conjure food and trade it to them",
    "healthstone": "make a healthstone and trade it to them",
    "soulstone": "put a soulstone on them",
    "buff": "cast {spell_name} on them",
    "summon": "summon {target_name} here",
}
DEFAULT_SUMMON_SELF = "summon you here"
DEFAULT_SUMMON_NONE = "You cannot do the summon they are asking for right now, because {reason}."
# Actions.SummonWhy.*, as kSummonWhy in config.cpp
DEFAULT_SUMMON_WHY = {
    "Cooldown": "you started a summon only a moment ago",
    "Busy": "you are still busy with something the group asked for",
    "Combat": "you are in combat",
    "Dead": "you are dead",
    "Travel": "you are traveling yourself",
    "Place": "nobody can be summoned into a battleground or arena",
    "NoWay": "you know no summoning spell and there is no meeting stone near you",
    "StoneLevel": "the level is too low for the meeting stone here",
    "StoneHelper": "nobody close by is free to click the portal",
    "RitualCooldown": "your Ritual of Summoning is still on cooldown",
    "RitualCost": "you do not have the mana for Ritual of Summoning",
    "RitualHelpers": "the ritual takes two other people who are free and near you",
    "NobodyFar": "everyone in the group is already close by",
    "TargetSelf": "you cannot summon yourself",
    "TargetOffline": "{target_name} is offline",
    "TargetLoading": "{target_name} is on a loading screen",
    "TargetNotInGroup": "{target_name} is not in the group",
    "TargetDead": "{target_name} is dead",
    "TargetCombat": "{target_name} is in combat",
    "TargetFlight": "{target_name} is on a flight",
    "TargetPending": "{target_name} already has a summon waiting",
    "TargetNear": "{target_name} is already close by",
    "TargetWithAsker": "{target_name} is already with {player_name}",
    "TargetInstance": "{target_name} is not allowed into this instance",
}
DEFAULT_SUMMON_KEYWORDS = "summon,summ,sum me,port me"
ACTION_CHANNELS = ("party", "raid", "whisper")


def asks_for_summon(cfg: Config, message: str) -> bool:
    """OllamaActions_MessageVerbs for summon: a keyword stands alone in the line, any case, optional plural s."""
    words = [w.strip() for w in cfg.text("Actions.Keywords.Summon", DEFAULT_SUMMON_KEYWORDS).split(",")]
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(w)}s?(?![A-Za-z0-9])", message, re.IGNORECASE)
               for w in words if w)


def build_action_section(cfg: Config, view: CaseView, player_name: Any, bot_name: Any) -> str:
    where = f"case '{view.id}'"
    if not cfg.boolean("Actions.Enable", False):
        return ""
    template = cfg.text("Actions.PromptTemplate", DEFAULT_ACTIONS_TEMPLATE)
    if not template:
        return ""
    if view.case.get("channel", "say") not in ACTION_CHANNELS:
        return ""
    # CheckPair: only a real player in the bot's own group gets a menu (a stranger's whisper does not)
    if not view.case.get("same_group", True):
        return ""
    verbs = view.case.get("actions") or []
    unknown = [v for v in verbs if v not in ACTION_VERB_ORDER]
    if unknown:
        raise CaseError(f"{where}: unknown action verb(s) {unknown}; known: {list(ACTION_VERB_ORDER)}")
    parts: list[str] = []
    for verb in ACTION_VERB_ORDER:
        if verb not in verbs:
            continue
        key = "Actions.Text." + verb.capitalize()
        text = cfg.text(key, DEFAULT_ACTION_TEXT[verb])
        if verb == "summon":
            # SummonMenu: one entry per group member who can be summoned (the case lists them), at most four
            targets = view.case.get("summon_targets") or []
            if not targets:
                raise CaseError(f"{where}: offers summon, so it needs summon_targets (the names on the menu)")
            own_text = cfg.text("Actions.Text.SummonSelf", DEFAULT_SUMMON_SELF)
            for name in targets[:4]:
                asker = str(name).lower() == str(player_name).lower()
                entry = safe_format(own_text if asker else text, {"target_name": name},
                                    f"{where} Actions.Text.Summon{'Self' if asker else ''}") if text else ""
                if entry:
                    parts.append(f"[do:summon {name}] {entry}")
            continue
        if verb == "buff":
            spell = view.case.get("buff_spell")
            if not isinstance(spell, str) or not spell:
                raise CaseError(f"{where}: offers buff, so it needs buff_spell (the buff the bot would cast)")
            text = safe_format(text, {"spell_name": spell}, f"{where} Actions.Text.Buff")
        if not text:
            continue
        parts.append(f"[do:{verb}] {text}")
    # NoSummonLine: the message asks for a summon that is not on the menu. ``summon_why`` names the reason the live
    # checks would find and ``summon_about`` whom it is about (default: the player asking).
    none_text = ""
    why = view.case.get("summon_why")
    if why is not None:
        if why not in DEFAULT_SUMMON_WHY:
            raise CaseError(f"{where}: unknown summon_why '{why}'; known: {list(DEFAULT_SUMMON_WHY)}")
        reason = cfg.text(f"Actions.SummonWhy.{why}", DEFAULT_SUMMON_WHY[why])
        none_text = cfg.text("Actions.Text.SummonNone", DEFAULT_SUMMON_NONE)
        if (reason and none_text and cfg.text("Actions.Text.Summon", DEFAULT_ACTION_TEXT["summon"])
                and asks_for_summon(cfg, str(view.case.get("message", "")))):
            about = view.case.get("summon_about") or player_name
            reason = safe_format(reason, {"target_name": about, "player_name": player_name},
                                 f"{where} Actions.SummonWhy.{why}")
            none_text = safe_format(none_text, {"reason": reason}, f"{where} Actions.Text.SummonNone")
            if none_text and not none_text[0].isspace():
                none_text = " " + none_text
        else:
            none_text = ""
    if not parts:
        return none_text
    section = safe_format(template, {"bot_actions": "; ".join(parts), "player_name": player_name,
                                     "bot_name": bot_name}, f"{where} Actions.PromptTemplate")
    if section and not section[0].isspace():
        section = " " + section
    return section + none_text


def contains_keyword(text: str, keywords) -> bool:
    """ContainsKeyword (personality.cpp): the keyword stands alone, any case, optional plural s."""
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(k)}s?(?![A-Za-z0-9])", text, re.IGNORECASE)
               for k in keywords if k)


QUESTION_WORDS = ("how", "where", "what", "whats", "wheres", "who", "whos", "when", "why", "which", "anyone know")


def looks_like_question(message: str) -> bool:
    return "?" in message or contains_keyword(message, QUESTION_WORDS)


def build_length_hint(cfg: Config, view: "CaseView", sample: int, kind: str, message: str = "") -> str:
    """BuildLengthHint (style.cpp). ``kind`` is Reply, Opener or Reaction."""
    if not cfg.boolean("LengthHint.Enable", False):
        return ""
    stock = {"Reply": "35,45,20", "Opener": "0,60,40", "Reaction": "70,30,0"}[kind]
    try:
        brief, medium, full = (int(w) for w in cfg.text("LengthHint." + kind, stock).split(","))
    except ValueError:
        brief, medium, full = (int(w) for w in stock.split(","))
    if message and looks_like_question(message):
        brief = 0
    total = brief + medium + full
    if not total:
        return ""
    roll = rng_for(view.seed, sample, "length").randint(1, total)
    name = "Short" if roll <= brief else "Medium" if roll <= brief + medium else "Long"
    text = cfg.text(f"LengthHint.{name}Text", "")
    return " " + text if text else ""


def build_personality_text(cfg: Config, view: "CaseView", sample: int, p: Personality, topic: str,
                           interest_chance: int | None = None) -> str:
    """BuildPersonalityText (personality.cpp): the style, plus the interests on a keyword or a roll."""
    if not p.style:
        return p.prompt
    chance = cfg.integer("Personality.InterestChance", 17) if interest_chance is None else interest_chance
    template = cfg.text("Personality.InterestTemplate", " You like to talk about {interests}.")
    if p.interests and template and (contains_keyword(topic, p.keywords)
                                     or rng_for(view.seed, sample, "interest").randint(1, 100) <= chance):
        return p.style + safe_format(template, {"interests": p.interests}, "Personality.InterestTemplate")
    return p.style


def personality_for(cfg: Config, view: CaseView, personalities: Mapping[str, Any], sample: int = 0,
                    topic: str = "", interest_chance: int | None = None) -> tuple[str, str]:
    """(personality name, personality text) as GetBotPersonality + BuildPersonalityText give them. ``personalities``
    maps a key to a Personality or to its plain prompt. ``topic`` is the text the interest keywords are looked up in."""
    default_prompt = cfg.text("DefaultPersonalityPrompt", "")
    if not cfg.boolean("EnableRPPersonalities", False):
        name = "default"
    else:
        bot = view.case.get("bot") or {}
        name = bot.get("personality", "default")
        if name != "default" and name not in personalities:
            raise CaseError(f"case '{view.id}': personality '{name}' is not in the personalities file")
    p = personalities.get(name, default_prompt)
    if isinstance(p, str):
        return name, p
    return name, build_personality_text(cfg, view, sample, p, topic, interest_chance)


def sentiment_info(cfg: Config, view: CaseView, player_name: str | None) -> str:
    if not cfg.boolean("EnableSentimentTracking", True) or not player_name:
        return ""
    tpl = cfg.text("SentimentPromptTemplate", DEFAULT_SENTIMENT_TEMPLATE) or ""
    if not tpl:
        return ""
    value = view.case.get("sentiment", cfg.number("SentimentDefaultValue", 0.5))
    return safe_format(tpl, {"player_name": player_name, "sentiment_value": float(value)},
                       f"case '{view.id}' SentimentPromptTemplate")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


@dataclass
class Rendered:
    prompt: str
    system_prompt: str
    path: str
    rag: list[dict] = field(default_factory=list)       # [{"id":..., "score":...}]
    summary: str = ""
    format_error: bool = False
    actions_offered: bool = False                       # the prompt carries the bot action menu


_BOT_FIELDS = ["name", "level", "class", "race", "gender", "role", "faction", "area", "zone", "map"]


def _bot_args(view: CaseView, personality: tuple[str, str]) -> dict[str, Any]:
    args = view.args("bot", _BOT_FIELDS, "bot_")
    args["bot_personality"] = personality[1]
    args["bot_personality_name"] = personality[0]
    return args


def _summary(view: CaseView) -> str:
    bot = view.case.get("bot") or {}
    where = bot.get("area") or bot.get("zone") or "?"
    return (f"{bot.get('name', '?')}, level {bot.get('level', '?')} {bot.get('race', '')} {bot.get('class', '')}"
            f" ({bot.get('faction', '?')}) in {where}").replace("  ", " ")


# ChatChannelPhrase / AddressedPhrase / Situation_Build (handler.cpp, situation.cpp): the three placeholders that say
# where a line was said, whether it was aimed at the bot and what is going on. A case may set `channel`, `addressed`
# and `situation`; without them the line is "said out loud nearby" and not aimed at anyone (`open`), with no situation.
# `addressed` has the three states of the C++: `named` (the bot's name is in the message), `conversation` (not named,
# but the bot already has an exchange going with the speaker here, so the line is a follow-up) and `open` (said to the
# room). Set it to what the live server would compute for the case.
CHANNEL_KEYS = {
    "party": ("ChannelPhrase.Party", "in party chat"),
    "raid": ("ChannelPhrase.Raid", "in raid chat"),
    "guild": ("ChannelPhrase.Guild", "in guild chat"),
    "officer": ("ChannelPhrase.Officer", "in officer chat"),
    "whisper": ("ChannelPhrase.Whisper", "in a whisper to you"),
    "say": ("ChannelPhrase.Say", "out loud nearby"),
    "yell": ("ChannelPhrase.Yell", "in a yell"),
}
CHANNEL_NAMES = [*CHANNEL_KEYS, "channel"]


def chat_channel_phrase(cfg: Config, case: Mapping[str, Any], where: str) -> str:
    channel = case.get("channel", "say")
    if channel not in CHANNEL_NAMES:
        raise CaseError(f"{where}: channel must be one of {', '.join(CHANNEL_NAMES)} (got {channel!r})")
    if channel == "channel":
        name = case.get("channel_name") or "public"      # an empty name is "public", as in the C++
        return safe_format(cfg.text("ChannelPhrase.Custom", "in the {channel_name} channel"),
                           {"channel_name": name}, f"{where} ChannelPhrase.Custom")
    key, default = CHANNEL_KEYS[channel]
    return cfg.text(key, default)


ADDRESSED_STATES = ("named", "conversation", "open")


def answered_line(cfg: Config, case: Mapping[str, Any]) -> str:
    """The line the bot had said to the room and the message answers (``answers``), if the module would remember it."""
    line = case.get("answers", "")
    remembers = any(cfg.boolean(k, False) for k in ("RoomLines.Remember", "Opener.Enable", "Reaction.Enable"))
    return line if remembers else ""


def addressed_phrase(cfg: Config, case: Mapping[str, Any], where: str) -> str:
    answered = answered_line(cfg, case)
    if answered and cfg.text("Addressed.AfterOpener", ""):
        return safe_format(cfg.text("Addressed.AfterOpener"), {"bot_line": answered}, f"{where} Addressed.AfterOpener")
    state = case.get("addressed", "open")
    if state not in ADDRESSED_STATES:
        raise CaseError(f"{where}: addressed must be one of {', '.join(ADDRESSED_STATES)} (got {state!r})")
    if case.get("channel", "say") == "whisper":
        return cfg.text("Addressed.Whisper", "")
    if state == "named":
        return cfg.text("Addressed.Named", "They named you.")
    if state == "conversation":
        return cfg.text("Addressed.Conversation", "")
    return cfg.text("Addressed.NotAimed", "It was not aimed at anyone in particular.")


def situation_text(cfg: Config, case: Mapping[str, Any], where: str) -> str:
    """The case's `situation` is the line Situation_Build assembles (the {details} of SituationTemplate); the
    template that wraps it comes from the config, as in the C++. An empty template turns {situation} off."""
    details = case.get("situation", "")
    if not isinstance(details, str):
        raise CaseError(f"{where}: situation must be a string")
    template = cfg.text("SituationTemplate", "")
    if not template or not details:
        return ""
    return safe_format(template, {"details": details}, f"{where} SituationTemplate")


def render_reply(cfg: Config, view: CaseView, personalities: Mapping[str, Any],
                 rag: RagSystem | None, sample: int) -> Rendered:
    where = f"case '{view.id}'"
    bot = view.section("bot")
    player = view.section("player")
    message = view.case.get("message")
    if not isinstance(message, str) or not message:
        raise CaseError(f"{where}: reply cases need a 'message'")

    if not cfg.text("ChatPromptTemplate"):
        raise CaseError(f"{where}: ChatPromptTemplate is empty; the module sends nothing in that case")

    personality = personality_for(cfg, view, personalities, sample, message)
    player_name = player.get("name", MISSING)
    if player_name is MISSING:
        raise CaseError(f"{where}: [player] needs a name")

    # chat history (GetBotHistoryPrompt): nothing at all, footer included, without prior exchanges
    chat_history = ""
    history = view.case.get("history") or []
    if cfg.boolean("EnableChatHistory", True) and history:
        history = history[-max(1, cfg.integer("MaxConversationHistory", 5)):]
        chat_history = safe_format(cfg.text("ChatHistoryHeaderTemplate"), {"player_name": player_name},
                                   f"{where} ChatHistoryHeaderTemplate")
        for h in history:
            if h.get("player") == "" and cfg.text("ChatHistoryOpenerTemplate", ""):
                chat_history += safe_format(cfg.text("ChatHistoryOpenerTemplate"),
                                            {"player_name": player_name, "bot_reply": h.get("bot", MISSING)},
                                            f"{where} ChatHistoryOpenerTemplate")
                continue
            chat_history += safe_format(
                cfg.text("ChatHistoryLineTemplate"),
                {"player_name": player_name, "player_message": h.get("player", MISSING),
                 "bot_reply": h.get("bot", MISSING)}, f"{where} ChatHistoryLineTemplate")
        chat_history += safe_format(cfg.text("ChatHistoryFooterTemplate"),
                                    {"player_name": player_name, "player_message": message},
                                    f"{where} ChatHistoryFooterTemplate")

    sent = sentiment_info(cfg, view, player_name)

    rag_info = ""
    rag_hits: list[dict] = []
    if cfg.boolean("EnableRAG", False):
        if rag is None:
            raise CaseError("EnableRAG is 1 but no RAG data could be loaded (use --rag-dir or fix RAGDataPath)")
        results = rag.retrieve(message, cfg.integer("RAGMaxRetrievedItems", 3),
                               cfg.number("RAGSimilarityThreshold", 0.3),
                               [n for n in (bot.get("zone"), bot.get("area"))
                                if isinstance(n, str) and n and n not in ("UnknownZone", "UnknownArea")],
                               cfg.number("RAGLocationBoost", 0.0),
                               cfg.integer("RAGMinQueryWords", 0))
        rag_hits = [{"id": r.entry.id, "score": round(r.similarity, 4)} for r in results]
        content = rag.format_info(results)
        if content:
            rag_info = safe_format(cfg.text("RAGPromptTemplate"), {"rag_info": content},
                                   f"{where} RAGPromptTemplate")

    extra_names = ["race", "gender", "role", "faction", "guild", "group_status", "gold"]
    extra_args = view.args("bot", extra_names, "bot_")
    extra_args.update(view.args("player", extra_names + ["distance"], "player_"))
    extra_args.update(view.args("bot", ["area", "zone", "map"], "bot_"))
    extra_info = safe_format(cfg.text("ChatExtraInfoTemplate"), extra_args, f"{where} ChatExtraInfoTemplate")

    chat_args = view.args("bot", ["name", "level", "class"], "bot_")
    chat_args.update({
        "bot_personality": personality[1], "bot_personality_name": personality[0],
        "player_level": player.get("level", MISSING), "player_class": player.get("class", MISSING),
        "player_name": player_name, "player_message": message,
        "extra_info": extra_info, "chat_history": chat_history, "sentiment_info": sent,
        "chat_channel": chat_channel_phrase(cfg, view.case, where),
        "addressed": addressed_phrase(cfg, view.case, where),
        "situation": situation_text(cfg, view.case, where),
    })
    prompt = safe_format(cfg.text("ChatPromptTemplate"), chat_args, f"{where} ChatPromptTemplate")

    if rag_info:
        prompt += rag_info + "\n"
    if cfg.boolean("EnableChatBotSnapshotTemplate", False):
        snap = view.case.get("snapshot")
        if not isinstance(snap, str):
            raise CaseError(f"{where}: EnableChatBotSnapshotTemplate is on, so the case needs a 'snapshot' text")
        prompt += snap
    prompt += build_memory_section(cfg, view, about_name=player_name)
    prompt += build_roleplay_voice(cfg, view)
    prompt += build_gesture_prompt(cfg, rng_for(view.seed, sample, "gesture"))
    actions = build_action_section(cfg, view, player_name, bot.get("name", MISSING))
    prompt += actions
    prompt += build_length_hint(cfg, view, sample, "Reply", message)

    channel = view.case.get("channel", "say")
    summary = f"{_summary(view)}; {player_name} says ({channel}): {message!r}"
    if view.case.get("situation"):
        summary += f"; situation: {view.case['situation']}"
    offered = [v for v in ACTION_VERB_ORDER if v in (view.case.get("actions") or [])] if actions else []
    if offered:
        summary += f"; actions offered: {', '.join(offered)}"
    return Rendered(prompt, cfg.text("SystemPrompt", ""), "reply", rag_hits, summary, FORMAT_ERROR in prompt,
                    actions_offered=bool(offered))


def pick_env_text(cfg: Config, view: CaseView, sample: int) -> str:
    rnd = view.section("random")
    direct = rnd.get("environment_info")
    if isinstance(direct, str):
        return direct
    tpl_key = rnd.get("env_template")
    if not isinstance(tpl_key, str):
        raise CaseError(f"case '{view.id}': [random] needs environment_info or env_template")
    short = tpl_key.removeprefix("OllamaChat.")
    options = cfg.env_list(short)
    if not options:
        raise CaseError(f"case '{view.id}': {tpl_key} is empty or unknown in the config")
    chosen = options[rng_for(view.seed, sample, "env").randrange(len(options))]
    if ALLOWED_PLACEHOLDERS.get("OllamaChat." + short) == set():
        return chosen                     # plain lists (e.g. the guild raid/endgame topics) are used unformatted
    env_vars = rnd.get("env_vars") or {}
    tokens, errors = parse_template(chosen)
    if errors:
        raise CaseError(f"case '{view.id}': {tpl_key} option {chosen!r} fails to format ({'; '.join(errors)}); "
                        f"the module drops such a topic, so it would never be chosen")
    known = ALLOWED_PLACEHOLDERS.get("OllamaChat." + short)
    unknown = sorted({t.text for t in tokens if t.kind == "field"} - known) if known is not None else []
    if unknown:
        raise CaseError(f"case '{view.id}': {tpl_key} option {chosen!r} uses {unknown}, which the module does not "
                        f"pass; it fails to format and the module drops such a topic, so it would never be chosen")
    args = {t.text: env_vars.get(t.text, MISSING) for t in tokens if t.kind == "field"}
    text = safe_format(chosen, args, f"case '{view.id}' {tpl_key}")
    if text == FORMAT_ERROR:
        raise CaseError(f"case '{view.id}': {tpl_key} option {chosen!r} fails to format; "
                        f"the module drops such a topic, so it would never be chosen")
    return text


def pick_variation(cfg: Config, view: CaseView, sample: int) -> str:
    rnd = view.section("random")
    explicit = rnd.get("variation")
    if isinstance(explicit, str):
        return explicit
    roleplay_lists = (cfg.boolean("Roleplay.Enable", False) and cfg.integer("Roleplay.Strictness", 1) >= 2
                      and bool(cfg.pipe_list("Roleplay.PromptVariations")))
    statements = cfg.pipe_list("Roleplay.PromptVariations" if roleplay_lists else "RandomChatterPromptVariations")
    questions = cfg.pipe_list("Roleplay.QuestionVariations" if roleplay_lists else "RandomChatterQuestionVariations")
    rng = rng_for(view.seed, sample, "variation")
    roll, pick = rng.randint(0, 99), rng.random()
    if statements and questions:
        chosen = questions if roll < cfg.integer("RandomChatterQuestionChance", 35) else statements
    else:
        chosen = statements or questions
    if not chosen:
        return ""
    return chosen[min(int(pick * len(chosen)), len(chosen) - 1)]


def render_random(cfg: Config, view: CaseView, personalities: Mapping[str, Any],
                  rag: RagSystem | None, sample: int) -> Rendered:
    where = f"case '{view.id}'"
    view.section("bot")
    environment_info = pick_env_text(cfg, view, sample)
    args = _bot_args(view, personality_for(cfg, view, personalities, sample, environment_info))
    args["environment_info"] = environment_info
    prompt = safe_format(cfg.text("RandomChatterPromptTemplate"), args, f"{where} RandomChatterPromptTemplate")

    variation = pick_variation(cfg, view, sample)
    if variation:
        prompt += " " + variation

    prompt += build_memory_section(cfg, view, about_name=None)
    prompt += build_roleplay_voice(cfg, view)
    prompt += build_gesture_prompt(cfg, rng_for(view.seed, sample, "gesture"))
    prompt += build_length_hint(cfg, view, sample, "Reply")
    return Rendered(prompt, cfg.text("SystemPrompt", ""), "random", [],
                    f"{_summary(view)}; topic: {args['environment_info']}", FORMAT_ERROR in prompt)


# Event kind (what a case names) -> the config key whose value is the event type text, as
# src/mod-ollama-chat_events.cpp passes g_EventType* / g_GuildEventType* to BuildPrompt.
EVENT_KINDS: dict[str, str] = {
    "defeated": "EventTypeDefeated",
    "defeated_player": "EventTypeDefeatedPlayer",
    "pet_defeated": "EventTypePetDefeated",
    "got_item": "EventTypeGotItem",
    "died": "EventTypeDied",
    "completed_quest": "EventTypeCompletedQuest",
    "learned_spell": "EventTypeLearnedSpell",
    "requested_duel": "EventTypeRequestedDuel",
    "started_dueling": "EventTypeStartedDueling",
    "won_duel": "EventTypeWonDuel",
    "leveled_up": "EventTypeLeveledUp",
    "achievement": "EventTypeAchievement",
    "used_object": "EventTypeUsedObject",
    "guild_epic_gear": "GuildEventTypeEpicGear",
    "guild_rare_gear": "GuildEventTypeRareGear",
    "guild_join": "GuildEventTypeGuildJoin",
    "guild_login": "GuildEventTypeGuildLogin",
    "guild_leave": "GuildEventTypeGuildLeave",
    "guild_promotion": "GuildEventTypeGuildPromotion",
    "guild_demotion": "GuildEventTypeGuildDemotion",
    "guild_achievement": "GuildEventTypeGuildAchievement",
    "guild_level_up": "GuildEventTypeLevelUp",
    "guild_dungeon_complete": "GuildEventTypeDungeonComplete",
}
EVENT_KIND_ALIASES = {"loot": "got_item", "level_up": "leveled_up", "quest": "completed_quest",
                      "pvp_kill": "defeated_player", "death": "died"}


def event_type_text(cfg: Config, ev: Mapping[str, Any], where: str) -> str:
    """The event type text the way events.cpp gets it: from the effective config's EventType* key."""
    kind = ev.get("kind")
    if not isinstance(kind, str):
        raise CaseError(f"{where}: [event] needs a 'kind' (one of {', '.join(EVENT_KINDS)})")
    key = EVENT_KINDS.get(EVENT_KIND_ALIASES.get(kind, kind))
    if key is None:
        raise CaseError(f"{where}: unknown event kind {kind!r} (valid: {', '.join(EVENT_KINDS)}; "
                        f"aliases: {', '.join(EVENT_KIND_ALIASES)})")
    return cfg.text(key)


def render_event(cfg: Config, view: CaseView, personalities: Mapping[str, Any],
                 rag: RagSystem | None, sample: int) -> Rendered:
    where = f"case '{view.id}'"
    view.section("bot")
    ev = view.section("event")
    personality = personality_for(cfg, view, personalities, sample, str(ev.get("event_detail", "")))
    actor = ev.get("actor_name", MISSING)
    args = _bot_args(view, personality)
    args.update({
        "event_type": event_type_text(cfg, ev, where),
        "event_detail": ev.get("event_detail", MISSING),
        "actor_name": actor,
        "sentiment_info": sentiment_info(cfg, view, actor if isinstance(actor, str) else None),
    })
    prompt = safe_format(cfg.text("EventChatterPromptTemplate"), args, f"{where} EventChatterPromptTemplate")
    prompt += build_memory_section(cfg, view, about_name=None)
    prompt += build_roleplay_voice(cfg, view)
    prompt += build_gesture_prompt(cfg, rng_for(view.seed, sample, "gesture"))
    prompt += build_length_hint(cfg, view, sample, "Reaction")
    return Rendered(prompt, cfg.text("SystemPrompt", ""), "event", [],
                    f"{_summary(view)}; event: {ev.get('actor_name')} {args['event_type']} {ev.get('event_detail')}",
                    FORMAT_ERROR in prompt)


OPENER_KINDS = ("AskPlayer", "AskRun", "AskWorld", "AskQuest", "AskRecent", "FollowUp", "General", "GeneralQuest",
                "Guild", "GuildNews")


def render_opener(cfg: Config, view: CaseView, personalities: Mapping[str, Any],
                  rag: RagSystem | None, sample: int) -> Rendered:
    """A config without openers says what it says today: the case's [random] line."""
    if not cfg.boolean("Opener.Enable", False):
        return render_random(cfg, view, personalities, rag, sample)
    where = f"case '{view.id}'"
    bot = view.section("bot")
    spec = view.section("opener")
    kind = spec.get("kind")
    if kind not in OPENER_KINDS:
        raise CaseError(f"{where}: [opener] kind must be one of {', '.join(OPENER_KINDS)} (got {kind!r})")
    entries = cfg.env_list("Opener." + kind)
    if not entries:
        raise CaseError(f"{where}: Opener.{kind} is empty")
    entry = entries[rng_for(view.seed, sample, "opener").randrange(len(entries))]
    player = view.case.get("player") or {}
    topic = safe_format(entry, {
        "bot_level": bot.get("level", MISSING), "bot_class": bot.get("class", MISSING),
        "bot_role": bot.get("role", MISSING), "player_name": player.get("name", "the others"),
        "player_level": player.get("level", bot.get("level")), "player_class": player.get("class", "player"),
        "player_role": player.get("role", "player"),
        **{k: spec.get(k, MISSING) for k in ("place", "quest_name", "event_text", "player_message")},
    }, f"{where} Opener.{kind}")
    args = _bot_args(view, personality_for(cfg, view, personalities, sample, topic,
                                           cfg.integer("Opener.InterestChance", 50)))
    args.update({"chat_channel": chat_channel_phrase(cfg, view.case, where), "opener": topic,
                 "situation": situation_text(cfg, view.case, where)})
    prompt = safe_format(cfg.text("Opener.PromptTemplate"), args, f"{where} Opener.PromptTemplate")
    prompt += build_memory_section(cfg, view, about_name=player.get("name"))
    prompt += build_roleplay_voice(cfg, view)
    prompt += build_length_hint(cfg, view, sample, "Opener")
    return Rendered(prompt, cfg.text("SystemPrompt", ""), "opener", [], f"{_summary(view)}; opener: {topic}",
                    FORMAT_ERROR in prompt)


def render_reaction(cfg: Config, view: CaseView, personalities: Mapping[str, Any],
                    rag: RagSystem | None, sample: int) -> Rendered:
    """A config without held reactions says what it says today: the case's [event] line."""
    if not cfg.boolean("Reaction.Enable", False):
        return render_event(cfg, view, personalities, rag, sample)
    where = f"case '{view.id}'"
    spec = view.section("reaction")
    event = spec.get("event")
    if not isinstance(event, str) or not event:
        raise CaseError(f"{where}: [reaction] needs an 'event' (as EventText in rooms.cpp writes it)")
    others = ", ".join(spec.get("also") or [])
    also = safe_format(cfg.text("Reaction.AlsoTemplate", ""), {"events": others}, where) if others else ""
    said = safe_format(cfg.text("Reaction.SecondTemplate", ""), {"speaker_name": spec.get("speaker_name", MISSING),
                                                                 "line": spec["line"]}, where) if "line" in spec else ""
    args = _bot_args(view, personality_for(cfg, view, personalities, sample, event + others))
    args.update({"chat_channel": chat_channel_phrase(cfg, view.case, where), "event": event, "also": also, "said": said,
                 "situation": situation_text(cfg, view.case, where)})
    prompt = safe_format(cfg.text("Reaction.PromptTemplate"), args, f"{where} Reaction.PromptTemplate")
    prompt += build_roleplay_voice(cfg, view)
    prompt += build_gesture_prompt(cfg, rng_for(view.seed, sample, "gesture"))
    prompt += build_length_hint(cfg, view, sample, "Reaction")
    return Rendered(prompt, cfg.text("SystemPrompt", ""), "reaction", [],
                    f"{_summary(view)}; just now {event}{'; ' + others if others else ''}", FORMAT_ERROR in prompt)


def render_case(cfg: Config, case: Mapping[str, Any], personalities: Mapping[str, Any],
                rag: RagSystem | None, sample: int) -> Rendered:
    cid = case.get("id")
    if not isinstance(cid, str) or not cid:
        raise CaseError("a case file has no 'id'")
    view = CaseView(case, cid)
    path = case.get("path")
    if path == "reply":
        return render_reply(cfg, view, personalities, rag, sample)
    if path == "random":
        return render_random(cfg, view, personalities, rag, sample)
    if path == "event":
        return render_event(cfg, view, personalities, rag, sample)
    if path == "opener":
        return render_opener(cfg, view, personalities, rag, sample)
    if path == "reaction":
        return render_reaction(cfg, view, personalities, rag, sample)
    raise CaseError(f"case '{cid}': path must be reply, random, event, opener or reaction (got {path!r})")


def load_rag(cfg: Config, rag_dir: Path | None, module_root: Path) -> RagSystem | None:
    common = cfg.boolean("RAGIgnoreCommonWords", False)
    if rag_dir is not None:
        return RagSystem.from_directory(rag_dir, common)
    if not cfg.boolean("EnableRAG", False):
        return None
    path = Path(cfg.text("RAGDataPath", "rag/"))
    if not path.is_absolute():
        path = (module_root / path)
    if not path.is_dir():
        # the stock value walks up out of an install tree; fall back to the module's own data/rag
        fallback = module_root / "data" / "rag"
        if fallback.is_dir():
            path = fallback
    return RagSystem.from_directory(path, common)
