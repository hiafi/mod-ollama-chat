"""Port of the module's reply clean-up: ``ProcessLlmResponse`` in src/mod-ollama-chat_response.cpp.

The C++ works on ``std::string`` bytes, so this port works on ``bytes`` too:
``MaxReplyLength`` is a byte count, and the UTF-8 handling (including how
malformed sequences are dropped) only comes out the same if the bytes are what
is processed. Emote-tag extraction (``ExtractEmoteTag`` in
src/mod-ollama-chat_expression.cpp) runs inside it, because it edits the text.
"""

from __future__ import annotations

from emotes import EMOTE_NAMES

_WS = b" \t\n\r\f\v"


def _is_space(c: int) -> bool:
    return c in _WS


def _trim(s: bytes) -> bytes:
    start, end = 0, len(s)
    while start < end and _is_space(s[start]):
        start += 1
    while end > start and _is_space(s[end - 1]):
        end -= 1
    return s[start:end]


def _lower(s: bytes) -> bytes:
    return bytes(c + 32 if 65 <= c <= 90 else c for c in s)


def _is_alpha(c: int) -> bool:
    return 65 <= c <= 90 or 97 <= c <= 122


# ---------------------------------------------------------------------------
# Emote tags (expression.cpp)
# ---------------------------------------------------------------------------


def lookup_text_emote(name: bytes) -> bool:
    letters = bytes(c for c in _lower(name) if _is_alpha(c))
    if len(letters) > 4 and letters.endswith(b"ing"):
        letters = letters[:-3]
    elif len(letters) > 3 and letters.endswith(b"s"):
        letters = letters[:-1]
    if not letters:
        return False
    return letters.decode("ascii") in EMOTE_NAMES


_PUNCT_BYTES = frozenset(b"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")   # std::ispunct, C locale
_INSTRUCTION_WORDS = frozenset(
    w.encode() for w in ("type", "try", "use", "say", "write", "enter", "do", "press", "hit", "just"))


def extract_emote_tag(response: bytes) -> tuple[bytes, str]:
    """Returns (text with gesture tags removed, first resolved emote word or '')."""
    found = ""
    r = response

    def consider(word: bytes) -> None:
        nonlocal found
        if not found and lookup_text_emote(word):
            found = word.decode("utf-8", "replace")

    # form 1: [emote:name]
    opener = b"[emote:"
    while True:
        start = r.find(opener)
        if start < 0:
            break
        close = r.find(b"]", start)
        if close < 0:
            r = r[:start]
            break
        consider(r[start + len(opener):close])
        r = r[:start] + r[close + 1:]

    # form 2: *waves*
    while True:
        start = r.find(b"*")
        if start < 0:
            break
        close = r.find(b"*", start + 1)
        if close < 0:
            r = r[:start] + r[start + 1:]
            break

        inner = r[start + 1:close]
        one_word = len(inner) > 0 and len(inner) <= 24 and b" " not in inner
        resolves = one_word and lookup_text_emote(inner)

        after_end = close + 1
        while after_end < len(r) and _is_space(r[after_end]):
            after_end += 1
        before_start = start
        while before_start > 0 and _is_space(r[before_start - 1]):
            before_start -= 1

        at_edge = before_start == 0 or after_end >= len(r)
        whole_line = before_start == 0 and after_end >= len(r)

        if whole_line and not one_word:
            r = r[:start] + r[close + 1:]
            continue

        if resolves or (one_word and at_edge):
            consider(inner)
            r = r[:start] + r[close + 1:]
        else:
            r = r[:close] + r[close + 1:]
            r = r[:start] + r[start + 1:]

    # form 3: a bare /wave at the start or end of the line. Mid-sentence slash-words are advice
    # ("just type /follow"), not gestures, and stay in the text.
    scan_from = 0
    while True:
        slash = r.find(b"/", scan_from)
        if slash < 0:
            break
        end = slash + 1
        while end < len(r) and _is_alpha(r[end]):
            end += 1
        word = r[slash + 1:end]
        if not lookup_text_emote(word) or (slash > 0 and not _is_space(r[slash - 1])):
            scan_from = slash + 1
            continue

        before_end = slash
        while before_end > 0 and _is_space(r[before_end - 1]):
            before_end -= 1
        at_start = before_end == 0
        at_end = all(_is_space(c) or c in _PUNCT_BYTES for c in r[end:])

        extract = at_start
        if not extract and at_end:
            tok_start = before_end
            while tok_start > 0 and not _is_space(r[tok_start - 1]):
                tok_start -= 1
            prev = bytes(c for c in _lower(r[tok_start:before_end]) if _is_alpha(c))
            extract = prev not in _INSTRUCTION_WORDS
        if not extract:
            scan_from = slash + 1
            continue

        consider(word)
        r = r[:slash] + r[end:]
        scan_from = slash

    r = r.lstrip(_WS).rstrip(_WS)
    return r, found


# ---------------------------------------------------------------------------
# response.cpp
# ---------------------------------------------------------------------------


def strip_think_tags(text: bytes) -> bytes:
    open_tag, close_tag = b"<think>", b"</think>"
    result = text
    while True:
        o = result.find(open_tag)
        if o < 0:
            break
        c = result.find(close_tag, o)
        if c < 0:
            result = result[:o]
            break
        result = result[:o] + result[c + len(close_tag):]
    orphan = result.find(close_tag)
    if orphan >= 0:
        result = result[orphan + len(close_tag):]
    return _trim(result)


def unwrap_quoted_reply(text: bytes) -> bytes:
    s = _trim(text)
    if len(s) < 2:
        return s
    first, last = s[0:1], s[-1:]
    if not ((first == b'"' and last == b'"') or (first == b"'" and last == b"'")):
        return s
    inner = s[1:-1]
    if first in inner:
        return s
    return _trim(inner)


def strip_speaker_prefix(text: bytes, bot_name: bytes) -> bytes:
    s = _trim(text)
    if not s:
        return s

    if s[0:1] in (b"<", b"["):
        closer = b">" if s[0:1] == b"<" else b"]"
        end = s.find(closer)
        if end >= 0 and end <= len(bot_name) + 2:
            inner = _trim(s[1:end])
            if bot_name and _lower(inner) == _lower(bot_name):
                return _trim(s[end + 1:])

    if bot_name and len(s) > len(bot_name):
        if _lower(s[:len(bot_name)]) == _lower(bot_name):
            p = len(bot_name)
            while p < len(s) and _is_space(s[p]):
                p += 1
            if p < len(s) and s[p:p + 1] in (b":", b"-"):
                return _trim(s[p + 1:])
    return s


def collapse_whitespace(text: bytes) -> bytes:
    out = bytearray()
    pending = False
    for ch in text:
        if _is_space(ch):
            pending = len(out) > 0
            continue
        if pending:
            out.append(32)
            pending = False
        out.append(ch)
    return bytes(out)


def strip_markdown(text: bytes) -> bytes:
    s = text
    while True:
        o = s.find(b"```")
        if o < 0:
            break
        c = s.find(b"```", o + 3)
        if c < 0:
            s = s[:o]
            break
        s = s[:o] + s[c + 3:]

    out = bytearray()
    at_line_start = True
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if at_line_start:
            if c in (ord("#"), ord(">")):
                i += 1
                continue
            if c in (ord("-"), ord("*"), ord("+")) and i + 1 < n and s[i + 1] == 32:
                i += 2
                continue
            if not _is_space(c):
                at_line_start = False
        if c == 10:
            at_line_start = True
            out.append(c)
            i += 1
            continue
        if c in (ord("*"), ord("_"), ord("`"), ord("~")):
            i += 1
            continue
        out.append(c)
        i += 1
    return bytes(out)


def _decode_utf8(s: bytes, i: int) -> tuple[int, int]:
    """(codepoint, next index); 0xFFFD and +1 for malformed input."""
    c = s[i]
    if c <= 0x7F:
        return c, i + 1

    def cont(off: int) -> bool:
        return i + off < len(s) and (s[i + off] & 0xC0) == 0x80

    if (c & 0xE0) == 0xC0 and cont(1):
        return ((c & 0x1F) << 6) | (s[i + 1] & 0x3F), i + 2
    if (c & 0xF0) == 0xE0 and cont(1) and cont(2):
        return ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F), i + 3
    if (c & 0xF8) == 0xF0 and cont(1) and cont(2) and cont(3):
        return (((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12)
                | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F)), i + 4
    return 0xFFFD, i + 1


def _append_utf8(out: bytearray, cp: int) -> None:
    if cp <= 0x7F:
        out.append(cp)
    elif cp <= 0x7FF:
        out.append(0xC0 | (cp >> 6))
        out.append(0x80 | (cp & 0x3F))
    elif cp <= 0xFFFF:
        out.append(0xE0 | (cp >> 12))
        out.append(0x80 | ((cp >> 6) & 0x3F))
        out.append(0x80 | (cp & 0x3F))


def strip_decorative_unicode(text: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(text):
        cp, i = _decode_utf8(text, i)
        if cp in (0x2018, 0x2019, 0x201B):
            out.append(ord("'"))
            continue
        if cp in (0x201C, 0x201D, 0x201F):
            out.append(ord('"'))
            continue
        if cp in (0x2013, 0x2014, 0x2212):
            out.append(ord("-"))
            continue
        if cp == 0x2026:
            out += b"..."
            continue
        if cp in (0x00A0, 0x2007, 0x202F):
            out.append(32)
            continue
        if cp == 0xFFFD:
            continue
        if cp <= 0x7F or 0xA0 <= cp <= 0x24F:
            _append_utf8(out, cp)
    return bytes(out)


def clamp_reply_length(text: bytes, max_len: int) -> bytes:
    if max_len == 0 or len(text) <= max_len:
        return text
    cut = max_len
    while cut > 0 and (text[cut] & 0xC0) == 0x80:
        cut -= 1
    head = text[:cut]

    min_sentence = len(head) * 2 // 3 if len(head) > 40 else 0
    best = -1
    i = len(head)
    while i > min_sentence:
        if head[i - 1] in (ord("."), ord("!"), ord("?")):
            best = i
            break
        i -= 1
    if best >= 0:
        return _trim(head[:best])

    last_space = head.rfind(b" ")
    if last_space >= 0 and last_space > len(head) // 2:
        head = head[:last_space]
    return _trim(head)


def _is_word_byte(c: int) -> bool:
    """std::isalnum in the C locale, or a byte of a multi-byte character."""
    return 48 <= c <= 57 or _is_alpha(c) or c >= 0x80


def apply_skip_token(text: str, token: str) -> tuple[str, bool]:
    """Port of ``ApplySkipToken`` (src/mod-ollama-chat_response.cpp). Returns (text, skipped).

    ``skipped`` is true when the reply is only the token (whitespace and punctuation around it are ignored) or starts
    with it. A token inside a longer reply is removed and the rest kept; if what is left is only gesture tags
    (``[emote:shrug] [skip]``) it is a skip too. A token that starts or ends with a letter or digit must stand alone
    (``skip`` is not found in ``skipping``). An empty token never matches.
    """
    if not token:
        return text, False
    t = text.encode("utf-8")
    tok = token.encode("utf-8")
    if len(t) < len(tok):
        return text, False

    def noise(c: int) -> bool:
        return _is_space(c) or c in _PUNCT_BYTES

    low_tok = _lower(tok)
    low = _lower(t)
    need_left = _is_word_byte(low_tok[0])
    need_right = _is_word_byte(low_tok[-1])

    def find_token() -> int:
        at = low.find(low_tok)
        while at >= 0:
            end = at + len(low_tok)
            if not ((need_left and at > 0 and _is_word_byte(low[at - 1]))
                    or (need_right and end < len(low) and _is_word_byte(low[end]))):
                return at
            at = low.find(low_tok, at + 1)
        return -1

    pos = find_token()
    if pos < 0:
        return text, False
    if all(noise(c) for c in t[:pos]):
        return text, True

    while True:
        pos = find_token()
        if pos < 0:
            break
        t = t[:pos] + t[pos + len(low_tok):]
        low = low[:pos] + low[pos + len(low_tok):]
    t = _trim(collapse_whitespace(t))
    bare, _ = extract_emote_tag(t)
    return t.decode("utf-8", "replace"), all(noise(c) for c in bare)


def process_llm_response(raw: str, bot_name: str, *, strip_markdown_on: bool = True,
                         strip_decorative_on: bool = True, max_reply_length: int = 240) -> tuple[str, str]:
    """Returns (processed text, emote word or ''). Empty string means the reply would be dropped."""
    if not raw:
        return "", ""
    s = raw.encode("utf-8")

    s = strip_think_tags(s)
    if not s:
        return "", ""

    s, emote = extract_emote_tag(s)

    if strip_markdown_on:
        s = strip_markdown(s)
    s = collapse_whitespace(s)
    s = unwrap_quoted_reply(s)
    s = strip_speaker_prefix(s, bot_name.encode("utf-8"))
    if strip_decorative_on:
        s = strip_decorative_unicode(s)
    s = unwrap_quoted_reply(s)
    s = collapse_whitespace(s)
    s = clamp_reply_length(s, max_reply_length)
    return _trim(s).decode("utf-8", "replace"), emote


# ---------------------------------------------------------------------------
# Spoken reasoning: IsSpokenReasoning (src/mod-ollama-chat_response.cpp). The phrase lists are the C++ ones; a test
# compares them.
# ---------------------------------------------------------------------------

_REASON_META = (
    "should acknowledge", "should just acknowledge", "should probably acknowledge", "just acknowledge it",
    "just acknowledge that", "a quick acknowledgement", "a quick acknowledgment", "a simple acknowledgement",
    "a simple acknowledgment", "respond in character", "reply in character", "stay in character", "respond as a",
    "reply as a", "should respond with", "should reply with", "should answer with", "should respond in",
    "should reply in", "a natural response", "a natural reply", "a short reply", "a short response",
    "my personality", "the personality", "chat line", "status callout", "the user", "the speaker", "needs no reply",
    "needs no response", "the player wants", "the player is asking", "the player asked", "the player says",
    "the player said", "length hint", "one thought per line", "the rule about", "breaks the rule", "reads oddly",
    "let me rephrase", "shorter version", "corrected version",
)
_REASON_SELF = (
    "is", "was", "has", "would", "wants", "should", "could", "might", "isnt", "doesnt", "needs", "likes", "knows",
    "just said", "asked", "said", "says",
)
_REASON_NARRATED = (
    "is asking", "is saying", "is telling", "is greeting", "is thanking", "is joking", "is just", "just said",
    "just asked", "asked", "asks", "says", "said",
)
_REASON_DESCRIBED = (
    "is", "wants", "needs", "seems", "has", "mentioned", "typed", "thanked",
)
_REASON_PLAN = (
    "i should", "so id", "i can just", "fits", "would fit", "would work", "makes sense to", "i need to say",
    "something like",
)


def _plain(text: str) -> str:
    """Lowercase words with one space between them and one at each end; apostrophes vanish."""
    out = bytearray(b" ")
    for c in text.encode("utf-8"):
        if _is_word_byte(c):
            out += _lower(bytes([c]))
        elif c != 0x27 and out[-1] != 32:
            out.append(32)
    if out[-1] != 32:
        out.append(32)
    return out.decode("utf-8", "replace")


def is_spoken_reasoning(text: str, bot_name: str, speaker_name: str) -> bool:
    line = _plain(text)

    def has_any(before: str, phrases) -> bool:
        return any(before + p + " " in line for p in phrases)

    if has_any(" ", _REASON_META):
        return True
    me = _plain(bot_name)
    if len(me) > 2 and has_any(me, _REASON_SELF):
        return True
    speaker = _plain(speaker_name)
    if len(speaker) > 2 and speaker != me:
        narrated = has_any(speaker, _REASON_NARRATED)
        described = narrated or has_any(speaker, _REASON_DESCRIBED)
        if described and has_any(" ", _REASON_PLAN):
            return True
        if narrated and line.startswith(speaker) and line.count(" ") > 10:
            return True
    return False


# ---------------------------------------------------------------------------
# Bot actions: OllamaActions_ExtractTag (src/mod-ollama-chat_actions.cpp)
# ---------------------------------------------------------------------------

ACTION_VERBS = ("water", "food", "healthstone", "soulstone", "buff", "summon")
_MAX_TAG_LENGTH = 48


def _match_action_tag(t: bytes, open_at: int) -> tuple[int, bytes] | None:
    """MatchTag: (end, inside) when a tag opens at ``open_at``, else None."""
    i = open_at + 1
    while i < len(t) and _is_space(t[i]):
        i += 1
    if i + 1 >= len(t) or _lower(t[i:i + 2]) != b"do":
        return None
    i += 2
    while i < len(t) and _is_space(t[i]):
        i += 1
    if i >= len(t) or t[i] != ord(":"):
        return None
    body = i + 1
    close_at = next((k for k in range(body, len(t)) if t[k] in b"[]()"), -1)
    if close_at >= 0 and t[close_at] in b"])":
        if close_at - open_at > _MAX_TAG_LENGTH:
            return None
        return close_at + 1, t[body:close_at]
    if close_at < 0 and len(t) - open_at <= _MAX_TAG_LENGTH:
        return len(t), t[body:]
    return None


def extract_action_tag(text: str) -> tuple[str, str, str] | None:
    """Port of ``OllamaActions_ExtractTag``. Returns (text without tags, verb, arg), or None when there is no tag.

    Every ``[do:...]`` / ``(do:...)`` is removed; only the first gives the verb (lowercased first word) and arg.
    """
    t = text.encode("utf-8")
    out = bytearray()
    found: tuple[bytes, bytes] | None = None
    i = 0
    while i < len(t):
        m = _match_action_tag(t, i) if t[i] in b"[(" else None
        if m is None:
            out.append(t[i])
            i += 1
            continue
        end, inside = m
        if found is None:
            s = 0
            while s < len(inside) and _is_space(inside[s]):
                s += 1
            e = s
            while e < len(inside) and not _is_space(inside[e]):
                e += 1
            found = (_lower(inside[s:e]), _trim(inside[e:]))
        if end < len(t) and (48 <= t[end] <= 57 or (t[end] < 0x80 and _is_alpha(t[end]))):
            if out and not _is_space(out[-1]):
                out.append(ord(" "))
        elif end < len(t) and not _is_space(t[end]):
            while out and _is_space(out[-1]):
                out.pop()
        i = end
    if found is None:
        return None
    return (_trim(bytes(out)).decode("utf-8", "replace"), found[0].decode("utf-8", "replace"),
            found[1].decode("utf-8", "replace"))
