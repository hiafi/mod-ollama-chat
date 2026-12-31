"""Tests for the eval harness: RAG scoring, the ProcessLlmResponse port, request building, metrics, rendering.

Expected values for the RAG and ProcessLlmResponse cases were worked out by hand from the C++ source
(src/mod-ollama-chat_rag.cpp, src/mod-ollama-chat_response.cpp, src/mod-ollama-chat_expression.cpp).
"""

import math
import re
import sys
import unittest
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import api            # noqa: E402
import build_conf     # noqa: E402
import metrics        # noqa: E402
import postprocess as pp  # noqa: E402
import rag            # noqa: E402
import render         # noqa: E402


class ProviderAliasTests(unittest.TestCase):
    """OllamaProvider_Parse: aliases, ASCII case-folding, quote and blank stripping."""

    def test_each_alias(self):
        for text, expected in [("", "ollama"), ("ollama", "ollama"), ("openai", "openai"),
                               ("openrouter", "openai"), ("openai-compatible", "openai"),
                               ("openai_compatible", "openai"), ("anthropic", "anthropic"),
                               ("claude", "anthropic")]:
            with self.subTest(text=text):
                self.assertEqual(api.parse_provider(text), expected)
                self.assertEqual(api.settings_from_config({"OllamaChat.Provider": text}).provider, expected)

    def test_case_and_quotes(self):
        self.assertEqual(api.parse_provider(' "OpenRouter" '), "openai")
        self.assertEqual(api.parse_provider("'Claude'"), "anthropic")
        self.assertEqual(api.parse_provider("\tANTHROPIC\t"), "anthropic")

    def test_unknown_falls_back_to_ollama(self):
        self.assertEqual(api.parse_provider("gemini"), "ollama")
        self.assertEqual(api.parse_provider("   "), "ollama")

    def test_alias_gets_the_right_request_shape(self):
        s = api.settings_from_config({"OllamaChat.Provider": "openrouter", "OllamaChat.Url": "http://x/v1/chat"})
        self.assertEqual(s.provider, "openai")


class RagTests(unittest.TestCase):
    def test_preprocess_deletes_punctuation_and_lowercases(self):
        self.assertEqual(rag.preprocess_text("It's A Test, ok?"), "its a test ok")

    def test_tokenize_splits_on_whitespace(self):
        self.assertEqual(rag.tokenize_text(" a\tb\n c  "), ["a", "b", "c"])

    def test_cosine_one_matching_term(self):
        # vocabulary {cat, sat, dog, ran}; query "Cat!" -> cat=1; entry "Cat cat sat" -> cat=2, sat=1
        # cos = (1*2) / (1 * sqrt(5))
        s = rag.RagSystem([rag.RagEntry("e1", "Cat", "cat sat"), rag.RagEntry("e2", "Dog", "dog ran")])
        self.assertAlmostEqual(s.similarity("Cat!", s.entries[0]), 2 / math.sqrt(5), places=6)
        self.assertEqual(s.similarity("Cat!", s.entries[1]), 0.0)
        hits = s.retrieve("Cat!", 3, 0.3)
        self.assertEqual([h.entry.id for h in hits], ["e1"])

    def test_apostrophe_is_deleted_not_split(self):
        # vocabulary {t, its, fine}; query "it's" -> its=1; entry "T its fine" -> 1,1,1; cos = 1/sqrt(3)
        s = rag.RagSystem([rag.RagEntry("e", "T", "its fine")])
        self.assertAlmostEqual(s.similarity("it's", s.entries[0]), 1 / math.sqrt(3), places=6)

    def test_keywords_count_toward_the_entry_vector(self):
        # vocabulary {a, x, y, z}; entry "A x y z z" -> (1,1,1,2); query "z" -> (0,0,0,1); cos = 2/sqrt(7)
        s = rag.RagSystem([rag.RagEntry("e", "A", "x y", ["z z"])])
        self.assertAlmostEqual(s.similarity("z", s.entries[0]), 2 / math.sqrt(7), places=6)

    def test_threshold_and_limit_and_order(self):
        s = rag.RagSystem([rag.RagEntry("a", "A", "cat"), rag.RagEntry("b", "B", "cat cat dog"),
                           rag.RagEntry("c", "C", "dog")])
        hits = s.retrieve("cat", 1, 0.3)
        self.assertEqual(len(hits), 1)
        # cos("cat", "A cat") = 1/sqrt(2) = 0.707; cos("cat", "B cat cat dog") = 2/sqrt(6) = 0.816
        self.assertEqual(hits[0].entry.id, "b")
        self.assertEqual(s.retrieve("cat", 5, 0.99), [])

    def test_min_query_words_skips_short_queries(self):
        s = rag.RagSystem([rag.RagEntry("mana", "Mana Surges", "bring 5 mana crystals"),
                           rag.RagEntry("trainer", "Warrior Trainer", "the warrior trainer is in Northshire")])
        # off by default: a bare "mana" retrieves the quest
        self.assertEqual([h.entry.id for h in s.retrieve("mana", 3, 0.3)], ["mana"])
        self.assertEqual([h.entry.id for h in s.retrieve("mana", 3, 0.3, None, 0.0, 0)], ["mana"])
        # one real word is fewer than 2, whatever the punctuation and case
        self.assertEqual(s.retrieve("MANA!!", 3, 0.3, None, 0.0, 2), [])
        # common words do not count toward the minimum, even with RAGIgnoreCommonWords off
        self.assertEqual(s.retrieve("where is the mana", 3, 0.0, None, 0.0, 2), [])
        self.assertEqual(s.retrieve("the is in of", 3, 0.0, None, 0.0, 1), [])
        # two real words pass, and the usual threshold still decides what is returned
        self.assertEqual([h.entry.id for h in s.retrieve("warrior trainer", 3, 0.3, None, 0.0, 2)], ["trainer"])
        self.assertEqual([h.entry.id for h in s.retrieve("where is the warrior trainer", 3, 0.3, None, 0.0, 2)],
                         ["trainer"])

    def test_location_boost_reorders_but_never_admits(self):
        # "cat" vs "A cat" (same text apart from the zone word) -> equal raw scores
        s = rag.RagSystem([rag.RagEntry("far", "Cat", "cat in Westfall"),
                           rag.RagEntry("near", "Cat", "cat in Elwynn Forest"),
                           rag.RagEntry("lowzone", "Dog", "dog dog dog dog cat Elwynn Forest")])
        plain = s.retrieve("cat", 3, 0.3)
        self.assertEqual([h.entry.id for h in plain], ["far", "near"])          # ties keep load order
        self.assertEqual([h.entry.id for h in s.retrieve("cat", 3, 0.3, ["Elwynn Forest"], 0.0)],
                         ["far", "near"])                                        # boost 0 == today
        boosted = s.retrieve("cat", 3, 0.3, ["Elwynn Forest"], 0.5)
        self.assertEqual([h.entry.id for h in boosted], ["near", "far"])
        self.assertAlmostEqual(boosted[0].similarity, plain[1].similarity)      # similarity stays raw
        # lowzone is same-zone but below the threshold on its raw score: still out
        self.assertNotIn("lowzone", [h.entry.id for h in s.retrieve("cat", 3, 0.3, ["Elwynn Forest"], 5.0)])

    def test_sparse_retrieve_matches_dense_similarity(self):
        entries = [rag.RagEntry("a", "Kobold Candles", "Collect 8 Large Candle, dropped by Kobold Miner", ["goldshire"]),
                   rag.RagEntry("b", "Trainer", "Warrior Trainer is in Northshire", []),
                   rag.RagEntry("c", "Dup", "candle candle candle", ["x y"])]
        s = rag.RagSystem(entries)
        for q in ["where are the kobold candles?", "zzz unknown words", "warrior in northshire abbey", "candle", ""]:
            expected = {e.id: s.similarity(q, e) for e in entries}
            got = {r.entry.id: r.similarity for r in s.retrieve(q, 10, 0.0)} if q else {}
            for eid, sim in got.items():
                self.assertAlmostEqual(sim, expected[eid], places=9, msg=(q, eid))
            self.assertEqual(sorted(got) if q else [], sorted(entries and [e.id for e in entries]) if q else [])

    def test_ignore_common_words_filters_entries_and_query_and_sparse_matches_dense(self):
        entries = [rag.RagEntry("a", "The Hunt", "where is the hunter trainer in durotar"),
                   rag.RagEntry("b", "Other", "the is of in")]
        plain, filt = rag.RagSystem(entries), rag.RagSystem(entries, ignore_common_words=True)
        self.assertIn("the", plain.vocabulary)
        self.assertNotIn("the", filt.vocabulary)
        self.assertEqual(filt.retrieve("the is in of", 5, 0.0)[0].similarity if filt.retrieve("the is in of", 5, 0.0) else 0, 0)
        self.assertGreater(plain.retrieve("the is in of", 5, 0.3)[0].similarity, 0.3)       # stop words alone matched
        self.assertEqual(filt.retrieve("the is in of", 5, 0.01), [])
        for q in ["where is the hunter trainer", "durotar hunt"]:
            for e in entries:
                got = {r.entry.id: r.similarity for r in filt.retrieve(q, 5, 0.0)}
                self.assertAlmostEqual(got.get(e.id, 0.0), filt.similarity(q, e), places=9)

    def test_sparse_filter_and_boost_compose(self):
        entries = [rag.RagEntry("far", "Trainer", "the warrior trainer is in Westfall"),
                   rag.RagEntry("near", "Trainer", "the warrior trainer is in Elwynn Forest"),
                   rag.RagEntry("stop", "Other", "the is of in Elwynn Forest"),
                   rag.RagEntry("low", "Wolf", "wolf wolf wolf wolf warrior Elwynn Forest")]
        s = rag.RagSystem(entries, ignore_common_words=True)
        q = "where is the warrior trainer"
        plain = s.retrieve(q, 5, 0.3)
        self.assertEqual([h.entry.id for h in plain], ["far", "near"])
        boosted = s.retrieve(q, 5, 0.3, ["Elwynn Forest"], 0.5)
        self.assertEqual([h.entry.id for h in boosted], ["near", "far"])
        # similarity stays the raw sparse score, equal to the dense reference
        self.assertAlmostEqual(boosted[0].similarity, s.similarity(q, entries[1]), places=9)
        # filtered stop words never match, and a boost cannot admit a below-threshold same-zone entry
        self.assertNotIn("stop", [h.entry.id for h in s.retrieve(q, 5, 0.01, ["Elwynn Forest"], 5.0)])
        self.assertNotIn("low", [h.entry.id for h in s.retrieve(q, 5, 0.3, ["Elwynn Forest"], 5.0)])

    def test_format_info(self):
        s = rag.RagSystem([rag.RagEntry("a", "A", "one"), rag.RagEntry("b", "B", "two")])
        hits = [rag.RagResult(s.entries[0], 1.0), rag.RagResult(s.entries[1], 0.5)]
        self.assertEqual(s.format_info(hits), "- A: one\n- B: two")

    def test_shipped_data_loads(self):
        data = HERE.parent.parent / "data" / "rag"
        if not data.is_dir():
            self.skipTest("no data/rag")
        s = rag.RagSystem.from_directory(data)
        self.assertGreater(len(s.entries), 10)


class ProcessResponseTests(unittest.TestCase):
    def p(self, raw, bot="Bob", **kw):
        return pp.process_llm_response(raw, bot, **kw)[0]

    def test_quote_unwrap(self):
        self.assertEqual(self.p('"Hello there"'), "Hello there")
        self.assertEqual(self.p("'Hello there'"), "Hello there")

    def test_inner_quote_blocks_unwrap(self):
        self.assertEqual(self.p('"Hi" he said "yo"'), '"Hi" he said "yo"')

    def test_slash_emote_only_at_start_or_end(self):
        pe = lambda raw: pp.extract_emote_tag(raw.encode())
        for raw, text in [("/wave hey there", "hey there"), ("hey there /wave", "hey there"),
                          ("hey there /wave!", "hey there !"), ("/wave", "")]:
            with self.subTest(raw=raw):
                t, found = pe(raw)
                self.assertEqual((t.decode(), found), (text, "wave"))
        for raw in ["follow me or just type /follow and click on me",
                    "no clue, maybe try /follow? though honestly ...",
                    "they dont want us to know ..., but /follow is how you do it",
                    "just type /follow", "Use /Follow.", "and/or", "see http://x.com/wave now"]:
            with self.subTest(raw=raw):
                t, found = pe(raw)
                self.assertEqual((t.decode(), found), (raw, ""))

    def test_think_tags_and_speaker_prefix(self):
        self.assertEqual(self.p("<think>hmm</think>Bob: yo what's up"), "yo what's up")
        self.assertEqual(self.p("<think>cut off mid thought"), "")
        self.assertEqual(self.p("stray</think>kept"), "kept")

    def test_prefix_forms(self):
        self.assertEqual(self.p("[Bob] hi"), "hi")
        self.assertEqual(self.p("<bob> hi"), "hi")
        self.assertEqual(self.p("Warning: lava"), "Warning: lava")      # not this bot's name
        self.assertEqual(self.p("Bobby: hi"), "Bobby: hi")               # name must be followed by : or -

    def test_gesture_star_form_is_removed_and_reported(self):
        text, emote = pp.process_llm_response("*waves* hello", "Bob")
        self.assertEqual((text, emote), ("hello", "waves"))

    def test_bracket_and_slash_forms(self):
        self.assertEqual(self.p("hi there [emote:wave]"), "hi there")
        self.assertEqual(self.p("/wave hi there"), "hi there")
        self.assertEqual(self.p("hi /wave there"), "hi /wave there")    # mid-sentence: left alone
        self.assertEqual(self.p("and/or maybe"), "and/or maybe")         # not an emote: left alone

    def test_emphasis_keeps_the_word(self):
        self.assertEqual(self.p("that was *really* bad"), "that was really bad")

    def test_whole_line_stage_direction_is_dropped(self):
        self.assertEqual(self.p("*nods slowly at the guard*"), "")

    def test_one_word_at_the_edge_is_a_gesture_even_if_unknown(self):
        text, emote = pp.process_llm_response("*grunts* fine.", "Bob")
        self.assertEqual(text, "fine.")

    def test_markdown(self):
        self.assertEqual(self.p("**bold** and `code`"), "bold and code")
        self.assertEqual(self.p("- item"), "item")
        self.assertEqual(self.p("# Heading"), "Heading")
        self.assertEqual(self.p("a ```x = 1``` b"), "a b")
        # the emote extractor removes asterisk spans before StripMarkdown, so the markers go either way
        self.assertEqual(self.p("**bold** x", strip_markdown_on=False), "bold x")
        self.assertEqual(self.p("__u__ ~~s~~", strip_markdown_on=False), "__u__ ~~s~~")

    def test_decorative_unicode(self):
        self.assertEqual(self.p("It’s — ok… \U0001F600"), "It's - ok...")
        self.assertEqual(self.p("café"), "café")
        self.assertEqual(self.p("—", strip_decorative_on=False), "—")

    def test_whitespace_collapse(self):
        self.assertEqual(self.p("  a \n\n b\tc  "), "a b c")

    def test_clamp_prefers_a_sentence(self):
        self.assertEqual(pp.clamp_reply_length(b"aaaa. " + b"b" * 50, 30), b"aaaa.")

    def test_clamp_falls_back_to_word_boundary(self):
        # head = "one two three four f"; last space at index 18 > 10
        self.assertEqual(pp.clamp_reply_length(b"one two three four five six seven", 20), b"one two three four")

    def test_clamp_never_cuts_inside_a_utf8_sequence(self):
        # 'e acute' is 2 bytes; max_len lands between them, so the cut backs off one byte
        text = ("a" * 9 + "é" + "b" * 10).encode()
        self.assertEqual(pp.clamp_reply_length(text, 10), b"a" * 9)

    def test_clamp_zero_means_unlimited(self):
        self.assertEqual(pp.clamp_reply_length(b"x" * 500, 0), b"x" * 500)

    def test_max_length_applies_in_bytes(self):
        out = self.p("word " * 100, max_reply_length=40)
        self.assertLessEqual(len(out.encode()), 40)
        self.assertTrue(out.endswith("word"))

    def test_empty(self):
        self.assertEqual(self.p(""), "")


class SkipTokenTests(unittest.TestCase):
    """ApplySkipToken in src/mod-ollama-chat_response.cpp."""

    def apply(self, text, token="[skip]"):
        return pp.apply_skip_token(text, token)

    def test_only_the_token_is_a_skip(self):
        for text in ["[skip]", "  [SKIP]  ", "[Skip].", '"[skip]"', "*[skip]*", "...[skip]!!", "[skip] [skip]"]:
            with self.subTest(text=text):
                self.assertTrue(self.apply(text)[1])

    def test_starting_with_the_token_is_a_skip(self):
        self.assertTrue(self.apply("[skip] that was not for me")[1])
        self.assertTrue(self.apply('"[skip]" not aimed at me')[1])

    def test_token_inside_a_longer_reply_is_stripped_and_the_rest_kept(self):
        self.assertEqual(self.apply("ok drinking [skip] brb"), ("ok drinking brb", False))
        self.assertEqual(self.apply("np [SKIP]"), ("np", False))
        self.assertEqual(self.apply("a [skip] b [skip] c"), ("a b c", False))

    def test_no_token_means_untouched(self):
        self.assertEqual(self.apply("ok drinking"), ("ok drinking", False))
        self.assertEqual(self.apply("skip it"), ("skip it", False))     # the bare word is not the token

    def test_empty_token_is_off(self):
        self.assertEqual(self.apply("[skip]", ""), ("[skip]", False))
        self.assertEqual(self.apply("", ""), ("", False))

    def test_token_without_brackets(self):
        self.assertTrue(self.apply("SKIP.", "skip")[1])
        self.assertEqual(self.apply("no skip needed", "skip"), ("no needed", False))

    def test_a_plain_word_token_matches_only_as_a_whole_token(self):
        self.assertEqual(self.apply("lets skip this pull", "skip"), ("lets this pull", False))
        self.assertEqual(self.apply("skipping the trash", "skip"), ("skipping the trash", False))
        self.assertEqual(self.apply("reskip it", "skip"), ("reskip it", False))
        self.assertEqual(self.apply("no skip, skipping", "skip"), ("no , skipping", False))
        # a bare word inside a multi-byte word is not a token either
        self.assertEqual(self.apply("skip\u00e9 now", "skip"), ("skip\u00e9 now", False))
        # a bracketed token needs no boundary on its bracket side
        self.assertTrue(self.apply("x[skip]", "[skip]")[1] is False)
        self.assertEqual(self.apply("hi[skip]", "[skip]"), ("hi", False))

    def test_gesture_tag_with_the_token_is_a_skip(self):
        for text in ["[emote:shrug] [skip]", "[skip] [emote:shrug]", "*shrugs* [skip]", "[emote:wave]  [SKIP]  ",
                     "/shrug [skip]"]:
            with self.subTest(text=text):
                self.assertTrue(self.apply(text)[1])
        # a real sentence next to a gesture and the token is still a reply
        self.assertEqual(self.apply("[emote:wave] hi [skip]")[1], False)

    def test_a_removal_that_leaves_only_punctuation_is_a_skip(self):
        self.assertTrue(self.apply("ok? [skip]", "ok? [skip]")[1])
        self.assertEqual(self.apply("... [skip] ...")[1], True)


class ActionTagTests(unittest.TestCase):
    """OllamaActions_ExtractTag in src/mod-ollama-chat_actions.cpp."""

    def test_tag_is_removed_and_its_verb_kept(self):
        self.assertEqual(pp.extract_action_tag("sure, one sec [do:water]"), ("sure, one sec", "water", ""))
        self.assertEqual(pp.extract_action_tag("sure [do:water]."), ("sure.", "water", ""))
        self.assertEqual(pp.extract_action_tag("on it (do:healthstone)"), ("on it", "healthstone", ""))
        self.assertEqual(pp.extract_action_tag("[ DO : Water ] here"), ("here", "water", ""))
        self.assertEqual(pp.extract_action_tag("np [do:buff Bob]"), ("np", "buff", "Bob"))

    def test_only_the_first_tag_counts_and_all_are_removed(self):
        # the double spaces left behind are collapsed by the clean-up that runs next
        self.assertEqual(pp.extract_action_tag("a [do:water] b [do:food] c"), ("a  b  c", "water", ""))

    def test_cut_off_tag_at_the_end_is_taken(self):
        self.assertEqual(pp.extract_action_tag("coming up [do:wat"), ("coming up", "wat", ""))

    def test_not_a_tag(self):
        for text in ["no tag here", "[dont] do that", "(done: yes)", "[emote:wave] hi"]:
            with self.subTest(text=text):
                self.assertIsNone(pp.extract_action_tag(text))

    def test_tag_only_reply_leaves_no_text(self):
        self.assertEqual(pp.extract_action_tag("[do:water]"), ("", "water", ""))


class ApiTests(unittest.TestCase):
    def cfg(self, **kw):
        base = dict(provider="anthropic", url="https://example.invalid/v1/messages", model="m",
                    system_prompt="SYS", num_predict=100, temperature=0.8, api_key="sekrit")
        base.update(kw)
        return api.Settings(**base)

    def test_anthropic_request(self):
        r = api.build_anthropic_request(self.cfg(stop="a, b"), "hello")
        self.assertEqual(r["max_tokens"], 100)
        self.assertEqual(r["system"], "SYS")
        self.assertEqual(r["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(r["stop_sequences"], ["a", "b"])
        self.assertEqual(r["temperature"], 0.8)
        self.assertEqual(r["thinking"], {"type": "disabled"})     # think mode is off, said explicitly
        self.assertNotIn("top_k", r)
        self.assertNotIn("top_p", r)

    def test_anthropic_defaults_and_omissions(self):
        r = api.build_anthropic_request(self.cfg(system_prompt="", num_predict=0, top_k=40), "x")
        self.assertEqual(r["max_tokens"], 1024)
        self.assertNotIn("system", r)
        self.assertEqual(r["top_k"], 40)

    def test_ollama_request_omits_default_sampling(self):
        r = api.build_ollama_request(self.cfg(provider="ollama"), "hello")
        self.assertEqual(r["options"], {"num_predict": 100})
        self.assertIs(r["think"], False)
        self.assertEqual(r["system"], "SYS")
        r = api.build_ollama_request(self.cfg(provider="ollama", temperature=0.5, num_ctx=2048), "hello")
        self.assertEqual(r["options"], {"num_predict": 100, "temperature": 0.5, "num_ctx": 2048})

    def test_openai_request(self):
        r = api.build_openai_request(self.cfg(provider="openai"), "hello")
        self.assertEqual([m["role"] for m in r["messages"]], ["system", "user"])
        self.assertEqual(r["max_tokens"], 100)
        self.assertIn("top_p", r)

    def test_headers(self):
        h = dict(api.build_request_headers(self.cfg()))
        self.assertEqual(h, {"anthropic-version": "2023-06-01", "x-api-key": "sekrit"})
        h = dict(api.build_request_headers(self.cfg(provider="openai")))
        self.assertEqual(h, {"Authorization": "Bearer sekrit"})
        h = dict(api.build_request_headers(self.cfg(provider="openai", api_key_header="authorization")))
        self.assertEqual(h, {"authorization": "Bearer sekrit"})

    def test_key_is_not_in_repr(self):
        self.assertNotIn("sekrit", repr(self.cfg()))

    def test_parse_anthropic(self):
        body = '{"content":[{"type":"text","text":"hi"},{"type":"thinking","thinking":"..."}],"usage":{"input_tokens":10,"output_tokens":3}}'
        p = api.parse_anthropic_body(body)
        self.assertEqual((p.text, p.thinking, p.input_tokens, p.output_tokens), ("hi", "...", 10, 3))
        self.assertIn("bad", api.parse_anthropic_body('{"type":"error","error":{"message":"bad"}}').error)

    def test_parse_ollama_and_openai(self):
        p = api.parse_ollama_body('{"response":"hi","eval_count":4,"prompt_eval_count":9}')
        self.assertEqual((p.text, p.input_tokens, p.output_tokens), ("hi", 9, 4))
        p = api.parse_openai_body('{"choices":[{"message":{"content":"yo"}}],"usage":{"prompt_tokens":5,"completion_tokens":2}}')
        self.assertEqual((p.text, p.input_tokens, p.output_tokens), ("yo", 5, 2))

    def test_resolve_key(self):
        self.assertEqual(api.resolve_api_key("A", "anthropic", {"ANTHROPIC_API_KEY": " k "}), "k")
        self.assertEqual(api.resolve_api_key("A", "ollama", {"ANTHROPIC_API_KEY": "k"}), "")
        self.assertEqual(api.resolve_api_key("A", "anthropic", {"A": "x", "ANTHROPIC_API_KEY": "k"}), "x")

    def test_retry_on_429_then_success(self):
        calls, sleeps = [], []

        class Resp:
            status = 200

            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b'{"content":[{"type":"text","text":"ok"}]}'

        def opener(req, timeout):
            calls.append(req)
            if len(calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "slow", {"Retry-After": "3"}, None)
            return Resp()

        res = api.query(self.cfg(rate_limit_retries=2), "x", opener=opener, sleep=sleeps.append)
        self.assertTrue(res.ok)
        self.assertEqual((res.text, len(calls), sleeps), ("ok", 2, [3]))

    def test_retries_are_bounded(self):
        calls, sleeps = [], []

        def opener(req, timeout):
            calls.append(1)
            raise urllib.error.HTTPError(req.full_url, 529, "busy", {}, None)

        res = api.query(self.cfg(rate_limit_retries=2, rate_limit_max_wait=15), "x", opener=opener,
                        sleep=sleeps.append)
        self.assertFalse(res.ok)
        self.assertEqual((len(calls), sleeps), (3, [2, 4]))

    def run_with_rejections(self, rejections):
        """api.query against a server that rejects the first requests with these 400 messages. Returns the
        request bodies it was sent and the result."""
        import io
        import json
        api._LEARNED.clear()
        self.addCleanup(api._LEARNED.clear)
        bodies, queue = [], list(rejections)

        class Resp:
            status = 200

            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b'{"content":[{"type":"text","text":"ok"}]}'

        def opener(req, timeout):
            bodies.append(json.loads(req.data))
            if queue:
                msg = queue.pop(0)
                raise urllib.error.HTTPError(req.full_url, 400, "bad", {},
                                             io.BytesIO(json.dumps({"error": {"message": msg}}).encode()))
            return Resp()

        res = api.query(self.cfg(model="haiku-test"), "x", opener=opener, sleep=lambda s: None)
        return bodies, res

    def test_a_model_that_rejects_temperature_gets_it_dropped_and_is_remembered(self):
        bodies, res = self.run_with_rejections(["`temperature` is deprecated for this model."])
        self.assertTrue(res.ok)
        self.assertIn("temperature", bodies[0])
        self.assertNotIn("temperature", bodies[1])
        self.assertEqual(bodies[1]["thinking"], {"type": "disabled"})
        # remembered: the next request does not carry it
        self.assertNotIn("temperature", api.build_request(self.cfg(model="haiku-test"), "y"))

    def test_a_model_that_rejects_thinking_disabled_steps_to_effort_low_then_to_neither(self):
        bodies, res = self.run_with_rejections(["thinking: disabled is not supported for this model",
                                                "output_config.effort is not supported"])
        self.assertTrue(res.ok)
        self.assertEqual(bodies[0]["thinking"], {"type": "disabled"})
        self.assertEqual(bodies[1]["output_config"], {"effort": "low"})
        self.assertNotIn("thinking", bodies[1])
        self.assertNotIn("output_config", bodies[2])
        self.assertNotIn("thinking", bodies[2])

    def test_an_unrelated_400_is_not_retried(self):
        bodies, res = self.run_with_rejections(["prompt is too long"])
        self.assertFalse(res.ok)
        self.assertEqual(len(bodies), 1)

    def test_non_retryable_status(self):
        calls = []

        def opener(req, timeout):
            calls.append(1)
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, None)

        res = api.query(self.cfg(), "x", opener=opener, sleep=lambda s: None)
        self.assertEqual((res.ok, len(calls)), (False, 1))


class MetricsTests(unittest.TestCase):
    def test_metrics(self):
        replies = ["lol nice", "Lol again", "yo what", "Fine weather today", "Fine weather today!"]
        m = metrics.compute(replies, 1, metrics.DEFAULT_OPENERS, ["weather"])
        self.assertEqual(m["slang_open_pct"], 60.0)
        self.assertEqual(m["distinct_opener_ratio"], 0.6)                  # lol, lol, yo, fine, fine -> 3 of 5
        self.assertEqual(m["failures"], 1)

    def test_distinct_opener_counts_words(self):
        m = metrics.compute(["lol a", "Lol b", "yo c", "fine d"], 0, ["lol"], [])
        self.assertEqual(m["distinct_opener_ratio"], 0.75)                  # lol, yo, fine over 4

    def test_banned_whole_word_and_phrase(self):
        m = metrics.compute(["Lich King wins", "the lichking", "I like Arena. arena!"], 0, [],
                            ["lich king", "arena"])
        self.assertEqual(m["banned_hits"], 3)
        self.assertEqual(dict(m["banned_top"]), {"arena": 2, "lich king": 1})

    def test_near_duplicates(self):
        m = metrics.compute(["see you in the tavern", "see you in the tavern!", "completely different"], 0, [], [])
        self.assertAlmostEqual(m["near_dup_pct"], round(100 / 3, 1))

    def test_skips_are_counted_apart_from_replies(self):
        m = metrics.compute(["ok", "np"], 1, [], [], skipped=2)
        self.assertEqual((m["replies"], m["skipped"], m["skip_pct"], m["failures"]), (2, 2, 50.0, 1))
        self.assertEqual(metrics.compute([], 0, [], [])["skip_pct"], 0.0)

    def test_confused_replies(self):
        m = metrics.compute(["what? ok paladins dont need mana", "huh", "what time is it", "ok drinking",
                             "wait for mana", "what do you mean"], 0, [], [])
        self.assertEqual(m["confused_pct"], round(100 * 3 / 6, 1))

    def test_word_stats(self):
        m = metrics.compute(["a b", "a b c d"], 0, [], [])
        self.assertEqual((m["words_mean"], m["words_stdev"]), (3.0, 1.0))


DIST = HERE.parent.parent / "conf" / "mod_ollama_chat.conf.dist"


@unittest.skipUnless(DIST.exists(), "needs conf/mod_ollama_chat.conf.dist")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conf = build_conf.parse_conf_text(DIST.read_text(encoding="utf-8"))
        cls.cfg = render.Config(cls.conf)

    BOT = dict(name="Thalrin", level=12, **{"class": "warrior"}, race="dwarf", gender="Male", role="arms warrior",
               faction="Alliance", guild="No Guild", group_status="Solo", gold=3, area="Kharanos",
               zone="Dun Morogh", map="Eastern Kingdoms", personality="CASUAL")
    PLAYER = dict(name="Aveline", level=12, **{"class": "mage"}, race="human", gender="Female", role="frost mage",
                  faction="Alliance", guild="No Guild", group_status="Solo", gold=5, distance=8.5)

    def reply_case(self, **kw):
        case = dict(id="t", path="reply", message="hi", bot=self.BOT, player=self.PLAYER)
        case.update(kw)
        return case

    def test_reply_matches_the_template_by_hand(self):
        cfg = render.Config({**self.conf, "OllamaChat.ChatPromptTemplate": "{bot_name}|{player_message}|{extra_info}|{chat_history}|{sentiment_info}|{bot_personality_name}",
                             "OllamaChat.ChatExtraInfoTemplate": "{bot_race}/{player_distance}/{bot_zone}",
                             "OllamaChat.GestureChance": "0"})
        r = render.render_case(cfg, self.reply_case(), {}, None, 0)
        self.assertEqual(r.prompt, "Thalrin|hi|dwarf/8.5/Dun Morogh|||default")

    def chat_cfg(self, template="{chat_channel}|{addressed}|{situation}|", **extra):
        return render.Config({**self.conf, "OllamaChat.ChatPromptTemplate": template, "OllamaChat.GestureChance": "0",
                              **{"OllamaChat." + k: v for k, v in extra.items()}})

    def test_channel_phrases(self):
        for channel, phrase in [("party", "in party chat"), ("raid", "in raid chat"), ("guild", "in guild chat"),
                                ("officer", "in officer chat"), ("whisper", "in a whisper to you"),
                                ("say", "out loud nearby"), ("yell", "in a yell")]:
            with self.subTest(channel=channel):
                out = render.render_case(self.chat_cfg(), self.reply_case(channel=channel), {}, None, 0).prompt
                self.assertTrue(out.startswith(phrase + "|"), out)

    def test_custom_channel_uses_the_real_name(self):
        case = self.reply_case(channel="channel", channel_name="General - Elwynn Forest")
        out = render.render_case(self.chat_cfg(), case, {}, None, 0).prompt
        self.assertTrue(out.startswith("in the General - Elwynn Forest channel|"), out)
        out = render.render_case(self.chat_cfg(), self.reply_case(channel="channel"), {}, None, 0).prompt
        self.assertTrue(out.startswith("in the public channel|"), out)

    def test_phrases_follow_the_config(self):
        cfg = self.chat_cfg(**{"ChannelPhrase.Party": "in the group chat"})
        out = render.render_case(cfg, self.reply_case(channel="party"), {}, None, 0).prompt
        self.assertTrue(out.startswith("in the group chat|"), out)

    def test_addressed_phrases(self):
        cfg = self.chat_cfg()
        got = lambda **kw: render.render_case(cfg, self.reply_case(**kw), {}, None, 0).prompt.split("|")[1]
        self.assertEqual(got(channel="party", addressed="named"), "They named you.")
        self.assertEqual(got(channel="party", addressed="open"), "It was not aimed at anyone in particular.")
        # a follow-up in a conversation the bot already has: empty unless the config says something
        self.assertEqual(got(channel="party", addressed="conversation"), "")
        # a whisper is for the bot whatever `addressed` says, and its text is empty by default
        for state in ("named", "conversation", "open"):
            self.assertEqual(got(channel="whisper", addressed=state), "")

    def test_conversation_phrase_follows_the_config(self):
        cfg = self.chat_cfg(**{"Addressed.Conversation": "You are already talking with them."})
        got = lambda **kw: render.render_case(cfg, self.reply_case(**kw), {}, None, 0).prompt.split("|")[1]
        self.assertEqual(got(channel="party", addressed="conversation"), "You are already talking with them.")
        self.assertEqual(got(channel="party", addressed="open"), "It was not aimed at anyone in particular.")
        self.assertEqual(got(channel="whisper", addressed="conversation"), "")

    def test_old_cases_render_as_said_aloud_and_not_aimed(self):
        out = render.render_case(self.chat_cfg(), self.reply_case(), {}, None, 0).prompt
        self.assertEqual(out, "out loud nearby|It was not aimed at anyone in particular.||")

    def test_bad_channel_or_addressed_is_a_case_error(self):
        for kw in (dict(channel="shout"), dict(addressed="yes"), dict(addressed=True), dict(addressed=False)):
            with self.subTest(kw=kw), self.assertRaises(render.CaseError):
                render.render_case(self.chat_cfg(), self.reply_case(**kw), {}, None, 0)

    def test_situation_is_wrapped_by_the_template_and_off_without_one(self):
        details = "not in combat; you: tank, 100% HP"
        off = render.render_case(self.chat_cfg(), self.reply_case(situation=details), {}, None, 0).prompt
        self.assertEqual(off, "out loud nearby|It was not aimed at anyone in particular.||")
        on = self.chat_cfg(SituationTemplate="Situation: {details}.")
        out = render.render_case(on, self.reply_case(situation=details), {}, None, 0).prompt
        self.assertEqual(out, "out loud nearby|It was not aimed at anyone in particular.|Situation: not in combat; you: tank, 100% HP.|")
        # no situation in the case: nothing, not an empty wrapper
        out = render.render_case(on, self.reply_case(), {}, None, 0).prompt
        self.assertEqual(out, "out loud nearby|It was not aimed at anyone in particular.||")

    def test_history_block_and_missing_footer_without_history(self):
        cfg = render.Config({**self.conf, "OllamaChat.ChatPromptTemplate": "[{chat_history}]",
                             "OllamaChat.GestureChance": "0"})
        none = render.render_case(cfg, self.reply_case(), {}, None, 0).prompt
        self.assertEqual(none, "[]")
        hist = render.render_case(cfg, self.reply_case(history=[{"player": "a", "bot": "b"}]), {}, None, 0).prompt
        self.assertEqual(hist, "[Recent chats with Aveline. Use only for context. Reply to the new message."
                               "Aveline said: a\\nYou said: b\\nNEW MESSAGE from Aveline: hi]")

    def test_missing_case_value_names_case_and_placeholder(self):
        bot = {k: v for k, v in self.BOT.items() if k != "race"}
        with self.assertRaises(render.CaseError) as ctx:
            render.render_case(self.cfg, self.reply_case(bot=bot), {}, None, 0)
        self.assertIn("'t'", str(ctx.exception))
        self.assertIn("bot_race", str(ctx.exception))

    def test_unknown_placeholder_in_config_gives_format_error(self):
        cfg = render.Config({**self.conf, "OllamaChat.ChatPromptTemplate": "{nope}"})
        r = render.render_case(cfg, self.reply_case(), {}, None, 0)
        self.assertTrue(r.format_error)

    def test_format_error_inside_a_sub_template_is_flagged(self):
        for key in ("ChatExtraInfoTemplate", "ChatHistoryLineTemplate"):
            with self.subTest(key=key):
                cfg = render.Config({**self.conf, "OllamaChat." + key: "{nope}", "OllamaChat.GestureChance": "0",
                                     "OllamaChat.ChatPromptTemplate": "A {extra_info} {chat_history}"})
                case = self.reply_case(history=[{"player": "a", "bot": "b"}])
                r = render.render_case(cfg, case, {}, None, 0)
                self.assertIn("[Format Error]", r.prompt)
                self.assertTrue(r.format_error)

    def test_topic_template_that_fails_to_format_is_a_case_error(self):
        cfg = render.Config({**self.conf, "OllamaChat.EnvCommentVendor": "Talk about {nope}",
                             "OllamaChat.RandomChatterPromptTemplate": "T {environment_info}"})
        case = dict(id="r", path="random", bot=self.BOT,
                    random=dict(env_template="OllamaChat.EnvCommentVendor", env_vars={"vendor_name": "x"}))
        with self.assertRaises(render.CaseError) as ctx:
            render.render_case(cfg, case, {}, None, 0)
        self.assertIn("drops such a topic", str(ctx.exception))

    def test_unformatted_guild_topic_keeps_braces(self):
        cfg = render.Config({**self.conf, "OllamaChat.GuildEnvCommentGuildRaid": "Raid {{x}} time",
                             "OllamaChat.RandomChatterPromptTemplate": "{environment_info}",
                             "OllamaChat.GestureChance": "0", "OllamaChat.RandomChatterPromptVariations": "",
                             "OllamaChat.RandomChatterQuestionVariations": ""})
        case = dict(id="r", path="random", bot=self.BOT,
                    random=dict(env_template="OllamaChat.GuildEnvCommentGuildRaid"))
        self.assertEqual(render.render_case(cfg, case, {}, None, 0).prompt, "Raid {{x}} time")

    def test_boolean_parsing_matches_string_to_bool(self):
        for text, default, expected in [("1", False, True), ("y", False, True), ("On", False, True),
                                        ("YES", False, True), ("true", False, True), ("0", True, False),
                                        ("n", True, False), ("off", True, False), ("no", True, False),
                                        ("false", True, False), ("garbage", True, True), ("garbage", False, False),
                                        ("", True, True)]:
            with self.subTest(text=text, default=default):
                self.assertEqual(render.Config({"OllamaChat.X": text}).boolean("X", default), expected)

    def test_empty_chat_template_is_a_case_error(self):
        cfg = render.Config({**self.conf, "OllamaChat.ChatPromptTemplate": ""})
        with self.assertRaises(render.CaseError):
            render.render_case(cfg, self.reply_case(), {}, None, 0)

    def test_personality_only_when_enabled(self):
        pers = {"CASUAL": "Chill."}
        cfg_on = render.Config({**self.conf, "OllamaChat.EnableRPPersonalities": "1",
                                "OllamaChat.ChatPromptTemplate": "{bot_personality}:{bot_personality_name}",
                                "OllamaChat.GestureChance": "0"})
        self.assertEqual(render.render_case(cfg_on, self.reply_case(), pers, None, 0).prompt, "Chill.:CASUAL")
        cfg_off = render.Config({**cfg_on.values, "OllamaChat.EnableRPPersonalities": "0"})
        out = render.render_case(cfg_off, self.reply_case(), pers, None, 0).prompt
        self.assertEqual(out, self.conf["OllamaChat.DefaultPersonalityPrompt"] + ":default")

    def test_random_is_deterministic_per_case_and_sample(self):
        case = dict(id="r", path="random", bot=self.BOT,
                    random=dict(env_template="OllamaChat.EnvCommentZoneLandmark",
                                env_vars=dict(area_name="Kharanos", zone_name="Dun Morogh")))
        a = render.render_case(self.cfg, case, {}, None, 1).prompt
        b = render.render_case(self.cfg, case, {}, None, 1).prompt
        self.assertEqual(a, b)
        self.assertNotEqual({render.render_case(self.cfg, case, {}, None, s).prompt for s in range(8)}, {a})

    def test_random_explicit_variation(self):
        cfg = render.Config({**self.conf, "OllamaChat.RandomChatterPromptTemplate": "T {environment_info}",
                             "OllamaChat.GestureChance": "0"})
        case = dict(id="r", path="random", bot=self.BOT,
                    random=dict(environment_info="You are bored.", variation="Say hi."))
        self.assertEqual(render.render_case(cfg, case, {}, None, 0).prompt, "T You are bored. Say hi.")

    def test_event_path(self):
        cfg = render.Config({**self.conf, "OllamaChat.EventChatterPromptTemplate": "{actor_name} {event_type} {event_detail} {sentiment_info}",
                             "OllamaChat.GestureChance": "0", "OllamaChat.EnableSentimentTracking": "0",
                             "OllamaChat.EventTypeLeveledUp": "leveled up"})
        case = dict(id="e", path="event", bot=self.BOT,
                    event=dict(actor_name="Grogg", kind="leveled_up", event_detail="29"))
        self.assertEqual(render.render_case(cfg, case, {}, None, 0).prompt, "Grogg leveled up 29 ")

    def test_event_type_text_follows_the_effective_config(self):
        base = {**self.conf, "OllamaChat.EventChatterPromptTemplate": "{event_type}",
                "OllamaChat.GestureChance": "0", "OllamaChat.EnableSentimentTracking": "0",
                "OllamaChat.EventTypeGotItem": "got item"}
        case = dict(id="e", path="event", bot=self.BOT, event=dict(actor_name="G", kind="loot", event_detail="x"))
        self.assertEqual(render.render_case(render.Config(base), case, {}, None, 0).prompt, "got item")
        renamed = render.Config({**base, "OllamaChat.EventTypeGotItem": "picked up loot"})
        self.assertEqual(render.render_case(renamed, case, {}, None, 0).prompt, "picked up loot")

    def test_every_event_kind_maps_to_a_dist_key(self):
        dist = (HERE.parents[1] / "conf" / "mod_ollama_chat.conf.dist").read_text(encoding="utf-8")
        keys = build_conf.parse_conf_text(dist)
        for kind, key in render.EVENT_KINDS.items():
            self.assertIn("OllamaChat." + key, keys, kind)
        for alias, kind in render.EVENT_KIND_ALIASES.items():
            self.assertIn(kind, render.EVENT_KINDS, alias)

    def test_unknown_or_missing_event_kind_is_a_case_error(self):
        cfg = render.Config(self.conf)
        for ev in (dict(actor_name="G", kind="exploded", event_detail="x"), dict(actor_name="G", event_detail="x")):
            with self.assertRaises(render.CaseError):
                render.render_case(cfg, dict(id="e", path="event", bot=self.BOT, event=ev), {}, None, 0)

    def test_rag_block_appended_with_newline(self):
        s = rag.RagSystem([rag.RagEntry("a", "Mage", "frost mages slow enemies")])
        cfg = render.Config({**self.conf, "OllamaChat.EnableRAG": "1", "OllamaChat.ChatPromptTemplate": "P",
                             "OllamaChat.RAGPromptTemplate": "INFO {rag_info}", "OllamaChat.GestureChance": "0"})
        r = render.render_case(cfg, self.reply_case(message="tell me about mage"), {}, s, 0)
        self.assertEqual(r.prompt, "PINFO - Mage: frost mages slow enemies\n")
        self.assertEqual(r.rag[0]["id"], "a")

    def test_rag_location_boost_uses_bot_zone_and_area(self):
        s = rag.RagSystem([rag.RagEntry("a", "Kobolds", "kobolds near Westfall"),
                           rag.RagEntry("b", "Kobolds", "kobolds near Elwynn Forest")])
        base = {**self.conf, "OllamaChat.EnableRAG": "1", "OllamaChat.ChatPromptTemplate": "P",
                "OllamaChat.RAGPromptTemplate": "{rag_info}", "OllamaChat.GestureChance": "0",
                "OllamaChat.RAGMaxRetrievedItems": "1"}
        case = self.reply_case(message="where are the kobolds")
        case["bot"] = {**case["bot"], "zone": "Elwynn Forest", "area": "UnknownArea"}
        off = render.render_case(render.Config(base), case, {}, s, 0)
        on = render.render_case(render.Config({**base, "OllamaChat.RAGLocationBoost": "0.5"}), case, {}, s, 0)
        self.assertEqual(off.rag[0]["id"], "a")
        self.assertEqual(on.rag[0]["id"], "b")

    def test_float_formatting_matches_fmt(self):
        self.assertEqual(render.f32_repr(8.5), "8.5")
        self.assertEqual(render.f32_repr(4.0), "4")
        self.assertEqual(render.f32_repr(0.05), "0.05")
        self.assertEqual(render.f32_repr(-1.0), "-1")

    def test_float_fixed_vs_scientific_boundaries(self):
        # {fmt} prints the shortest round-trip digits in fixed notation when the decimal exponent E
        # of the first digit is -4 <= E < 16, else in scientific notation with a 2-digit exponent.
        # Expected strings below follow that rule (10 -> E=1, 0.0001 -> E=-4, 1e-5 -> E=-5, 1e16 -> E=16).
        for value, expected in [(10, "10"), (20, "20"), (30, "30"), (40, "40"), (100, "100"), (1200, "1200"),
                                (0.0001, "0.0001"), (1e-5, "1e-05"), (1e16, "1e+16"), (12.5, "12.5"),
                                (1e15, "1000000000000000"), (0.00012, "0.00012"), (-20, "-20"), (0, "0")]:
            with self.subTest(value=value):
                self.assertEqual(render.f32_repr(float(value)), expected)

    def test_round_distance_renders_in_prompt(self):
        self.assertEqual(render._stringify(20.0), "20")


    def action_cfg(self, **extra):
        return self.chat_cfg(template="P.", **{"Actions.Enable": "1", **extra})

    def test_action_menu_follows_the_module_format(self):
        case = self.reply_case(channel="party", actions=["buff", "water"], buff_spell="Arcane Intellect")
        r = render.render_case(self.action_cfg(), case, {}, None, 0)
        self.assertTrue(r.actions_offered)
        self.assertEqual(r.prompt, "P. You can do these things for Aveline right now: [do:water] conjure water and "
                                   "trade it to them; [do:buff] cast Arcane Intellect on them. If they ask you for "
                                   "one of them, reply with a short line and end it with that tag. Use a tag only "
                                   "when asked, and at most one.")

    def test_no_action_menu_when_off_or_out_of_reach(self):
        base = dict(channel="party", actions=["water"])
        for cfg, kw in [(self.chat_cfg(template="P."), {}), (self.action_cfg(), {"channel": "say"}),
                        (self.action_cfg(), {"channel": "guild"}), (self.action_cfg(), {"same_group": False}),
                        (self.action_cfg(), {"actions": []}), (self.action_cfg(**{"Actions.Text.Water": ""}), {})]:
            with self.subTest(kw=kw):
                r = render.render_case(cfg, self.reply_case(**{**base, **kw}), {}, None, 0)
                self.assertEqual(r.prompt, "P.")
                self.assertFalse(r.actions_offered)

    def test_action_template_without_a_leading_space_gets_one(self):
        cfg = self.action_cfg(**{"Actions.PromptTemplate": "Menu: {bot_actions}"})
        r = render.render_case(cfg, self.reply_case(channel="whisper", actions=["healthstone"]), {}, None, 0)
        self.assertEqual(r.prompt, "P. Menu: [do:healthstone] make a healthstone and trade it to them")

    def test_summon_menu_lists_each_target(self):
        case = self.reply_case(channel="party", actions=["summon", "healthstone"], summon_targets=["Bob", "Mira"])
        r = render.render_case(self.action_cfg(**{"Actions.PromptTemplate": "Menu: {bot_actions}"}), case, {}, None, 0)
        self.assertEqual(r.prompt, "P. Menu: [do:healthstone] make a healthstone and trade it to them; "
                                   "[do:summon Bob] summon Bob here; [do:summon Mira] summon Mira here")
        with self.assertRaises(render.CaseError):
            render.render_case(self.action_cfg(), self.reply_case(channel="party", actions=["summon"]), {}, None, 0)

    def test_summon_entry_for_the_asker_says_you(self):
        case = self.reply_case(channel="whisper", actions=["summon"], summon_targets=["Aveline", "Bob"])
        r = render.render_case(self.action_cfg(**{"Actions.PromptTemplate": "Menu: {bot_actions}"}), case, {}, None, 0)
        self.assertEqual(r.prompt, "P. Menu: [do:summon Aveline] summon you here; [do:summon Bob] summon Bob here")

    def test_impossible_summon_gives_the_reason(self):
        line = " You cannot do the summon they are asking for right now, because "
        cfg = self.action_cfg(**{"Actions.PromptTemplate": "Menu: {bot_actions}"})
        r = render.render_case(cfg, self.reply_case(message="Summon pls", channel="party", actions=[],
                                                    summon_why="NobodyFar"), {}, None, 0)
        self.assertEqual(r.prompt, "P." + line + "everyone in the group is already close by.")
        self.assertFalse(r.actions_offered)
        # somebody else is on the menu, the one asked for is not
        r = render.render_case(cfg, self.reply_case(message="summon Bob?", channel="party", actions=["summon"],
                                                    summon_targets=["Carl"], summon_why="TargetCombat",
                                                    summon_about="Bob"), {}, None, 0)
        self.assertEqual(r.prompt, "P. Menu: [do:summon Carl] summon Carl here" + line + "Bob is in combat.")
        self.assertTrue(r.actions_offered)
        # switched off, not in the group, or not asked for: nothing extra
        for extra, kw in [({"Actions.Text.SummonNone": ""}, {}), ({"Actions.Text.Summon": ""}, {}),
                          ({"Actions.SummonWhy.NobodyFar": ""}, {}), ({}, {"same_group": False}),
                          ({"Actions.Keywords.Summon": ""}, {}), ({}, {"message": "nice pull, unsummoned"})]:
            with self.subTest(extra=extra, kw=kw):
                cfg = self.action_cfg(**{"Actions.PromptTemplate": "Menu: {bot_actions}", **extra})
                case = self.reply_case(**{"message": "summon me", "channel": "party", "actions": ["water"],
                                          "summon_why": "NobodyFar", **kw})
                self.assertNotIn("because", render.render_case(cfg, case, {}, None, 0).prompt)
        with self.assertRaises(render.CaseError):
            render.render_case(cfg, self.reply_case(message="summon", channel="party", summon_why="Bored"), {}, None, 0)

    def test_summon_reasons_match_the_module(self):
        root = Path(render.__file__).resolve().parents[2]
        dist = (root / "conf" / "mod_ollama_chat.conf.dist").read_text(encoding="utf-8")
        found = dict(re.findall(r'^OllamaChat\.Actions\.SummonWhy\.(\w+) = "(.*)"$', dist, re.MULTILINE))
        self.assertEqual(found, render.DEFAULT_SUMMON_WHY)
        source = (root / "src" / "mod-ollama-chat_config.cpp").read_text(encoding="utf-8")
        table = source.split("kSummonWhy =", 1)[1].split("}};", 1)[0]
        entries = re.findall(r'\{ "(\w+)", "(.*)" \}', table)
        self.assertEqual(entries[0], ("None", ""))
        self.assertEqual(dict(entries[1:]), found)
        header = (root / "src" / "mod-ollama-chat_config.h").read_text(encoding="utf-8")
        enum = header.split("enum class OllamaSummonWhy", 1)[1].split("{", 1)[1].split("}", 1)[0]
        self.assertEqual(re.findall(r"\w+", enum), [name for name, _ in entries] + ["Count"])

    def test_action_case_errors(self):
        with self.assertRaises(render.CaseError):
            render.render_case(self.action_cfg(), self.reply_case(channel="party", actions=["dance"]), {}, None, 0)
        with self.assertRaises(render.CaseError):
            render.render_case(self.action_cfg(), self.reply_case(channel="party", actions=["buff"]), {}, None, 0)


class RunRobustnessTests(unittest.TestCase):
    """run_eval keeps what was paid for: per-sample failures, incremental raw.jsonl, report in finally."""

    def setUp(self):
        import tempfile
        import shutil
        import run_eval
        self.run_eval = run_eval
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cases = self.tmp / "cases"
        self.cases.mkdir()
        for name in ("reply-greeting.toml", "random-landmark.toml", "event-levelup.toml"):
            shutil.copy(HERE / "cases-example" / name, self.cases / name)
        (self.tmp / "cand.toml").write_text("", encoding="utf-8")
        self.calls = 0
        self._orig = run_eval.api.query
        self.addCleanup(setattr, run_eval.api, "query", self._orig)

    def run_main(self, fake):
        self.run_eval.api.query = fake
        out = self.tmp / "out"
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            rc = self.run_eval.main(["--dist", str(HERE.parents[1] / "conf" / "mod_ollama_chat.conf.dist"),
                                     "--candidate", str(self.tmp / "cand.toml"), "--cases", str(self.cases),
                                     "--samples", "1", "--concurrency", "1", "--yes", "--out", str(out)])
        return rc, out

    def reports(self, out):
        run = next(out.iterdir())
        return run / "raw.jsonl", run / "report.md"

    def test_unexpected_exception_is_recorded_and_run_continues(self):
        def fake(settings, prompt):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("truncated body")
            return api.ApiResult(ok=True, text="hello there friend", status=200, input_tokens=10, output_tokens=3)
        rc, out = self.run_main(fake)
        self.assertEqual(rc, 0)
        raw, report = self.reports(out)
        import json
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 6)
        bad = [r for r in rows if r["error"]]
        self.assertEqual(len(bad), 1)
        self.assertIn("ValueError: truncated body", bad[0]["error"])
        self.assertIn("ValueError: truncated body", report.read_text(encoding="utf-8"))

    def run_with_skip_token(self, candidate_reply):
        import json
        (self.tmp / "cand.toml").write_text('"OllamaChat.SkipToken" = "[skip]"\n', encoding="utf-8")
        for name in self.cases.glob("*.toml"):
            if name.name != "reply-greeting.toml":
                name.unlink()

        def fake(settings, prompt):
            self.calls += 1
            # the baseline (bare .dist, no SkipToken) is call 1, the candidate call 2
            return api.ApiResult(ok=True, text="hello there" if self.calls == 1 else candidate_reply, status=200)
        rc, out = self.run_main(fake)
        self.assertEqual(rc, 0)
        raw, report = self.reports(out)
        rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        return ({r["variant"]: r for r in rows}, report.read_text(encoding="utf-8"))

    def test_skip_token_reply_is_neither_a_line_nor_a_failure(self):
        rows, text = self.run_with_skip_token("[skip]")
        self.assertTrue(rows["candidate"]["chose_skip"])
        self.assertFalse(rows["candidate"]["error"])
        self.assertFalse(rows["baseline"]["chose_skip"])
        self.assertIn("| skipped | 0 | 1 |", text)
        self.assertIn("| failures | 0 | 0 |", text)
        self.assertIn("_(skip)_", text)

    def test_skip_token_inside_a_reply_is_stripped(self):
        rows, text = self.run_with_skip_token("ok drinking [skip] brb")
        self.assertFalse(rows["candidate"]["chose_skip"])
        self.assertEqual(rows["candidate"]["processed"], "ok drinking brb")
        self.assertIn("| skipped | 0 | 0 |", text)

    def test_action_tag_is_stripped_and_judged(self):
        import json
        (self.tmp / "cand.toml").write_text('"OllamaChat.Actions.Enable" = "1"\n', encoding="utf-8")
        for name in self.cases.glob("*.toml"):
            name.unlink()
        (self.cases / "act.toml").write_text(
            (HERE / "cases-example" / "reply-greeting.toml").read_text(encoding="utf-8").replace(
                'path = "reply"', 'path = "reply"\nchannel = "party"\nactions = ["water"]\nexpect_action = "water"', 1),
            encoding="utf-8")

        def fake(settings, prompt):
            self.calls += 1
            return api.ApiResult(ok=True, text="[do:water]" if "[do:water]" in prompt else "hi", status=200)
        rc, out = self.run_main(fake)
        self.assertEqual(rc, 0)
        raw, report = self.reports(out)
        rows = {r["variant"]: r for r in map(json.loads, raw.read_text(encoding="utf-8").splitlines())}
        self.assertEqual(rows["candidate"]["action"], "water")
        self.assertEqual(rows["candidate"]["processed"], "here you go")
        self.assertIsNone(rows["baseline"]["action"])
        self.assertIn("| action tag as expected | 0/1 | 1/1 |", report.read_text(encoding="utf-8"))

    def run_action_case(self, reply, expect='"water"'):
        import json
        (self.tmp / "cand.toml").write_text('"OllamaChat.Actions.Enable" = "1"\n', encoding="utf-8")
        for name in self.cases.glob("*.toml"):
            name.unlink()
        (self.cases / "act.toml").write_text(
            (HERE / "cases-example" / "reply-greeting.toml").read_text(encoding="utf-8").replace(
                'path = "reply"', f'path = "reply"\nchannel = "party"\nactions = ["water"]\nexpect_action = {expect}', 1),
            encoding="utf-8")

        def fake(settings, prompt):
            return api.ApiResult(ok=True, text=reply if "[do:water]" in prompt else "hi", status=200)
        rc, out = self.run_main(fake)
        self.assertEqual(rc, 0)
        raw, report = self.reports(out)
        rows = {r["variant"]: r for r in map(json.loads, raw.read_text(encoding="utf-8").splitlines())}
        return rows["candidate"], report.read_text(encoding="utf-8")

    def test_tag_not_on_the_menu_does_not_act(self):
        row, text = self.run_action_case("sure [do:healthstone]", expect='["", "water"]')
        self.assertIsNone(row["action"])
        self.assertEqual(row["action_unknown"], "healthstone, not on the menu")
        self.assertEqual(row["processed"], "sure")

    def test_tag_inside_think_does_not_act(self):
        row, _ = self.run_action_case("<think>maybe [do:water]</think>ok one sec")
        self.assertIsNone(row["action"])
        self.assertEqual(row["processed"], "ok one sec")

    def test_summon_tag_keeps_its_name(self):
        import json
        (self.tmp / "cand.toml").write_text('"OllamaChat.Actions.Enable" = "1"\n', encoding="utf-8")
        for name in self.cases.glob("*.toml"):
            name.unlink()
        (self.cases / "act.toml").write_text(
            (HERE / "cases-example" / "reply-greeting.toml").read_text(encoding="utf-8").replace(
                'path = "reply"', 'path = "reply"\nchannel = "party"\nactions = ["summon"]\nsummon_targets = ["Bob"]'
                '\nexpect_action = "summon bob"', 1), encoding="utf-8")

        def fake(settings, prompt):
            return api.ApiResult(ok=True, text="on it [do:summon Bob]" if "[do:summon" in prompt else "hi", status=200)
        rc, out = self.run_main(fake)
        self.assertEqual(rc, 0)
        raw, report = self.reports(out)
        rows = {r["variant"]: r for r in map(json.loads, raw.read_text(encoding="utf-8").splitlines())}
        self.assertEqual(rows["candidate"]["action"], "summon Bob")
        self.assertIn("| action tag as expected | 0/1 | 1/1 |", report.read_text(encoding="utf-8"))

    def test_expect_action_accepts_a_list(self):
        _, text = self.run_action_case("np [do:water]", expect='["", "water"]')
        self.assertIn("| action tag as expected | 1/1 | 1/1 |", text)

    def test_report_and_partial_raw_survive_an_abort(self):
        def fake(settings, prompt):
            self.calls += 1
            if self.calls == 3:
                raise KeyboardInterrupt()
            return api.ApiResult(ok=True, text="hello there friend", status=200)
        with self.assertRaises(KeyboardInterrupt):
            self.run_main(fake)
        raw, report = self.reports(self.tmp / "out")
        self.assertGreaterEqual(len(raw.read_text(encoding="utf-8").splitlines()), 2)
        self.assertTrue(report.exists())
        self.assertIn("## Metrics", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
