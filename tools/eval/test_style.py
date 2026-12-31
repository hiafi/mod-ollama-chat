"""Line length, split personalities and the spoken-reasoning filter. Run: python3 -m unittest discover -s tools/eval"""

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import metrics                  # noqa: E402
import postprocess as pp        # noqa: E402
import render                   # noqa: E402
from personalities import Personality   # noqa: E402

SRC = HERE.parents[1] / "src"


def cfg(**kv):
    base = {"LengthHint.Enable": "1", "LengthHint.ShortText": "S", "LengthHint.MediumText": "M",
            "LengthHint.LongText": "L"}
    base.update({k.replace("__", "."): v for k, v in kv.items()})
    return render.Config({"OllamaChat." + k: v for k, v in base.items()})


def view(cid="c"):
    return render.CaseView({"id": cid}, cid)


class LengthHintTests(unittest.TestCase):
    def test_spread_follows_the_weights(self):
        got = [render.build_length_hint(cfg(), view(), i, "Reply", "nice") for i in range(2000)]
        self.assertAlmostEqual(got.count(" S") / 2000, 0.35, delta=0.05)
        self.assertAlmostEqual(got.count(" M") / 2000, 0.45, delta=0.05)

    def test_questions_never_get_the_shortest(self):
        for message in ("where are the wolves", "u ready?", "Whats that"):
            got = {render.build_length_hint(cfg(), view(), i, "Reply", message) for i in range(200)}
            self.assertEqual(got, {" M", " L"}, message)
        self.assertFalse(render.looks_like_question("somewhere over there"))

    def test_off(self):
        self.assertEqual(render.build_length_hint(cfg(LengthHint__Enable="0"), view(), 0, "Reply"), "")


class SplitPersonalityTests(unittest.TestCase):
    P = Personality("old", False, "terse", "ore", ("ore", "herb"))

    def test_keyword_brings_the_interest(self):
        c = cfg(Personality__InterestTemplate=" Likes {interests}.")
        for topic, chance, want in [("any herbs here", 0, "terse Likes ore."), ("a core issue", 0, "terse"),
                                    ("hi", 100, "terse Likes ore.")]:
            self.assertEqual(render.build_personality_text(c, view(), 0, self.P, topic, chance), want)
        self.assertEqual(render.build_personality_text(c, view(), 0, Personality("old"), "herb", 100), "old")


class ReasoningTests(unittest.TestCase):
    DROP = [
        ("Leetpriest wants water, so I should just acknowledge it in a friendly flirty way. Fyrerai is a bit "
         "charming, so something like \"for you, anything\" fits. for you anything, here's a drink"),
        "Fyrerai would keep it short here. sure thing",
        "Leetpriest is asking where the inn is, so I'd say no idea",
        "This is a status callout, no need for much. k",
        "Leetpriest said lol and there is nothing much to add here really so ok",
    ]
    KEEP = [
        "Leetpriest is low, heal him", "np Leetpriest", "gz Leetpriest", "i should probably drink", "so i just died lol",
        "Leetpriest needs mana, hold up", "something like that yeah", "Leetpriest said wait",
        "i need a reply from the ah guy first", "that sword fits you", "who asked",
    ]

    def test_examples(self):
        for text in self.DROP:
            self.assertTrue(pp.is_spoken_reasoning(text, "Fyrerai", "Leetpriest"), text)
        for text in self.KEEP:
            self.assertFalse(pp.is_spoken_reasoning(text, "Fyrerai", "Leetpriest"), text)

    def test_same_phrases_as_the_cpp(self):
        code = (SRC / "mod-ollama-chat_response.cpp").read_bytes().decode("utf-8").replace("\r\n", "\n")
        body = code[code.index("bool IsSpokenReasoning("):]
        body = body[:body.index("\n}\n")]
        lists = [tuple(re.findall(r'"([^"]+)"', m)) for m in re.findall(r"hasAny\([^{]*\{(.*?)\}\)", body, re.S)]
        self.assertEqual(lists, [pp._REASON_META, pp._REASON_SELF, pp._REASON_NARRATED, pp._REASON_DESCRIBED,
                                 pp._REASON_PLAN])


class ClauseMetricTests(unittest.TestCase):
    def test_second_clause(self):
        for text in ("ok drinking, tell me when you are up", "np man. anyone seen copper ore"):
            self.assertTrue(metrics.has_second_clause(text), text)
        for text in ("ok, one sec", "wait for my mana", "sure, i can do that in a bit", "gz"):
            self.assertFalse(metrics.has_second_clause(text), text)


if __name__ == "__main__":
    unittest.main()
