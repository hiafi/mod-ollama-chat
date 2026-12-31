#!/usr/bin/env python3
"""Render prompts exactly as the module does, send them to the model, compare two override sets.

    run_eval.py --dist conf/mod_ollama_chat.conf.dist --candidate new.toml [--baseline old.toml] \\
                --cases tools/eval/cases-example [--samples 3] [--dry-run]

The baseline defaults to the bare .dist. Both variants get the same cases, the
same samples and the same seeded dice (variation picks, gesture hint), so any
difference in the replies comes from the config. See tools/eval/README.md.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import api                                   # noqa: E402
import build_conf                            # noqa: E402
import metrics                               # noqa: E402
import personalities as personalities_mod    # noqa: E402
import postprocess                           # noqa: E402
import render                                # noqa: E402

MODULE_ROOT = HERE.parent.parent

# USD per million tokens (input, output). Matched by model-name prefix; check the provider's
# current price list. An unknown model simply gets no estimate.
PRICES = [
    ("claude-haiku-4-5", (1.0, 5.0)),
    ("claude-sonnet-4-5", (3.0, 15.0)),
    ("claude-opus-4-5", (5.0, 25.0)),
]


def price_for(model: str):
    for prefix, price in PRICES:
        if model.startswith(prefix):
            return price
    return None


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Variant:
    name: str
    overrides: dict
    cfg: render.Config
    settings: api.Settings
    personalities: personalities_mod.Personalities
    personalities_file: Path


@dataclass
class Job:
    case: dict
    variant: Variant
    sample: int
    rendered: render.Rendered
    result: api.ApiResult | None = None
    processed: str = ""
    emote: str = ""
    skipped: str = ""           # the prompt was not sent (a format error)
    chose_skip: bool = False    # the model answered with OllamaChat.SkipToken: no line, and not a failure
    crashed: str = ""
    reasoning: bool = False     # RejectReasoning dropped the reply: no line, and not a failure
    personality: str = ""       # sweep mode: the key this job was swept over (candidate's name for it)
    note: str = ""              # sweep mode: e.g. the baseline fell back to the default prompt
    action: str = ""            # the known verb of the reply's [do:...] tag (only when the menu was offered)
    action_unknown: str = ""    # a tag whose verb the module would drop


def load_cases(directory: Path) -> list[dict]:
    files = sorted(directory.glob("*.toml"))
    if not files:
        raise SystemExit(f"error: no *.toml cases in {directory}")
    cases = []
    seen: set[str] = set()
    for f in files:
        with open(f, "rb") as fh:
            case = tomllib.load(fh)
        cid = case.get("id")
        if not isinstance(cid, str) or not cid:
            raise SystemExit(f"error: {f.name}: missing 'id'")
        if cid in seen:
            raise SystemExit(f"error: duplicate case id '{cid}' ({f.name})")
        seen.add(cid)
        case["_file"] = f.name
        cases.append(case)
    return cases


def expand_sweep(spec: str, personalities: personalities_mod.Personalities) -> list[str]:
    """Keys a --sweep-personalities value stands for. ``all`` = every non-manual_only key."""
    if spec.strip() == "all":
        keys = [k for k, p in personalities.items() if not p.manual_only]
        if not keys:
            raise ValueError("--sweep-personalities all: the candidate file has no non-manual_only personalities")
        return keys
    keys = [k.strip() for k in spec.split(",") if k.strip()]
    if not keys:
        raise ValueError("--sweep-personalities: no keys given")
    unknown = [k for k in keys if k not in personalities]
    if unknown:
        raise ValueError(f"--sweep-personalities: not in the candidate personalities file: {', '.join(unknown)}")
    return list(dict.fromkeys(keys))


def sweep_case(case: dict, key: str) -> dict:
    """The case with its personality replaced. The key also joins the RNG seed (see render.CaseView)."""
    return {**case, "bot": {**(case.get("bot") or {}), "personality": key}, "_seed_salt": key}


def baseline_key_for(key: str, baseline: personalities_mod.Personalities) -> tuple[str, str]:
    """(personality name to render, report note). A key the baseline file lacks gets the module's fallback:
    GetPersonalityPromptAddition returns DefaultPersonalityPrompt for an unknown key."""
    if key in baseline:
        return key, ""
    return "default", (f"baseline has no '{key}'; it uses DefaultPersonalityPrompt (name `default`), "
                       f"as the module does for an unknown key")


def md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip() or "_(empty)_"


def failure_of(j: Job) -> str:
    if j.crashed:
        return j.crashed
    if j.skipped:
        return j.skipped
    if j.result is None:
        return "not run (the run stopped early)"
    if not j.result.ok:
        return j.result.error or "request failed"
    if j.chose_skip:
        return ""
    if not j.processed:
        return "empty reply after clean-up"
    return ""


def reply_of(j: Job) -> str | None:
    """The line a job produced, or None when it failed or the model chose to say nothing."""
    return None if failure_of(j) or j.chose_skip or j.reasoning else j.processed


def raw_record(j: Job) -> dict:
    r = j.result
    return {
        "case": j.case["id"], "variant": j.variant.name, "sample": j.sample, "personality": j.personality or None,
        "prompt_hash": sha(j.rendered.prompt), "system_hash": sha(j.rendered.system_prompt),
        "raw": r.text if r else None, "processed": j.processed or None, "emote": j.emote or None,
        "chose_skip": j.chose_skip, "reasoning": j.reasoning, "action": j.action or None, "action_unknown": j.action_unknown or None,
        "input_tokens": r.input_tokens if r else None, "output_tokens": r.output_tokens if r else None,
        "latency_ms": r.latency_ms if r else None, "status": r.status if r else None,
        "error": (r.error if r and not r.ok else None) or j.skipped or j.crashed or None,
        "rag": j.rendered.rag,
    }


def execute(job: Job) -> Job:
    """Run one job. Any exception becomes a recorded failure for that sample; the run goes on."""
    try:
        if job.rendered.format_error:
            job.skipped = "prompt contains [Format Error]"
            return job
        s = job.variant.settings
        s_local = api.Settings(**{**s.__dict__, "system_prompt": job.rendered.system_prompt})
        job.result = api.query(s_local, job.rendered.prompt)
        if job.result.ok:
            cfg = job.variant.cfg
            raw = job.result.text
            token = cfg.text("SkipToken", "")
            if token:
                # RunChatTask: the skip check runs on the reply with think tags stripped, before the clean-up; a token
                # inside a longer reply is already removed from what goes on.
                probe, job.chose_skip = postprocess.apply_skip_token(
                    postprocess.strip_think_tags(raw.encode("utf-8")).decode("utf-8", "replace"), token)
                if job.chose_skip:
                    return job
                raw = probe
            # RunChatTask: the action tag comes out before the clean-up, only when the prompt offered the menu
            # (think tags first, so a tag written while reasoning never acts), and a verb counts only if it was offered
            if job.rendered.actions_offered:
                raw = postprocess.strip_think_tags(raw.encode("utf-8")).decode("utf-8", "replace")
                tag = postprocess.extract_action_tag(raw)
                if tag is not None:
                    raw, verb, arg = tag
                    if verb in (job.case.get("actions") or []):
                        # summon carries whom to summon; the module resolves the name (or me) case-insensitively
                        job.action = f"{verb} {arg}".strip() if verb == "summon" else verb
                    elif verb in postprocess.ACTION_VERBS:
                        job.action_unknown = f"{verb}, not on the menu"
                    else:
                        job.action_unknown = verb or "(empty)"
            job.processed, job.emote = postprocess.process_llm_response(
                raw, str(job.case["bot"]["name"]),
                strip_markdown_on=cfg.boolean("StripMarkdown", True),
                strip_decorative_on=cfg.boolean("StripDecorativeUnicode", True),
                max_reply_length=cfg.integer("MaxReplyLength", 240))
            # a tag-only reply says the canned line, and nothing when the action is refused
            if not job.processed and job.action:
                job.processed = cfg.text("Actions.SilentLine", "here you go")
            # after the clean-up, as in RunChatTask: the model typed its reasoning, so the bot stays quiet
            if cfg.boolean("RejectReasoning", False) and postprocess.is_spoken_reasoning(
                    job.processed, str(job.case["bot"]["name"]), str((job.case.get("player") or {}).get("name", ""))):
                job.reasoning = True
    except Exception as exc:                                  # noqa: BLE001 - a lost run costs real money
        job.crashed = f"{type(exc).__name__}: {exc}"
    return job


def case_block(case: dict, cjobs: list[Job], args, level: str) -> list[str]:
    md: list[str] = []
    first = cjobs[0].rendered
    md.append(f"{level} {case['id']}  ({case['path']})\n")
    if case.get("notes"):
        md.append(f"_Notes:_ {case['notes']}\n")
    md.append(f"_Situation:_ {first.summary}\n")
    md.append("| # | baseline | candidate |")
    md.append("|---|---|---|")
    for s in range(args.samples):
        cells = []
        for name in ("baseline", "candidate"):
            j = next(x for x in cjobs if x.sample == s and x.variant.name == name)
            f = failure_of(j)
            cell = f"**FAILED:** {md_cell(f)}" if f else "_(skip)_" if j.chose_skip else md_cell(j.processed)
            if j.reasoning:
                cell = f"_(dropped as reasoning: {cell})_"
            if j.action:
                cell += f" `[do:{j.action}]`"
            if j.action_unknown:
                cell += f" `[do:{j.action_unknown}]` (unknown, dropped)"
            cells.append(cell)
        md.append(f"| {s + 1} | {cells[0]} | {cells[1]} |")
    rates = []
    for name in ("baseline", "candidate"):
        vj = [x for x in cjobs if x.variant.name == name and not failure_of(x)]
        rates.append(f"{name} {sum(1 for x in vj if x.chose_skip)}/{len(vj)}")
    if any(x.chose_skip for x in cjobs):
        md.append(f"\nSkipped: {', '.join(rates)}")
    if "expect_action" in case:
        md.append(f"\nActions: expected {' or '.join(v or 'none' for v in expected_actions(case))}; "
                  + ", ".join(f"{name} {action_hits(x for x in cjobs if x.variant.name == name)}"
                              for name in ("baseline", "candidate")))
    rag_hits = {tuple((h['id'], h['score']) for h in x.rendered.rag) for x in cjobs if x.rendered.rag}
    for hits in sorted(rag_hits):
        md.append(f"\nRAG retrieved: {', '.join(f'{i} ({sc})' for i, sc in hits)}")
    md.append("")
    return md


def expected_actions(case: dict) -> list[str]:
    """``expect_action``: one verb, "" for no tag, or a list of acceptable answers (e.g. ["", "healthstone"])."""
    want = case.get("expect_action", "")
    return [w.lower() for w in (list(want) if isinstance(want, list) else [want])]


def action_ok(j: Job) -> bool | None:
    """Whether the job's tag is one the case's ``expect_action`` accepts; None when not judged."""
    if "expect_action" not in j.case or failure_of(j):
        return None
    if j.chose_skip:
        return "" in expected_actions(j.case)
    return (j.action or "").lower() in expected_actions(j.case) and not j.action_unknown


def action_hits(jobs) -> str:
    judged = [ok for ok in (action_ok(j) for j in jobs) if ok is not None]
    return f"{sum(judged)}/{len(judged)}" if judged else "n/a"


def interest_share(jobs, personalities: personalities_mod.Personalities) -> str:
    """Share of lines that bring up the personality's interest unasked: a keyword the prompt's message or topic did not
    contain. Both variants are judged with the candidate's keywords, so an unsplit baseline can be compared."""
    judged = hits = 0
    for j in jobs:
        line = reply_of(j)
        p = personalities.get(j.personality or (j.case.get("bot") or {}).get("personality", ""))
        if line is None or p is None or not p.keywords:
            continue
        judged += 1
        hits += any(render.contains_keyword(line, [k]) and not render.contains_keyword(j.rendered.summary, [k])
                    for k in p.keywords)
    return f"{100.0 * hits / judged:.1f} ({hits}/{judged})" if judged else "n/a"


SWEEP_METRICS = ["replies", "skip_pct", "slang_open_pct", "words_mean", "distinct_opener_ratio", "near_dup_pct"]


def personality_section(key: str, jobs: list[Job], cases: list[dict], variants: list[Variant],
                        args, openers, banned) -> list[str]:
    kjobs = [j for j in jobs if j.personality == key]
    md = [f"### {key}\n"]
    base_p, cand_p = (personalities_mod.describe(v.personalities[key]) if key in v.personalities else None
                      for v in variants)
    note = next((j.note for j in kjobs if j.note), "")
    if note:
        md.append(f"_Note:_ {note}\n")
    if base_p is not None and base_p != cand_p:
        md.append(f"_Prompt, baseline:_ {base_p}\n")
        md.append(f"_Prompt, candidate:_ {cand_p}\n")
    else:
        md.append(f"_Prompt:_ {cand_p}\n")
    st = {}
    for v in variants:
        vj = [j for j in kjobs if j.variant is v]
        st[v.name] = metrics.compute([reply_of(j) for j in vj if reply_of(j) is not None],
                                     sum(1 for j in vj if failure_of(j)), openers, banned,
                                     skipped=sum(1 for j in vj if j.chose_skip))
    md.append("| metric | baseline | candidate |")
    md.append("|---|---|---|")
    for m in SWEEP_METRICS:
        md.append(f"| {m} | {st['baseline'][m]} | {st['candidate'][m]} |")
    md.append("")
    for case in cases:
        cjobs = [j for j in kjobs if j.case["id"] == case["id"]]
        md.extend(case_block(case, cjobs, args, "####"))
    return md


def build_report(jobs: list[Job], cases: list[dict], variants: list[Variant], args, openers, banned, stamp: str,
                 sweep: list[str] | None = None) -> str:
    stats = {}
    for v in variants:
        vj = [j for j in jobs if j.variant is v]
        replies = [reply_of(j) for j in vj if reply_of(j) is not None]
        stats[v.name] = metrics.compute(replies, sum(1 for j in vj if failure_of(j)), openers, banned,
                                        skipped=sum(1 for j in vj if j.chose_skip))

    ok_results = [j.result for j in jobs if j.result and j.result.ok]
    in_toks = [r.input_tokens for r in ok_results if r.input_tokens is not None]
    out_toks = [r.output_tokens for r in ok_results if r.output_tokens is not None]

    md: list[str] = []
    md.append(f"# Prompt eval {stamp}\n")
    md.append(f"* candidate: `{args.candidate}`  baseline: `{args.baseline or 'bare .dist'}`")
    md.append(f"* personalities: candidate `{variants[1].personalities_file}`  baseline `{variants[0].personalities_file}`")
    if sweep:
        md.append(f"* personality sweep: {len(sweep)} key(s): {', '.join(sweep)}")
    md.append(f"* cases: {len(cases)}, samples: {args.samples}, calls made: {sum(1 for j in jobs if j.result)}")
    md.append("* models: " + ", ".join(f"{v.name}={v.settings.provider}/{v.settings.model}" for v in variants))
    if in_toks and out_toks:
        md.append(f"* mean tokens per call: {sum(in_toks) / len(in_toks):.0f} in / {sum(out_toks) / len(out_toks):.0f} out")
    md.append("")
    md.append("## Metrics\n")
    md.append("| metric | baseline | candidate |")
    md.append("|---|---|---|")
    for m in ["replies", "skipped", "skip_pct", "slang_open_pct", "distinct_opener_ratio", "words_mean",
              "words_median", "words_stdev", "second_clause_pct", "near_dup_pct", "confused_pct", "banned_hits", "failures"]:
        md.append(f"| {m} | {stats['baseline'][m]} | {stats['candidate'][m]} |")
    md.append("| interest_pct | " + " | ".join(
        interest_share([j for j in jobs if j.variant is v], variants[1].personalities) for v in variants) + " |")
    dropped = [str(sum(1 for j in jobs if j.variant is v and j.reasoning)) for v in variants]
    md.append(f"| dropped as reasoning | {dropped[0]} | {dropped[1]} |")
    if any("expect_action" in c for c in cases):
        md.append(f"| action tag as expected | {action_hits(j for j in jobs if j.variant is variants[0])} | "
                  f"{action_hits(j for j in jobs if j.variant is variants[1])} |")
        for want in (True, False):
            label = "asked: tag given" if want else "not asked: no tag"
            row = []
            for v in variants:
                row.append(action_hits(j for j in jobs if j.variant is v and "expect_action" in j.case
                                       and ("" not in expected_actions(j.case)) == want))
            md.append(f"| {label} | {row[0]} | {row[1]} |")
    for v in ("baseline", "candidate"):
        top = ", ".join(f"{t} x{n}" for t, n in stats[v]["banned_top"]) or "none"
        md.append(f"| banned top ({v}) | {top if v == 'baseline' else ''} | {top if v == 'candidate' else ''} |")
    md.append("")
    if sweep:
        md.append("## Personalities\n")
        for key in sweep:
            md.extend(personality_section(key, jobs, cases, variants, args, openers, banned))
    else:
        md.append("## Cases\n")
        for case in cases:
            md.extend(case_block(case, [j for j in jobs if j.case is case], args, "###"))
    return "\n".join(md)



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dist", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path, help="overrides TOML under test")
    ap.add_argument("--baseline", type=Path, help="overrides TOML to compare against (default: bare .dist)")
    ap.add_argument("--cases", required=True, type=Path, help="directory of case *.toml files")
    ap.add_argument("--personalities", type=Path, default=HERE / "personalities-stock.toml",
                    help="personalities TOML for the candidate (and for the baseline unless --baseline-personalities)")
    ap.add_argument("--baseline-personalities", type=Path, help="personalities TOML for the baseline")
    ap.add_argument("--sweep-personalities", nargs="?", const="all", metavar="all|KEY,KEY,...",
                    help="render each case once per personality key instead of the case's own; 'all' = every "
                         "key of the candidate file that is not manual_only")
    ap.add_argument("--rag-dir", type=Path, help="directory of RAG *.json (default: RAGDataPath from the config)")
    ap.add_argument("--banned-terms", type=Path)
    ap.add_argument("--openers", default=",".join(metrics.DEFAULT_OPENERS),
                    help="comma-separated openers counted by slang_open_pct")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE / "reports")
    ap.add_argument("--api-key-env", default="OLLAMA_CHAT_API_KEY",
                    help="environment variable holding the API key (anthropic also falls back to ANTHROPIC_API_KEY)")
    ap.add_argument("--dry-run", action="store_true", help="render prompts to files, make no network call")
    ap.add_argument("--yes", action="store_true", help="skip the Proceed? prompt")
    args = ap.parse_args(argv)

    if args.samples < 1:
        raise SystemExit("error: --samples must be at least 1")

    dist_text = args.dist.read_text(encoding="utf-8")
    try:
        cand_over = build_conf.load_overrides(args.candidate)
        base_over = build_conf.load_overrides(args.baseline) if args.baseline else {}
        cand_conf = build_conf.effective_config(dist_text, cand_over)
        base_conf = build_conf.effective_config(dist_text, base_over)
    except (ValueError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        cand_pers = personalities_mod.load_personalities(args.personalities)
        base_pers_file = args.baseline_personalities or args.personalities
        base_pers = personalities_mod.load_personalities(base_pers_file)
        sweep = expand_sweep(args.sweep_personalities, cand_pers) if args.sweep_personalities else []
    except (ValueError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    cases = load_cases(args.cases)
    banned = metrics.load_banned_terms(args.banned_terms)
    openers = [o.strip() for o in args.openers.split(",") if o.strip()]

    key_cache: dict[str, str] = {}

    def make_variant(name: str, overrides: dict, conf: dict, pers, pers_file: Path) -> Variant:
        cfg = render.Config(conf)
        provider = api.parse_provider(conf.get("OllamaChat.Provider", "ollama"))
        key = key_cache.setdefault(provider, api.resolve_api_key(args.api_key_env, provider))
        return Variant(name, overrides, cfg, api.settings_from_config(conf, key),
                       pers, pers_file)

    variants = [make_variant("baseline", base_over, base_conf, base_pers, base_pers_file),
                make_variant("candidate", cand_over, cand_conf, cand_pers, args.personalities)]
    if sweep:
        # The sweep is meaningless with personalities off (every key would render the default prompt),
        # and the baseline is often the bare .dist, where they are off. Turn them on for both variants.
        for v in variants:
            if not v.cfg.boolean("EnableRPPersonalities", False):
                v.cfg = render.Config({**v.cfg.values, "OllamaChat.EnableRPPersonalities": "1"})
                print(f"note: {v.name}: EnableRPPersonalities forced on for the sweep")

    # ---- render everything up front: a bad case should fail before any spend ----
    jobs: list[Job] = []
    try:
        rag_by_variant = {v.name: render.load_rag(v.cfg, args.rag_dir, MODULE_ROOT) for v in variants}
        for case in cases:
            for key in sweep or [""]:
                for sample in range(args.samples):
                    for v in variants:
                        c, note, name = case, "", key
                        if sweep:
                            name, note = (baseline_key_for(key, v.personalities) if v.name == "baseline"
                                          else (key, ""))
                            c = {**sweep_case(case, name), "_seed_salt": key}
                        rendered = render.render_case(v.cfg, c, v.personalities, rag_by_variant[v.name], sample)
                        jobs.append(Job(case, v, sample, rendered, personality=key, note=note))
    except (render.CaseError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # ---- spend guard ----
    calls = sum(1 for j in jobs if not j.rendered.format_error)
    in_chars = sum(len(j.rendered.prompt) + len(j.rendered.system_prompt) for j in jobs if not j.rendered.format_error)
    est_in = in_chars / 4
    est_out = sum(j.variant.settings.num_predict or 1024 for j in jobs if not j.rendered.format_error)
    by_path: dict[str, int] = {}
    for j in jobs:
        by_path[j.rendered.path] = by_path.get(j.rendered.path, 0) + 1
    print(f"{len(cases)} cases x {f'{len(sweep)} personalities x ' if sweep else ''}{args.samples} samples x "
          f"{len(variants)} variants = {len(jobs)} prompts "
          f"({', '.join(f'{k}: {v}' for k, v in sorted(by_path.items()))})")
    skipped_fmt = len(jobs) - calls
    if skipped_fmt:
        print(f"note: {skipped_fmt} prompt(s) render to '[Format Error]' and will be reported as failures, not sent")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.out / stamp

    if args.dry_run:
        pdir = run_dir / "prompts"
        pdir.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            (pdir / f"{j.case['id']}-{j.personality + '-' if j.personality else ''}{j.variant.name}-{j.sample}.txt").write_text(
                (f"[system]\n{j.rendered.system_prompt}\n\n" if j.rendered.system_prompt else "") +
                f"[user]\n{j.rendered.prompt}\n", encoding="utf-8")
        print(f"dry run: wrote {len(jobs)} prompts to {pdir}; no network calls made")
        return 0

    print(f"{calls} API call(s) planned (limit {args.max_calls})")
    models = {v.settings.model for v in variants}
    for model in sorted(models):
        price = price_for(model)
        if price:
            cost = est_in / 1e6 * price[0] + est_out / 1e6 * price[1]
            print(f"  estimated cost for {model}: <= ${cost:.3f} "
                  f"(~{int(est_in)} input tokens at chars/4, up to {est_out} output tokens)")
        else:
            print(f"  no price on file for model '{model}'; ~{int(est_in)} input tokens (chars/4), "
                  f"up to {est_out} output tokens")
    if calls > args.max_calls:
        print(f"error: {calls} calls exceeds --max-calls {args.max_calls}; hard stop, nothing sent", file=sys.stderr)
        return 2
    for v in variants:
        if v.settings.provider != "ollama" and not v.settings.api_key:
            print(f"error: no API key for the {v.settings.provider} provider "
                  f"(set {args.api_key_env}); nothing sent", file=sys.stderr)
            return 2
    if not args.yes:
        if input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
            print("aborted; nothing sent")
            return 2

    # ---- run ----
    run_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    try:
        with open(run_dir / "raw.jsonl", "a", encoding="utf-8") as raw_fh, \
                cf.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futures = [pool.submit(execute, j) for j in jobs]
            for fut in cf.as_completed(futures):
                raw_fh.write(json.dumps(raw_record(fut.result()), ensure_ascii=False) + "\n")
                raw_fh.flush()
                done += 1
                if done % 10 == 0 or done == len(futures):
                    print(f"  {done}/{len(futures)}", flush=True)
    finally:
        # Always leave a report behind, even after Ctrl-C or an unexpected error.
        (run_dir / "report.md").write_text(
            build_report(jobs, cases, variants, args, openers, banned, stamp, sweep), encoding="utf-8")

    print(f"report: {run_dir / 'report.md'}")
    print(f"raw:    {run_dir / 'raw.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
