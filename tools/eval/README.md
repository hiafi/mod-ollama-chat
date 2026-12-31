# Prompt eval harness

`run_eval.py` renders each case through the same templates, placeholder names, separators and composition order as
the C++, calls the configured provider with the module's request parameters, applies the module's reply clean-up and
reports baseline against candidate. Overview and quick start: [../README.md](../README.md).

```
run_eval.py --dist <conf.dist> --candidate <overrides.toml> [--baseline <overrides.toml>]
            --cases <dir> [--personalities <file.toml>] [--baseline-personalities <file.toml>]
            [--sweep-personalities [all|KEY,KEY,...]] [--rag-dir <dir>] [--banned-terms <file>]
            [--samples 3] [--max-calls 300] [--concurrency 4] [--out <dir>] [--api-key-env NAME]
            [--openers lol,lmao,...] [--dry-run] [--yes]
```

Both variants are `.dist` + overrides, built with `build_conf.py`'s own code (same folding and validation). Without
`--baseline` the baseline is the bare `.dist`. The API key is read from `--api-key-env` (default
`OLLAMA_CHAT_API_KEY`, falling back to `ANTHROPIC_API_KEY` for the anthropic provider) and is never printed or
written to any output.

## Cases

One `*.toml` per situation in `--cases`. `tools/eval/cases-example/` has four.

```toml
id = "reply-lead-the-way"       # unique
path = "reply"                  # reply | random | event | opener | reaction
notes = "free text, shown in the report"
message = "whats the command to have you lead the way?"          # reply only
history = [ { player = "...", bot = "..." } ]                    # reply only, optional
channel = "party"               # reply only, optional: party | raid | guild | officer | whisper | say | yell | channel
channel_name = "General - Elwynn Forest"    # for channel = "channel" only
addressed = "open"              # reply only, optional: named | conversation | open (default open)
situation = "in Deadmines; not in combat; speaker Lilia: healer, 100% HP, 8% mana; you: tank, 100% HP"

[bot]      # name, level, class, race, gender, role, faction, guild, group_status, gold, area, zone, map, personality
[player]   # reply only: name, level, class, race, gender, role, faction, guild, group_status, gold, distance
[event]    # event only: actor_name, kind, event_detail
[random]   # random only: environment_info (text), or env_template + env_vars; optional variation
[opener]   # opener only: kind, place, quest_name, event_text, player_message
[reaction] # reaction only: event, also = [...], and for the bot that joins in: speaker_name, line
```

* `channel`, `addressed` and `situation` fill `{chat_channel}`, `{addressed}` and `{situation}` the way
  `GenerateBotPrompt` does: the phrase comes from `ChannelPhrase.*` (`channel = "channel"` uses `ChannelPhrase.Custom`
  with `channel_name`, or `public` when it is empty), `addressed` picks `Addressed.Named` (the bot's name is in the message),
  `Addressed.Conversation` (not named, but the bot already has an exchange going with the speaker here: a follow-up;
  empty by default) or `Addressed.NotAimed` (`open`, said to the room); a whisper always uses `Addressed.Whisper`.
  Set it to what the live server would compute: `named` when the message contains the bot's name, else `conversation`
  when the case has a `history`, else `open`. `situation` is the line `Situation_Build` produces, written in exactly its
  format (see `src/mod-ollama-chat_situation.cpp`); the config's `SituationTemplate` wraps it, and an empty template or
  an empty `situation` gives an empty `{situation}`. Defaults, so older cases render as before: `channel = "say"`,
  `addressed = "open"`, `situation = ""`.
* Bot actions (reply path, `Actions.Enable = 1`): `actions` lists the verbs the live checks would leave on the menu
  (`water`, `food`, `healthstone`, `soulstone`, `buff`; class, spell, reagents, range and cooldowns are not
  re-checked here), `buff_spell` names the buff a `buff` entry casts, `summon_targets` lists the names a `summon` entry offers
  (one `[do:summon <name>]` each, at most four; the player's own name renders with `Actions.Text.SummonSelf`;
  `expect_action = "summon Bob"` matches the name case-insensitively), `summon_why` (a key name of
  `Actions.SummonWhy.*`, such as `"RitualCooldown"`) adds `Actions.Text.SummonNone` with that reason when the message
  matches `Actions.Keywords.Summon`, with `summon_about` naming whom it is about (default: the player), and `same_group = false` marks a speaker outside
  the bot's group (no menu, as in the module). The menu is only built for `party`, `raid` and `whisper`.
  `expect_action` is the verb the reply should tag, `""` for no tag, or a list of acceptable answers
  (`["", "healthstone"]`); the report then shows each sample's tag and the hit rates. As in the module, think tags
  are stripped before the tag is read, and a tag for a verb that is not in `actions` does not act. Bot selection
  (which bot of a party answers, `Actions.Keywords.*`) is not modeled: every case is one bot's prompt.
* Every value a placeholder needs comes from the case; a missing one is an error naming the case and the
  placeholder. Only the fields the effective templates actually use are required.
* `role` and `class`/`race` are the strings the module would print ("holy priest", "Night Elf" - race is Title Case, as the server sends it).
* `personality` is a key in `--personalities` (default `personalities-stock.toml`, generated from the module's SQL with
  `sql_to_personalities.py`; see "Personalities" below). When `EnableRPPersonalities = 0` the default personality prompt is used instead, as in
  the module.
* `[random]`: give the topic text as `environment_info`, or name an `EnvComment*` key and its variables:
  `env_template = "OllamaChat.EnvCommentZoneLandmark"`, `env_vars = { area_name = "...", zone_name = "..." }`.
  One `|`-separated variation of that key is picked. `variation` pins the statement/question line; otherwise one is
  picked with the module's statement/question split.
* `[event] kind` names the kind of event; the text for `{event_type}` is read from the effective config
  (`OllamaChat.EventType*`), as the module does, so a candidate that renames one shows up in the prompt.
  Valid kinds: `defeated`, `defeated_player`, `pet_defeated`, `got_item`, `died`, `completed_quest`,
  `learned_spell`, `requested_duel`, `started_dueling`, `won_duel`, `leveled_up`, `achievement`, `used_object`
  (the `EventType*` keys) and the guild ones `guild_epic_gear`, `guild_rare_gear`, `guild_join`, `guild_login`,
  `guild_leave`, `guild_promotion`, `guild_demotion`, `guild_achievement`, `guild_level_up`,
  `guild_dungeon_complete` (the `GuildEventType*` keys). Aliases: `loot` = `got_item`, `level_up` =
  `leveled_up`, `quest` = `completed_quest`, `pvp_kill` = `defeated_player`, `death` = `died`.
* `path = "opener"`: `kind` names an `Opener.*` list (`AskPlayer`, `AskRun`, `General`, ...); one entry is picked and
  filled from the bot, the optional `[player]` and the other `[opener]` fields. `path = "reaction"`: `event` and `also`
  are written as `EventText` in `src/mod-ollama-chat_rooms.cpp` writes them ("Garn died", "you got Smite's Mighty
  Hammer"). When the config has `Opener.Enable` or `Reaction.Enable` off, the case renders its `[random]` or `[event]`
  table instead, so a baseline without the feature shows what the module says today.
* `answers = "..."` (reply): what the bot had said to the room and this message answers. It fills
  `Addressed.AfterOpener` when the config remembers such lines, and is ignored when it does not.
* Optional per-case blocks, standing in for state the C++ reads from the game: `snapshot` (text, required when
  `EnableChatBotSnapshotTemplate = 1`), `memories = [{ text, importance }]`, `relationships = [{ name, description }]`,
  `sentiment` (float), `roleplay_voice` (text, required when `Roleplay.Enable = 1`).
* Anything random is drawn from an RNG seeded by case id + sample index (+ purpose), so baseline and candidate get the
  same picks and a rerun gives the same prompts.

## Personalities

The `--personalities` file maps key to prompt. Each value is a plain string (`manual_only = false`) or an inline
table; a trailing `# manual_only` comment is not read, because a TOML parser cannot see comments:

```toml
CASUAL = "Relaxed, types in lowercase..."
GLITCHED_AI = { prompt = "Respond in fragmented...", manual_only = true }
```

An entry can also be split into how the bot types and what it likes to talk about:

```toml
CHEF = { style = "Friendly, plain lowercase.", interests = "cooking and fishing", keywords = ["cook", "recipe"], weight = 100 }
```

`style` is sent every time; `interests` only when the message (or topic, or event detail) contains one of the
`keywords`, or with the chance `Personality.InterestChance`. `prompt` defaults to the style. `weight` (default 100) is
the share in the random assignment to bots. `personalities_to_sql.py` writes the extra columns only when a file uses
them; the table then needs the columns `style`, `interests`, `interest_keywords` and `weight`.

A table without `prompt` or `style`, with an unknown field, or with a non-string prompt is an error naming the key.
`sql_to_personalities.py` writes this form for `manual_only = 1` rows.

* `--baseline-personalities <file>`: the baseline variant uses this file, the candidate uses `--personalities`.
  Omitted, both use `--personalities`. The report header names both files.
* `--sweep-personalities [all|KEY,KEY,...]`: render each case once per key, replacing the case's own `[bot]
  personality`. `all` is every key of the candidate file that is not `manual_only` (the random rotation players meet);
  a list is taken exactly, manual keys included, and an unknown key is an error. The baseline gets the same key from
  the baseline file; if it lacks it, the baseline uses `DefaultPersonalityPrompt` under the name `default`, as the module
  does for an unknown key, and the report says so. Calls = cases x keys x samples x variants, and `--max-calls` and the
  cost estimate apply to that total. The RNG seed includes the key, so baseline and candidate roll the same dice for a
  given (case, key, sample). `EnableRPPersonalities` is forced on for both variants (a note is printed), since otherwise
  every key would render the default prompt. `report.md` keeps the overall metrics table, then one section per key: its
  prompt (baseline and candidate if they differ), that key's metrics per variant (`slang_open_pct`, `words_mean`,
  `distinct_opener_ratio`, `near_dup_pct`), then each case's samples side by side. `raw.jsonl` rows carry a
  `personality` field (null outside sweep mode). `--dry-run` writes `<case>-<KEY>-<variant>-<sample>.txt`.

## What is mirrored

| Piece | C++ |
|---|---|
| reply prompt, chat history, extra info | `GenerateBotPrompt`, `GetBotHistoryPrompt` in `src/mod-ollama-chat_handler.cpp` |
| sentiment text | `GetSentimentPromptAddition` |
| random-chatter prompt, variations | `BuildRandomChatterPrompt` in `src/mod-ollama-chat_random.cpp` |
| topic text (`EnvComment*`) | `LoadEnvCommentVector` in `config.cpp`, the gatherers in `src/mod-ollama-chat_topics.cpp` |
| event prompt | `OllamaBotEventChatter::BuildPrompt` in `src/mod-ollama-chat_events.cpp` |
| openers and reactions | `AskOpener`, `AskReaction`, `AddTopic`, `EventText` in `src/mod-ollama-chat_rooms.cpp`; when they fire is not modeled |
| memory and relationship blocks | `Memory_BuildPromptSection` |
| gesture hint | `Expression_BuildGesturePrompt` |
| personality text | `BuildPersonalityText` in `src/mod-ollama-chat_personality.cpp` |
| length hint | `BuildLengthHint` in `src/mod-ollama-chat_style.cpp` |
| spoken reasoning filter | `IsSpokenReasoning` in `src/mod-ollama-chat_response.cpp` |
| retrieval | `src/mod-ollama-chat_rag.cpp`, reply path only |
| request and response | `BuildOllamaRequest`/`ParseGenerateBody`, `BuildOpenAIRequest`/`ParseOpenAIBody`, `BuildAnthropicRequest`/`ParseAnthropicBody`, `OllamaBuildRequestHeaders`, the 429/503/529 back-off in `QueryOllama` |
| channel and addressing phrases | `ChatChannelPhrase`, `AddressedPhrase` in `src/mod-ollama-chat_handler.cpp` |
| situation wrapper | `Situation_Build` in `src/mod-ollama-chat_situation.cpp` (the line itself comes from the case) |
| skip token | `ApplySkipToken` in `src/mod-ollama-chat_response.cpp`, called from `RunChatTask` in `src/mod-ollama-chat_dispatch.cpp` |
| action menu and tag | `OllamaActions_BuildPromptSection`, `OllamaActions_ExtractTag` in `src/mod-ollama-chat_actions.cpp`; the tag comes out in `RunChatTask` before the clean-up, and a tag-only reply says `Actions.SilentLine` |
| reply clean-up | `ProcessLlmResponse` (think tags, gesture tags, markdown, quotes, speaker prefix, unicode, length) |

Provider status: **anthropic** was run against the live API; **ollama** and **openai** follow the C++ but are untested here.
Think mode is always off, as in the module's defaults.

**Skips.** When the effective config has a `SkipToken`, a reply that is only the token (or starts with it) counts as a
skip: no line, not a failure, shown as `_(skip)_` in the report, and counted in `skipped` / `skip_pct` (skipped samples
over all answered samples) next to the other metrics; a token inside a longer reply is removed and the rest scored as a
reply. `confused_pct` is the share of replies that open with `what`/`huh`/`wdym` or say they do not understand: the
sign of a bot that took a callout for a question. `second_clause_pct` is the share with two or more words, a break
(punctuation or a joining word) and three or more words after it. `interest_pct` is the share that brings up the
personality's interest unasked: a keyword of the candidate's personality that is in the line but not in the prompt's
message or topic. Replies dropped by `RejectReasoning` are shown but not scored.

`raw.jsonl` has one line per sample: case, variant, sample, prompt hash (not the prompt), system-prompt hash, raw and
processed reply, token usage, latency, status, error and - for the reply path - the retrieved RAG ids and scores
(use them to tune `RAGSimilarityThreshold`).

## Known differences from the C++

* **Live game state** (area and zone names, roles, gold, distance, nearby people, snapshot, memories,
  relationships, sentiment, the topic the picker would choose) comes from the case, not a `Player`. `snapshot` text
  is used verbatim; the snapshot builder is not reimplemented.
* **Dice** (statement/question choice, variation and topic pick, gesture hint) use a seeded Python RNG, not `urand`.
  The distributions match; the individual picks cannot.
* **Float printing** of `player_distance` and `sentiment_value` imitates `{fmt}` for a `float` (shortest float32
  round trip, `4.0` prints as `4`, fixed notation for decimal exponents -4 to 15 as {fmt} does).
* **Roleplay mode** is not reimplemented: with `Roleplay.Enable = 1` the case must supply `roleplay_voice`, and the
  roleplay meta-term reply filter (`Roleplay_FilterMetaTerms`) is not applied.
* **`MaxConversationHistory = 0`**: the C++ keeps no entries but still emits the history header and footer;
  this keeps at least one. **`Roleplay.PromptVariations` / `QuestionVariations`** are split without trimming and
  without the built-in fallbacks the C++ applies when the list is empty (only matters with roleplay on).
* **Guild chatter** templates (`GuildEnvComment*`, guild events) are not rendered.
* **RAG**: file order is sorted by name and the vocabulary sorted, where the C++ takes directory order and hash order;
  results do not depend on either, apart from the order of exactly tied scores. The C++ uses `float` accumulators,
  this uses doubles (differences around 1e-7, only visible against a threshold to that precision).
  `RAGDataPath` is resolved against the module root, falling back to the module's `data/rag`.
* **Reply clean-up** after the model is ported on bytes. Not applied: the governor's repetition and rate checks,
  `Roleplay_FilterMetaTerms`, and delivery.
* **Request parameters** are sent as plain JSON numbers; the C++ serialises the config's `float` values as doubles
  (`0.8` goes out as `0.800000011920929`). The OpenAI parameter self-heals (`max_completion_tokens`, rejected
  sampling parameters) and the capability probe are not implemented. Streaming is not used.

## Tests

`test_build_conf.py` (folding, quote rejection, unknown keys, placeholder validation, in-place replacement,
duplicate keys, CLI behaviour, a drift check of the placeholder table against the shipped `.dist`) and `test_eval.py`
(RAG scores worked out by hand from the C++, the `ProcessLlmResponse` port, request builders and parsers, retry
logic, metrics, rendering). `python3 -m unittest discover -s . -p 'test_*.py'` from this directory; no network.
