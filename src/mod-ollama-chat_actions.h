#ifndef MOD_OLLAMA_CHAT_ACTIONS_H
#define MOD_OLLAMA_CHAT_ACTIONS_H

#include "mod-ollama-chat_handler.h"

#include "ObjectGuid.h"
#include "ScriptMgr.h"
#include <cstdint>
#include <string>

class Player;

// --------------------------------------------------------------------------
// Bot actions (OllamaChat.Actions.*).
//
// A real player in a bot's group asks for something in party/raid chat or a whisper ("anyone got water?"). The reply
// prompt carries a short menu of what this bot can do right now, the model may end its line with one tag such as
// [do:water], the worker strips every tag from the text, and delivery hands the tag to OllamaActions_Request, which
// re-validates everything on the world thread and queues the action. OllamaActions_Update drives each queued action
// through a small state machine (cast, open a trade, put the item in, accept) with a timeout on every step.
// [do:summon <name>] uses a summoning portal the bot left standing or a meeting stone nearby, or runs Ritual of
// Summoning, with helper bots reserved in the same entry (at a portal or stone without one, it asks a real player for
// the click); when the one summoned is a bot, the action accepts the summon for it.
//
// Everything here except OllamaActions_ExtractTag, OllamaActions_IsKnownVerb and OllamaActions_IsClicking is WORLD
// THREAD ONLY.
// --------------------------------------------------------------------------

// The action menu for the reply prompt, or "" when there is none: the feature is off, the speaker is a bot or not in
// this bot's group, the channel is not party/raid/whisper, or the bot can do nothing for them right now. An empty
// result leaves the prompt exactly as it was without the feature. When `message` asks for a summon that is not
// possible, the bot gets a line with the actual reason (Actions.Text.SummonNone, Actions.SummonWhy.*), with or without
// a menu. `offer`, when given, gets what is on the menu (no verbs without one); pass it on to OllamaActions_Request.
std::string OllamaActions_BuildPromptSection(Player* bot, Player* asker, ChatChannelSourceLocal source,
                                             std::string const& message, OllamaActionOffer* offer = nullptr);

// The verbs a chat line asks for by keyword (OllamaChat.Actions.Keywords.*), as a bit mask; 0 when it names none or
// the feature is off. Used to hand an unaddressed party/raid request to a bot that can do it.
uint32_t OllamaActions_MessageVerbs(std::string const& message);

// Whether the bot's menu for the asker would offer any of `verbs` right now.
bool OllamaActions_CanOffer(Player* bot, Player* asker, uint32_t verbs);

// Worker-safe (strings only). Removes every [do:...] tag from `text`, including the (do:...) form and stray spaces
// inside it, and returns true when one was found: `verb` and `arg` then hold the first tag's verb (lowercase) and
// its optional argument. The verb may be unknown; check it with OllamaActions_IsKnownVerb.
bool OllamaActions_ExtractTag(std::string& text, std::string& verb, std::string& arg);

// Worker-safe.
bool OllamaActions_IsKnownVerb(std::string const& verb);

// Validates the request on the world thread and queues the action. Returns true when it was queued; otherwise
// `reason` says why not. A tag only counts for what is in `offer` (the menu the prompt carried).
// `fromCommand` marks the .ollama action test path: it skips the menu rules and runs even with Actions.Enable off.
bool OllamaActions_Request(Player* bot, Player* asker, std::string const& verb, std::string const& arg,
                           OllamaActionOffer const& offer, bool fromCommand, std::string& reason);

// World tick: advances every queued action. Runs even with OllamaChat.Enable off, so a queued action or an open
// trade window always finishes.
void OllamaActions_Update(uint32_t diff);

// True while a bot clicks an object for an action, so the click is not also taken as something to chat about. A plain
// flag: the object hook that asks may run on a map thread, while the world thread waits (MapUpdate.Threads = 1).
bool OllamaActions_IsClicking();

// Rebuilds the spell and item tables on the next use (after a config reload).
void OllamaActions_InvalidateCache();

struct OllamaActionStats
{
    uint64_t requested = 0;   // tags or commands that reached validation
    uint64_t rejected  = 0;   // failed validation (at the tag or when it came up to start), so nothing was done
    uint64_t started   = 0;
    uint64_t done      = 0;
    uint64_t failed    = 0;   // started, but a step failed or timed out
    uint32_t pending   = 0;
    std::string lastFailure;
};
OllamaActionStats OllamaActions_GetStats();

// Sees a player accept a bot's trade request (CMSG_BEGIN_TRADE), which the server does not record anywhere: the bot
// only puts its item in once the player's trade window is open.
class OllamaActionTradeWatch : public ServerScript
{
public:
    OllamaActionTradeWatch();
    bool CanPacketReceive(WorldSession* session, WorldPacket const& packet) override;
};

#endif // MOD_OLLAMA_CHAT_ACTIONS_H
