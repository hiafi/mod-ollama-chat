#ifndef MOD_OLLAMA_CHAT_ROOMS_H
#define MOD_OLLAMA_CHAT_ROOMS_H

#include "ObjectGuid.h"
#include "ScriptMgr.h"
#include "mod-ollama-chat_handler.h"

#include <cstdint>
#include <string>

class Creature;
class Item;
class Player;
class Quest;
class Roll;
struct OllamaChatRequest;

// --------------------------------------------------------------------------
// Rooms: what a group, a zone channel or a guild has been talking about.
//
// A reply belongs to a pair, the bot and the player it answers. A line said to the room belongs to nobody, so the bot
// used to forget it at once and the player who answered it met a blank stare. A room keeps the last such line, how
// long it has been quiet, and what just happened to the group. Three features read it:
//
//   RoomLines  the bot whose line a player answers takes the answer, and its prompt says what it had said
//   Opener     after a silence one bot starts a conversation the player can answer
//   Reaction   what happened in a fight is held until it ends and gets one short reaction
//
// Nothing is queued and no LLM call is made for a room without a real player in it.
//
// The timers are guarded by a mutex: some script hooks run on a map thread. Everything that reads a Player's
// surroundings or a config string runs on the world thread.
// --------------------------------------------------------------------------

// The key of the conversation space a line belongs to, for the governor and the rooms. Party and raid chat share one
// key per group, wherever its members stand, so replies, ambient lines, openers and reactions meet in it.
std::string OllamaScopeKey(Player* speaker, ChatChannelSourceLocal source, uint32_t channelId = 0,
                           std::string const& channelName = std::string());

// What kind of line a request is, when it is not the answer to someone.
enum class OllamaLineRole : uint8_t
{
    Reply,
    Ambient,
    Event,
    Opener,
    Reaction
};

// --- lines ----------------------------------------------------------------

// A real player said something here. A bot command restarts the silence but is not an answer to anything; a greeting
// does not use up the first opener of a run.
void OllamaRooms_NotePlayerLine(std::string const& scopeKey, bool isCommand, bool isGreeting = false);

// True when the line only says hello or ready (OllamaChat.Opener.Greetings), to a member of the speaker's group or to
// everyone.
bool OllamaRooms_IsGreeting(Player* speaker, std::string const& message);

// The bot whose line to the room a player's next line probably answers, or 0.
uint64_t OllamaRooms_AwaitingBot(std::string const& scopeKey);

// True while a bot's opener here has had no answer yet, within the answer window.
bool OllamaRooms_AwaitsAnswer(std::string const& scopeKey);

// That bot takes the player's line. Returns what it had said when this is the first answer, empty on later turns.
std::string OllamaRooms_TakeAnswer(std::string const& scopeKey, uint64_t botGuid);

// Delivery: whether an opener still fits (nobody spoke meanwhile, no fight started), and the bookkeeping once a line
// went out.
bool OllamaRooms_MayDeliver(OllamaChatRequest const& request, Player* bot);
void OllamaRooms_NoteBotLine(OllamaChatRequest const& request, std::string const& text);

// --- events ---------------------------------------------------------------

// True when this player's group gets held reactions, so the immediate event chatter stays out of the way.
bool OllamaRooms_HandlesEventsOf(Player* player);

// Something a guild could talk about later, such as a level-up. Kept only for a guild with a real player online.
void OllamaRooms_NoteGuildNews(uint32_t guildId, std::string const& text);

class OllamaRoomEvents : public PlayerScript
{
public:
    OllamaRoomEvents();

    void OnPlayerJustDied(Player* player) override;
    void OnPlayerCreatureKillCredit(Player* player, Creature* killed) override;
    void OnPlayerStoreNewItem(Player* player, Item* item, uint32 count) override;
    void OnPlayerLootItem(Player* player, Item* item, uint32 count, ObjectGuid lootguid) override;
    void OnPlayerGroupRollRewardItem(Player* player, Item* item, uint32 count, RollVote voteType, Roll* roll) override;
    void OnPlayerCompleteQuest(Player* player, Quest const* quest) override;
    void OnPlayerLevelChanged(Player* player, uint8 oldLevel) override;
};

// --- maintenance ----------------------------------------------------------

// The openers' and reactions' clock. World thread.
void OllamaRooms_Update(uint32_t diff);
void OllamaRooms_ForgetBot(ObjectGuid botGuid);

struct OllamaRoomStats
{
    uint32_t rooms;
    uint64_t openersAsked;
    uint64_t openersSaid;
    uint64_t openersAnswered;
    uint64_t reactionsAsked;
    uint64_t reactionsSaid;
};
OllamaRoomStats OllamaRooms_GetStats();

#endif // MOD_OLLAMA_CHAT_ROOMS_H
