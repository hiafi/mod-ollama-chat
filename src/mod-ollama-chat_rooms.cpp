#include "mod-ollama-chat_rooms.h"

#include "mod-ollama-chat-utilities.h"
#include "mod-ollama-chat_actions.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_dispatch.h"
#include "mod-ollama-chat_expression.h"
#include "mod-ollama-chat_governor.h"
#include "mod-ollama-chat_memory.h"
#include "mod-ollama-chat_personality.h"
#include "mod-ollama-chat_roleplay.h"
#include "mod-ollama-chat_situation.h"
#include "mod-ollama-chat_style.h"
#include "mod-ollama-chat_world.h"

#include "AiFactory.h"
#include "Channel.h"
#include "ChannelMgr.h"
#include "Creature.h"
#include "Group.h"
#include "Guild.h"
#include "Item.h"
#include "Log.h"
#include "Map.h"
#include "ObjectAccessor.h"
#include "ObjectMgr.h"
#include "Player.h"
#include "PlayerbotAI.h"
#include "PlayerbotMgr.h"
#include "QuestDef.h"
#include "Random.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    // In order of importance: the first one decides whether a reaction is made and what it is about.
    enum class EventKind : uint8_t
    {
        Wipe,
        Boss,
        Death,
        Loot,
        LevelUp,
        Quest,
        CloseCall
    };

    struct HeldEvent
    {
        EventKind   kind;
        uint64_t    actor = 0;
        bool        actorIsReal = false;
        std::string actorName;
        std::string detail;
        TimePoint   when;
        TimePoint   fightEnded{};           // the end of the fight it happened in, once there is one
    };

    struct RecentText
    {
        std::string text;
        TimePoint   when;
    };

    // The last line a bot said to the room.
    struct RoomLine
    {
        uint64_t    bot = 0;
        std::string text;
        TimePoint   when{};
        uint32_t    turnsLeft = 0;
        bool        answered = false;
        bool        isOpener = false;
    };

    // One more bot joining in on a reaction, once the first line is out.
    struct SecondReaction
    {
        bool                   active = false;
        TimePoint              due{};
        std::string            firstLine;
        std::string            firstSpeaker;
        std::vector<HeldEvent> events;
    };

    struct Room
    {
        TimePoint touched{};
        TimePoint seen{};                   // last tick with a real player listening

        // Silence.
        TimePoint lastLine{};
        uint32_t  silenceSeconds = 0;       // how long it has to be quiet before the next opener
        uint32_t  lines = 0;                // counts every line, so a late opener notices that someone spoke
        TimePoint holdUntil{};              // a reaction holds openers back this long
        TimePoint nextTry{};                // an opener was asked for; give it time before asking again
        uint32_t  tries = 0;
        uint32_t  unanswered = 0;           // openers in a row that no player answered

        // The first opener of a run.
        uint32_t           instance = 0;
        TimePoint          firstDue{};
        std::set<uint32_t> openedInstances;

        RoomLine                line;
        uint64_t                lastOpenerBot = 0;
        std::deque<std::string> usedTopics; // kinds and texts of the last openers

        // What happened.
        std::vector<HeldEvent>  held;
        std::deque<RecentText>  recent;     // for openers: what went on lately, in plain words
        std::deque<std::pair<uint64_t, TimePoint>> creditedBosses;
        bool                    inCombat = false;
        TimePoint               combatEnded{};
        TimePoint               lastReaction{};
        uint64_t                lastReactor = 0;
        std::vector<HeldEvent>  asked;      // what the reaction on its way is about
        SecondReaction          second;
    };

    std::mutex                            g_roomsMutex;
    std::unordered_map<std::string, Room> g_rooms;

    std::atomic<uint64_t> g_openersAsked{ 0 };
    std::atomic<uint64_t> g_openersSaid{ 0 };
    std::atomic<uint64_t> g_openersAnswered{ 0 };
    std::atomic<uint64_t> g_reactionsAsked{ 0 };
    std::atomic<uint64_t> g_reactionsSaid{ 0 };

    constexpr uint32_t kGroupTickMs            = 1000;
    constexpr uint32_t kChannelTickMs          = 15000;
    constexpr double   kAudienceGoneSeconds    = 60.0;
    constexpr double   kRoomLifetimeSeconds    = 1800.0;
    constexpr double   kRecentLifetimeSeconds  = 900.0;
    constexpr double   kSettleSeconds          = 3.0;     // several things in a row become one reaction
    constexpr double   kUrgentSettleSeconds    = 1.8;     // a wipe or a boss kill; with the tick about 2 to 3 s
    constexpr double   kCalmBeforeOpenerSeconds = 5.0;    // between two pulls the answer would come too late anyway
    constexpr double   kSecondExpireSeconds    = 20.0;
    constexpr double   kChannelOpenerGapSeconds = 120.0;  // General and guild do not both speak up at once
    constexpr uint32_t kTryAgainSeconds        = 60;
    constexpr size_t   kMaxHeld                = 12;
    constexpr size_t   kMaxRecent              = 8;
    constexpr size_t   kMaxUsedTopics          = 8;
    constexpr uint32_t kHealerOutOfManaPct     = 10;

    double SecondsSince(TimePoint t, TimePoint now)
    {
        return t == TimePoint{} ? 1e9 : std::chrono::duration<double>(now - t).count();
    }

    template <typename T>
    T const& PickOne(std::vector<T> const& list)
    {
        return list[urand(0, static_cast<uint32>(list.size() - 1))];
    }

    bool RoomsActive()
    {
        return g_RoomLines.remember || g_Opener.enable || g_Reaction.enable;
    }

    // --- room state; the caller holds g_roomsMutex -------------------------

    Room& RoomFor(std::string const& scopeKey, TimePoint now)
    {
        Room& room = g_rooms[scopeKey];
        room.touched = now;
        return room;
    }

    bool IsGroupScope(std::string const& scopeKey)
    {
        return scopeKey.rfind("Group#", 0) == 0;
    }

    void RestartSilence(Room& room, bool isGroup, TimePoint now)
    {
        uint32_t const low  = isGroup ? g_Opener.silenceMin : g_Opener.channelSilenceMin;
        uint32_t const high = isGroup ? g_Opener.silenceMax : g_Opener.channelSilenceMax;
        room.lastLine = now;
        room.tries = 0;
        room.silenceSeconds = urand(low, std::max(low, high));
        if (room.unanswered >= 2)
            room.silenceSeconds *= 2;
    }

    // A real player listens again after a while without one: what went on before is old news.
    void NoteAudience(Room& room, bool isGroup, TimePoint now)
    {
        if (SecondsSince(room.seen, now) > kAudienceGoneSeconds)
        {
            if (room.seen != TimePoint{})
                room.held.clear();
            room.unanswered = 0;
            room.second = {};
            RestartSilence(room, isGroup, now);
        }
        room.seen = now;
    }

    void NoteTopic(Room& room, std::string const& topic)
    {
        room.usedTopics.push_back(topic);
        while (room.usedTopics.size() > kMaxUsedTopics)
            room.usedTopics.pop_front();
    }

    bool WasUsed(Room const& room, std::string const& topic)
    {
        return std::find(room.usedTopics.begin(), room.usedTopics.end(), topic) != room.usedTopics.end();
    }

    // --- words -------------------------------------------------------------

    // `viewer` is the bot that will speak: its own death or loot reads as "you died".
    std::string EventText(HeldEvent const& ev, uint64_t viewer)
    {
        std::string const who = ev.actor && ev.actor == viewer ? "you" : ev.actorName;
        switch (ev.kind)
        {
            case EventKind::Wipe:      return "the whole group wiped";
            case EventKind::Boss:      return "your group killed " + ev.detail;
            case EventKind::Death:     return who + " died";
            case EventKind::Loot:      return who + " got " + ev.detail;
            case EventKind::LevelUp:   return who + " hit level " + ev.detail;
            case EventKind::Quest:     return who + " finished the quest " + ev.detail;
            case EventKind::CloseCall: return "it was close, " + ev.detail;
        }
        return "";
    }

    // Not worth forgetting because the group pulled again.
    bool IsMajor(EventKind kind)
    {
        return kind == EventKind::Wipe || kind == EventKind::Boss || kind == EventKind::Death;
    }

    // Said at once, whatever the cooldown.
    bool IsUrgent(EventKind kind)
    {
        return kind == EventKind::Wipe || kind == EventKind::Boss;
    }

    uint32_t ChanceOf(EventKind kind)
    {
        switch (kind)
        {
            case EventKind::Wipe:  return g_Reaction.chanceWipe;
            case EventKind::Boss:  return g_Reaction.chanceBoss;
            case EventKind::Death: return g_Reaction.chanceDeath;
            case EventKind::Loot:  return g_Reaction.chanceLoot;
            default:               return g_Reaction.chanceOther;
        }
    }

    std::string RoleText(Player* player)
    {
        return CleanRoleForPrompt(ChatHelper::FormatClass(player, AiFactory::GetPlayerSpecTab(player)));
    }

    std::string PlaceName(Player* player)
    {
        Map* map = player->GetMap();
        if (map && map->IsDungeon())
            return map->GetMapName();

        AreaTableEntry const* zone = sAreaTableStore.LookupEntry(player->GetZoneId());
        return zone ? PlayerbotAI::GetLocalizedAreaName(zone) : OllamaContinentName(player);
    }

    bool OnBattleground(Player* player)
    {
        Map* map = player->GetMap();
        return map && map->IsBattlegroundOrArena();
    }

    // --- who may speak -----------------------------------------------------

    bool IsLiveBot(Player* player)
    {
        if (!player || !player->IsInWorld() || player->IsBeingTeleported())
            return false;
        PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(player);
        return ai && ai->IsBotAI() && ai->GetChatHelper();
    }

    // Not `last` when somebody else can.
    Player* PickSpeaker(std::vector<Player*> const& bots, uint64_t last)
    {
        std::vector<Player*> others;
        for (Player* bot : bots)
            if (bot->GetGUID().GetRawValue() != last)
                others.push_back(bot);

        std::vector<Player*> const& pool = others.empty() ? bots : others;
        return pool.empty() ? nullptr : PickOne(pool);
    }

    // --- prompts (world thread) --------------------------------------------

    // The arguments every template of this file shares; `extra` adds its own.
    template <typename... Extra>
    std::string FormatForBot(std::string const& promptTemplate, Player* bot, ChatChannelSourceLocal source,
                             std::string const& channelName, std::string const& topic, uint32_t interestChance,
                             Extra const&... extra)
    {
        PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(bot);
        std::string const personality = GetBotPersonality(bot);
        AreaTableEntry const* area = ai->GetCurrentArea();
        AreaTableEntry const* zone = ai->GetCurrentZone();

        return SafeFormat(promptTemplate,
            fmt::arg("bot_name", bot->GetName()),
            fmt::arg("bot_level", bot->GetLevel()),
            fmt::arg("bot_class", Roleplay_ClassForPrompt(bot)),
            fmt::arg("bot_race", ai->GetChatHelper()->FormatRace(bot->getRace())),
            fmt::arg("bot_gender", bot->getGender() == GENDER_MALE ? "Male" : "Female"),
            fmt::arg("bot_role", RoleText(bot)),
            fmt::arg("bot_faction", bot->GetTeamId() == TEAM_ALLIANCE ? "Alliance" : "Horde"),
            fmt::arg("bot_area", area ? PlayerbotAI::GetLocalizedAreaName(area) : "UnknownArea"),
            fmt::arg("bot_zone", zone ? PlayerbotAI::GetLocalizedAreaName(zone) : "UnknownZone"),
            fmt::arg("bot_map", OllamaContinentName(bot)),
            fmt::arg("bot_personality", BuildPersonalityText(personality, topic, interestChance)),
            fmt::arg("bot_personality_name", personality),
            fmt::arg("chat_channel", OllamaChatChannelPhrase(source, channelName)),
            fmt::arg("situation", Situation_Build(bot, nullptr)),
            extra...);
    }

    // "Garn died" is "you died" to Garn.
    std::string AsSeenBy(std::string const& text, Player* bot)
    {
        std::string const own = bot->GetName() + " ";
        return text.rfind(own, 0) == 0 ? "you " + text.substr(own.size()) : text;
    }

    // What an opener is about: the kind, for variety, and the text for {opener}.
    struct Topic
    {
        char const* kind;
        std::string text;
        std::string source;     // the unformatted entry, or the event or message it came from
    };

    struct TopicFacts
    {
        std::string place;
        std::string questName;
        std::string eventText;
        std::string playerMessage;
    };

    void AddTopic(std::vector<Topic>& out, Room const& room, char const* kind, std::vector<std::string> const& entries,
                  Player* bot, Player* player, TopicFacts const& facts, std::string const& source = std::string())
    {
        std::vector<std::string> fresh;
        for (std::string const& entry : entries)
            if (!entry.empty() && !WasUsed(room, entry))
                fresh.push_back(entry);

        if (fresh.empty() || (!source.empty() && WasUsed(room, source)))
            return;

        std::string const& entry = PickOne(fresh);
        std::string text = SafeFormat(entry,
            fmt::arg("bot_level", bot->GetLevel()),
            fmt::arg("bot_class", Roleplay_ClassForPrompt(bot)),
            fmt::arg("bot_role", RoleText(bot)),
            fmt::arg("player_name", player ? player->GetName() : std::string("the others")),
            fmt::arg("player_level", player ? player->GetLevel() : bot->GetLevel()),
            fmt::arg("player_class", player ? Roleplay_ClassForPrompt(player) : std::string("player")),
            fmt::arg("player_role", player ? RoleText(player) : std::string("player")),
            fmt::arg("place", facts.place),
            fmt::arg("quest_name", facts.questName),
            fmt::arg("event_text", facts.eventText),
            fmt::arg("player_message", facts.playerMessage));

        if (!text.empty() && text != "[Format Error]")
            out.push_back({ kind, std::move(text), source.empty() ? entry : source });
    }

    // An unfinished quest for this zone, or empty.
    std::string OpenQuestHere(Player* player)
    {
        std::vector<std::string> titles;
        int32 const zone = static_cast<int32>(player->GetZoneId());
        for (auto const& [questId, status] : player->getQuestStatusMap())
        {
            if (status.Status != QUEST_STATUS_INCOMPLETE)
                continue;

            Quest const* quest = sObjectMgr->GetQuestTemplate(questId);
            if (quest && quest->GetZoneOrSort() == zone && !quest->GetTitle().empty())
                titles.push_back(quest->GetTitle());
        }
        return titles.empty() ? "" : PickOne(titles);
    }

    // Something this player told this bot earlier that is worth coming back to: a sentence, not a callout, a question
    // or a request.
    std::string EarlierRemark(uint64_t botGuid, uint64_t playerGuid)
    {
        std::lock_guard<std::mutex> lock(g_ConversationHistoryMutex);
        auto botIt = g_BotConversationHistory.find(botGuid);
        if (botIt == g_BotConversationHistory.end())
            return "";
        auto playerIt = botIt->second.find(playerGuid);
        if (playerIt == botIt->second.end())
            return "";

        for (auto it = playerIt->second.rbegin(); it != playerIt->second.rend(); ++it)
        {
            std::string const& said = it->playerMessage;
            if (std::count(said.begin(), said.end(), ' ') >= 3 && said.size() <= 160 && !LooksLikeQuestion(said) &&
                !OllamaActions_MessageVerbs(said))
                return said;
        }
        return "";
    }

    std::vector<Topic> GroupTopics(Room const& room, Player* bot, Player* player, TimePoint now)
    {
        std::vector<Topic> out;
        TopicFacts facts;
        facts.place = PlaceName(player);

        AddTopic(out, room, "player", g_Opener.askPlayer, bot, player, facts);
        bool const inInstance = player->GetMap() && player->GetMap()->IsDungeon();
        AddTopic(out, room, "place", inInstance ? g_Opener.askRun : g_Opener.askWorld, bot, player, facts);

        facts.questName = OpenQuestHere(player);
        if (!facts.questName.empty())
            AddTopic(out, room, "quest", g_Opener.askQuest, bot, player, facts, facts.questName);

        for (auto it = room.recent.rbegin(); it != room.recent.rend(); ++it)
        {
            if (SecondsSince(it->when, now) > kRecentLifetimeSeconds || WasUsed(room, it->text))
                continue;
            facts.eventText = AsSeenBy(it->text, bot);
            AddTopic(out, room, "recent", g_Opener.askRecent, bot, player, facts, it->text);
            break;
        }

        facts.playerMessage = EarlierRemark(bot->GetGUID().GetRawValue(), player->GetGUID().GetRawValue());
        if (!facts.playerMessage.empty())
            AddTopic(out, room, "follow-up", g_Opener.followUp, bot, player, facts, facts.playerMessage);
        return out;
    }

    std::vector<Topic> ChannelTopics(Room const& room, Player* bot, bool isGuild, TimePoint now)
    {
        std::vector<Topic> out;
        TopicFacts facts;
        facts.place = PlaceName(bot);

        if (isGuild)
        {
            AddTopic(out, room, "guild", g_Opener.guild, bot, nullptr, facts);
            for (auto it = room.recent.rbegin(); it != room.recent.rend(); ++it)
            {
                if (SecondsSince(it->when, now) > kRecentLifetimeSeconds || WasUsed(room, it->text) ||
                    it->text.rfind(bot->GetName() + " ", 0) == 0)
                    continue;
                facts.eventText = it->text;
                AddTopic(out, room, "guild news", g_Opener.guildNews, bot, nullptr, facts, it->text);
                break;
            }
            return out;
        }

        AddTopic(out, room, "general", g_Opener.general, bot, nullptr, facts);
        facts.questName = OpenQuestHere(bot);
        if (!facts.questName.empty())
            AddTopic(out, room, "general quest", g_Opener.generalQuest, bot, nullptr, facts, facts.questName);
        return out;
    }

    // Any kind but the last one, when there is a choice.
    Topic const* PickTopic(Room const& room, std::vector<Topic> const& topics)
    {
        std::vector<Topic const*> pool;
        for (Topic const& topic : topics)
            if (topics.size() == 1 || room.usedTopics.size() < 2 ||
                room.usedTopics[room.usedTopics.size() - 2] != topic.kind)
                pool.push_back(&topic);
        return pool.empty() ? nullptr : PickOne(pool);
    }

    // Ask for an opener. The room is not locked: building a prompt reads the group through Situation_Build and the
    // personality tables. `room` is a copy taken under the lock.
    void AskOpener(std::string const& scopeKey, Room const& room, Player* bot, Player* player,
                   ChatChannelSourceLocal source, Channel* channel, TimePoint now)
    {
        std::vector<Topic> const topics = player ? GroupTopics(room, bot, player, now)
                                                 : ChannelTopics(room, bot, source == SRC_GUILD_LOCAL, now);
        Topic const* topic = PickTopic(room, topics);
        if (!topic)
            return;

        std::string const channelName = channel ? channel->GetName() : std::string();
        std::string prompt = FormatForBot(g_Opener.promptTemplate, bot, source, channelName, topic->text,
                                          g_Opener.interestChance, fmt::arg("opener", topic->text));
        if (prompt.empty() || prompt == "[Format Error]")
            return;

        prompt += Memory_BuildPromptSection(bot, player);
        prompt += Roleplay_BuildVoicePrompt(bot);
        prompt += BuildLengthHint(OllamaLengthKind::Opener);

        OllamaChatRequest request;
        request.botGuid     = bot->GetGUID().GetRawValue();
        request.source      = source;
        request.channelName = channelName;
        request.channelId   = channel ? channel->GetChannelId() : 0;
        request.scopeKey    = scopeKey;
        request.prompt      = std::move(prompt);
        request.botName     = bot->GetName();
        request.targetName  = player ? player->GetName() : std::string();
        request.kind        = OllamaRequestKind::RandomChatter;
        request.role        = OllamaLineRole::Opener;
        request.roomLines   = room.lines;
        request.instanceId  = player && player->GetMap() && player->GetMap()->IsDungeon() ? player->GetInstanceId() : 0;
        request.triggerBotReplies = false;

        if (!OllamaDispatch_Submit(std::move(request)))
            return;

        ++g_openersAsked;
        std::lock_guard<std::mutex> lock(g_roomsMutex);
        Room& live = RoomFor(scopeKey, now);
        NoteTopic(live, topic->kind);
        NoteTopic(live, topic->source);
    }

    void AskReaction(std::string const& scopeKey, std::vector<HeldEvent> const& events, Player* bot, bool raid,
                     SecondReaction const* second, TimePoint now)
    {
        uint64_t const viewer = bot->GetGUID().GetRawValue();
        std::string const event = EventText(events.front(), viewer);
        std::string others;
        for (size_t i = 1; i < events.size(); ++i)
            others += (others.empty() ? "" : ", ") + EventText(events[i], viewer);

        std::string const also = others.empty() || g_Reaction.alsoTemplate.empty() ? std::string()
            : SafeFormat(g_Reaction.alsoTemplate, fmt::arg("events", others));
        std::string const said = !second || g_Reaction.secondTemplate.empty() ? std::string()
            : SafeFormat(g_Reaction.secondTemplate, fmt::arg("speaker_name", second->firstSpeaker),
                         fmt::arg("line", second->firstLine));

        ChatChannelSourceLocal const source = raid ? SRC_RAID_LOCAL : SRC_PARTY_LOCAL;
        std::string prompt = FormatForBot(g_Reaction.promptTemplate, bot, source, std::string(), event + others,
                                          g_PersonalityInterestChance, fmt::arg("event", event),
                                          fmt::arg("also", also), fmt::arg("said", said));
        if (prompt.empty() || prompt == "[Format Error]")
            return;

        prompt += Roleplay_BuildVoicePrompt(bot);
        prompt += Expression_BuildGesturePrompt();
        prompt += BuildLengthHint(OllamaLengthKind::Reaction);

        OllamaChatRequest request;
        request.botGuid    = viewer;
        request.source     = source;
        request.scopeKey   = scopeKey;
        request.prompt     = std::move(prompt);
        request.botName    = bot->GetName();
        request.kind       = OllamaRequestKind::EventChatter;
        request.role       = OllamaLineRole::Reaction;
        request.isSecondReaction = second != nullptr;
        request.triggerBotReplies = false;
        // Paced here, by the fight and the chances. "rip" twice in an evening is also not a repetition to suppress.
        request.directAddress = true;

        if (!OllamaDispatch_Submit(std::move(request)))
            return;

        ++g_reactionsAsked;
        std::lock_guard<std::mutex> lock(g_roomsMutex);
        Room& live = RoomFor(scopeKey, now);
        live.lastReaction = now;
        live.lastReactor  = viewer;
        if (!second)
            live.asked = events;
    }

    // --- the clock (world thread) ------------------------------------------

    struct GroupView
    {
        std::vector<Player*> listeners;     // real players at the keyboard
        std::vector<Player*> bots;
        bool                 inCombat = false;
    };

    // Combat counts where a listener is: a member fighting on another map does not silence the group.
    GroupView LookAtGroup(Group* group)
    {
        GroupView view;
        std::vector<Map*> fights;
        for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
        {
            Player* member = ref->GetSource();
            if (!member || !member->IsInWorld())
                continue;

            if (member->IsInCombat())
                fights.push_back(member->GetMap());
            if (OllamaIsRealPlayer(member))
            {
                if (!member->isAFK())
                    view.listeners.push_back(member);
            }
            else if (IsLiveBot(member))
                view.bots.push_back(member);
        }
        for (Player* listener : view.listeners)
            view.inCombat = view.inCombat ||
                std::find(fights.begin(), fights.end(), listener->GetMap()) != fights.end();
        return view;
    }

    // The room's combat clock; the caller holds g_roomsMutex.
    void NoteCombat(Room& room, bool inCombat, TimePoint now)
    {
        if (room.inCombat == inCombat)
            return;

        room.inCombat = inCombat;
        if (!inCombat)
            room.combatEnded = now;
        for (HeldEvent& ev : room.held)
        {
            if (!inCombat && ev.fightEnded == TimePoint{})
                ev.fightEnded = now;
            else if (inCombat && IsMajor(ev.kind))
                ev.fightEnded = {};         // the next pull came before anyone spoke; it counts as the same fight
        }
    }

    // Turns what was held during the fight into one reaction, or into nothing. True when it asked for one.
    bool TickReactions(std::string const& scopeKey, Group* group, GroupView const& view, TimePoint now)
    {
        std::vector<HeldEvent> events;
        SecondReaction second;
        uint64_t lastReactor = 0;
        {
            std::lock_guard<std::mutex> lock(g_roomsMutex);
            Room& room = RoomFor(scopeKey, now);
            lastReactor = room.lastReactor;

            if (view.inCombat)
            {
                room.second = {};
                return false;
            }

            if (room.second.active && now >= room.second.due)
            {
                if (SecondsSince(room.second.due, now) <= kSecondExpireSeconds)
                    second = std::move(room.second);
                room.second = {};
            }
            else if (!room.held.empty())
            {
                // What happened outside a fight counts from the moment it happened.
                auto const since = [now](HeldEvent const& ev)
                {
                    return SecondsSince(std::max(ev.when, ev.fightEnded), now);
                };
                room.held.erase(std::remove_if(room.held.begin(), room.held.end(), [&](HeldEvent const& ev)
                {
                    return since(ev) > g_Reaction.expireSeconds ||
                           SecondsSince(ev.when, now) > g_Reaction.maxHoldSeconds;
                }), room.held.end());

                bool urgent = false;
                double urgentAge = 1e9;
                double newestAge = 1e9;
                for (HeldEvent const& ev : room.held)
                {
                    newestAge = std::min(newestAge, since(ev));
                    if (IsUrgent(ev.kind))
                    {
                        urgent = true;
                        urgentAge = std::min(urgentAge, since(ev));
                    }
                }

                // Until the cooldown is over the rest stays held: boss loot is often rolled out just after the
                // reaction to the kill.
                if (room.held.empty() || (urgent ? urgentAge < kUrgentSettleSeconds
                        : newestAge < kSettleSeconds ||
                          SecondsSince(room.lastReaction, now) < g_Reaction.cooldownSeconds))
                    return false;

                events.swap(room.held);
            }
        }

        std::vector<Player*> bots;
        for (Player* bot : view.bots)
            if (bot->GetMap() == view.listeners.front()->GetMap() &&
                Governor_CanSend(bot->GetGUID(), scopeKey, true) &&
                (!second.active || bot->GetName() != second.firstSpeaker))
                bots.push_back(bot);

        if (second.active)
        {
            if (Player* bot = PickSpeaker(bots, 0))
                AskReaction(scopeKey, second.events, bot, group->isRaidGroup(), &second, now);
            return true;
        }

        if (events.empty())
            return false;

        // The most important first; among equals what happened to a real player, then the latest.
        std::stable_sort(events.begin(), events.end(), [](HeldEvent const& a, HeldEvent const& b)
        {
            if (a.kind != b.kind)
                return a.kind < b.kind;
            if (a.actorIsReal != b.actorIsReal)
                return a.actorIsReal;
            return a.when > b.when;
        });

        if (urand(1, 100) > ChanceOf(events.front().kind))
            return false;

        Player* bot = PickSpeaker(bots, lastReactor);
        if (!bot)
            return false;

        AskReaction(scopeKey, events, bot, group->isRaidGroup(), nullptr, now);
        return true;
    }

    void TickGroupOpener(std::string const& scopeKey, Group* group, GroupView const& view, TimePoint now)
    {
        Player* player = PickOne(view.listeners);
        uint32_t const instance = player->GetMap() && player->GetMap()->IsDungeon() ? player->GetInstanceId() : 0;
        Room copy;
        {
            std::lock_guard<std::mutex> lock(g_roomsMutex);
            Room& room = RoomFor(scopeKey, now);

            // A new run: the first opener has its own, shorter clock.
            if (instance && room.instance != instance)
            {
                room.instance = instance;
                room.firstDue = now + std::chrono::seconds(urand(g_Opener.firstDelayMin,
                                                                 std::max(g_Opener.firstDelayMin,
                                                                          g_Opener.firstDelayMax)));
            }

            bool const runNotOpened = instance && !room.openedInstances.count(instance);
            if ((runNotOpened && now < room.firstDue) ||
                SecondsSince(room.combatEnded, now) < kCalmBeforeOpenerSeconds)
                return;

            if (view.inCombat || !room.held.empty() || room.second.active || now < room.holdUntil ||
                now < room.nextTry)
                return;

            double const quiet = SecondsSince(room.lastLine, now);
            bool const firstOfRun = runNotOpened && quiet >= g_Opener.quietGap;
            if (!firstOfRun && quiet < room.silenceSeconds)
                return;

            room.nextTry = now + std::chrono::seconds(kTryAgainSeconds * ++room.tries);
            copy = room;
        }

        std::vector<Player*> bots;
        for (Player* bot : view.bots)
            if (bot->IsAlive() && bot->GetMap() == player->GetMap() && Governor_CanSend(bot->GetGUID(), scopeKey))
                bots.push_back(bot);

        if (Player* bot = PickSpeaker(bots, copy.lastOpenerBot))
            AskOpener(scopeKey, copy, bot, player, group->isRaidGroup() ? SRC_RAID_LOCAL : SRC_PARTY_LOCAL, nullptr,
                      now);
    }

    void TickGroup(Group* group, TimePoint now)
    {
        GroupView const view = LookAtGroup(group);
        if (view.listeners.empty() || view.bots.empty() || OnBattleground(view.listeners.front()))
            return;

        std::string const scopeKey = OllamaScopeKey(view.listeners.front(), SRC_PARTY_LOCAL);
        {
            std::lock_guard<std::mutex> lock(g_roomsMutex);
            Room& room = RoomFor(scopeKey, now);
            NoteAudience(room, true, now);
            NoteCombat(room, view.inCombat, now);
        }

        if (g_Reaction.enable && TickReactions(scopeKey, group, view, now))
            return;
        if (g_Opener.enable && g_Opener.inParty)
            TickGroupOpener(scopeKey, group, view, now);
    }

    TimePoint g_lastChannelOpener{};    // world thread only

    void TickChannel(Player* player, ChatChannelSourceLocal source, Channel* channel, std::vector<Player*> const& bots,
                     TimePoint now)
    {
        if (bots.empty())
            return;

        std::string const scopeKey = OllamaScopeKey(player, source, channel ? channel->GetChannelId() : 0,
                                                    channel ? channel->GetName() : std::string());
        Room copy;
        {
            std::lock_guard<std::mutex> lock(g_roomsMutex);
            Room& room = RoomFor(scopeKey, now);
            NoteAudience(room, false, now);
            if (now < room.nextTry || SecondsSince(room.lastLine, now) < room.silenceSeconds ||
                SecondsSince(g_lastChannelOpener, now) < kChannelOpenerGapSeconds)
                return;

            room.nextTry = now + std::chrono::seconds(kTryAgainSeconds * ++room.tries);
            copy = room;
        }

        std::vector<Player*> ready;
        for (Player* bot : bots)
            if (Governor_CanSend(bot->GetGUID(), scopeKey))
                ready.push_back(bot);

        if (Player* bot = PickSpeaker(ready, copy.lastOpenerBot))
        {
            g_lastChannelOpener = now;
            AskOpener(scopeKey, copy, bot, nullptr, source, channel, now);
        }
    }

    // General of the player's zone, and the player's guild. Only for a player who is not in a group.
    void TickChannelsOf(Player* player, TimePoint now)
    {
        bool const useGeneral = g_Opener.inGeneral && !g_DisableForCustomChannels;
        bool const useGuild   = g_Opener.inGuild && !g_DisableForGuild && player->GetGuildId();

        std::vector<Player*> inZone;
        std::vector<Player*> inGuild;
        for (auto const& [guid, bot] : ObjectAccessor::GetPlayers())
        {
            if (!IsLiveBot(bot) || !bot->IsAlive() || bot->IsInCombat())
                continue;
            if (useGuild && bot->GetGuildId() == player->GetGuildId())
                inGuild.push_back(bot);
            if (useGeneral && bot->GetTeamId() == player->GetTeamId() && bot->GetZoneId() == player->GetZoneId())
                inZone.push_back(bot);
        }

        if (!inZone.empty())
        {
            Channel* channel = OllamaResolveZoneChannel(inZone.front(), uint32_t(ChatChannelId::GENERAL));
            if (channel && OllamaIsOnChannel(channel, player->GetGUID()))
            {
                inZone.erase(std::remove_if(inZone.begin(), inZone.end(), [&](Player* bot)
                {
                    return !OllamaIsOnChannel(channel, bot->GetGUID());
                }), inZone.end());
                TickChannel(player, SRC_GENERAL_LOCAL, channel, inZone, now);
            }
        }

        TickChannel(player, SRC_GUILD_LOCAL, nullptr, inGuild, now);
    }

    void PruneRooms(TimePoint now)
    {
        std::lock_guard<std::mutex> lock(g_roomsMutex);
        for (auto it = g_rooms.begin(); it != g_rooms.end();)
        {
            if (SecondsSince(it->second.touched, now) > kRoomLifetimeSeconds)
                it = g_rooms.erase(it);
            else
                ++it;
        }
    }

    // --- events (any thread) ------------------------------------------------

    void HoldEvent(Player* player, EventKind kind, std::string detail, bool aboutActor = true)
    {
        TimePoint const now = Clock::now();
        HeldEvent ev;
        ev.kind        = kind;
        ev.actor       = aboutActor ? player->GetGUID().GetRawValue() : 0;
        ev.actorIsReal = aboutActor && OllamaIsRealPlayer(player);
        ev.actorName   = player->GetName();
        ev.detail      = std::move(detail);
        ev.when        = now;

        std::lock_guard<std::mutex> lock(g_roomsMutex);
        Room& room = RoomFor(OllamaScopeKey(player, SRC_PARTY_LOCAL), now);

        if (kind == EventKind::Wipe)
            room.held.erase(std::remove_if(room.held.begin(), room.held.end(), [](HeldEvent const& held)
            {
                return held.kind == EventKind::Death || held.kind == EventKind::Wipe;
            }), room.held.end());

        // The whole group hands in the same quest: one event, the player's if a player is among them.
        if (kind == EventKind::Quest)
            for (HeldEvent& held : room.held)
                if (held.kind == EventKind::Quest && held.detail == ev.detail)
                {
                    if (ev.actorIsReal && !held.actorIsReal)
                        held = ev;
                    return;
                }

        room.recent.push_back({ EventText(ev, 0), now });
        while (room.recent.size() > kMaxRecent)
            room.recent.pop_front();

        room.held.push_back(std::move(ev));
        if (room.held.size() > kMaxHeld)
            room.held.erase(std::max_element(room.held.begin(), room.held.end(),
                [](HeldEvent const& a, HeldEvent const& b) { return a.kind < b.kind; }));   // the oldest of the least
    }

    // Usable, and a better item than what is worn in its slot.
    bool IsUpgradeFor(Player* player, Item* item, ItemTemplate const* proto)
    {
        if ((proto->Class != ITEM_CLASS_WEAPON && proto->Class != ITEM_CLASS_ARMOR) ||
            player->CanUseItem(proto) != EQUIP_ERR_OK)
            return false;

        uint8 const slot = player->FindEquipSlot(proto, NULL_SLOT, true);
        if (slot == NULL_SLOT)
            return false;

        Item* worn = player->GetItemByPos(INVENTORY_SLOT_BAG_0, slot);
        if (!worn || worn == item)
            return true;

        ItemTemplate const* old = worn->GetTemplate();
        // A plate wearer who picks up cloth has not found an upgrade.
        if (proto->Class == ITEM_CLASS_ARMOR && old->Class == ITEM_CLASS_ARMOR && proto->SubClass != old->SubClass)
            return false;
        return proto->ItemLevel > old->ItemLevel;
    }

    // What this player just stored, if it is worth a reaction. The core stores an item and then calls the loot or roll
    // hook, on the same thread. By the time the hook reaches this module another one may have sold the item, and an
    // item that was never saved is freed at once (mod-junk-to-gold does that), so those hooks only confirm that the
    // last stored item was loot and never touch it.
    struct StoredItem
    {
        uint64_t    player = 0;
        std::string text;
    };
    thread_local StoredItem t_stored;

    void NoteStored(Player* player, Item* item)
    {
        t_stored = {};
        if (!item || !OllamaRooms_HandlesEventsOf(player))
            return;

        ItemTemplate const* proto = item->GetTemplate();
        if (!proto || proto->Quality < ITEM_QUALITY_UNCOMMON)
            return;

        bool const upgrade = IsUpgradeFor(player, item, proto);
        if (proto->Quality == ITEM_QUALITY_UNCOMMON && !upgrade)
            return;

        t_stored = { player->GetGUID().GetRawValue(), proto->Name1 + (upgrade ? ", an upgrade" : "") };
    }

    void NoteLooted(Player* player)
    {
        StoredItem stored;
        std::swap(stored, t_stored);
        if (stored.player && player && stored.player == player->GetGUID().GetRawValue())
            HoldEvent(player, EventKind::Loot, std::move(stored.text));
    }
}

// --------------------------------------------------------------------------

std::string OllamaScopeKey(Player* speaker, ChatChannelSourceLocal source, uint32_t channelId,
                           std::string const& channelName)
{
    if (source == SRC_PARTY_LOCAL || source == SRC_RAID_LOCAL)
        if (Group* group = speaker->GetGroup())
            return "Group#" + std::to_string(group->GetGUID().GetCounter());

    bool const isGuild = source == SRC_GUILD_LOCAL || source == SRC_OFFICER_LOCAL;
    return Governor_MakeScopeKey(ChatChannelSourceLocalStr[source], channelId, channelName,
                                 isGuild ? speaker->GetGuildId() : 0, speaker->GetZoneId());
}

// --- lines ----------------------------------------------------------------

bool OllamaRooms_IsGreeting(Player* speaker, std::string const& message)
{
    if (!g_Opener.enable || g_Opener.greetings.empty())
        return false;

    std::vector<std::string> names;
    if (Group* group = speaker->GetGroup())
        for (Group::MemberSlot const& member : group->GetMemberSlots())
            names.push_back(member.name);
    return IsGreetingLine(message, g_Opener.greetings, g_Opener.greetingFillers, names);
}

void OllamaRooms_NotePlayerLine(std::string const& scopeKey, bool isCommand, bool isGreeting)
{
    if (!RoomsActive())
        return;

    TimePoint const now = Clock::now();
    std::lock_guard<std::mutex> lock(g_roomsMutex);
    Room& room = RoomFor(scopeKey, now);
    ++room.lines;
    if (!isCommand)
    {
        room.unanswered = 0;
        room.second = {};
        // The run already has its conversation; the next opener waits for a real silence. Hello is not one: the first
        // opener still comes, QuietGap seconds after the last answer to it.
        if (room.instance && !isGreeting)
            room.openedInstances.insert(room.instance);
    }
    RestartSilence(room, IsGroupScope(scopeKey), now);
}

uint64_t OllamaRooms_AwaitingBot(std::string const& scopeKey)
{
    if (!RoomsActive())
        return 0;

    std::lock_guard<std::mutex> lock(g_roomsMutex);
    auto it = g_rooms.find(scopeKey);
    if (it == g_rooms.end() || !it->second.line.turnsLeft ||
        SecondsSince(it->second.line.when, Clock::now()) > g_RoomLines.answerWindow)
        return 0;
    return it->second.line.bot;
}

bool OllamaRooms_AwaitsAnswer(std::string const& scopeKey)
{
    if (!g_Opener.enable)
        return false;

    std::lock_guard<std::mutex> lock(g_roomsMutex);
    auto it = g_rooms.find(scopeKey);
    return it != g_rooms.end() && it->second.line.bot && it->second.line.isOpener && !it->second.line.answered &&
           SecondsSince(it->second.line.when, Clock::now()) <= g_RoomLines.answerWindow;
}

std::string OllamaRooms_TakeAnswer(std::string const& scopeKey, uint64_t botGuid)
{
    std::lock_guard<std::mutex> lock(g_roomsMutex);
    auto it = g_rooms.find(scopeKey);
    if (it == g_rooms.end() || it->second.line.bot != botGuid || !it->second.line.turnsLeft)
        return "";

    it->second.unanswered = 0;
    RoomLine& line = it->second.line;
    --line.turnsLeft;
    line.when = Clock::now();
    if (line.answered)
        return "";

    line.answered = true;
    if (line.isOpener)
        ++g_openersAnswered;
    return line.text;
}

bool OllamaRooms_MayDeliver(OllamaChatRequest const& request, Player* bot)
{
    if (request.role != OllamaLineRole::Opener)
        return true;

    {
        std::lock_guard<std::mutex> lock(g_roomsMutex);
        auto it = g_rooms.find(request.scopeKey);
        if (it != g_rooms.end() && it->second.lines != request.roomLines)
            return false;
    }

    bool const toGroup = request.source == SRC_PARTY_LOCAL || request.source == SRC_RAID_LOCAL;
    Group* group = toGroup ? bot->GetGroup() : nullptr;
    return !group || !LookAtGroup(group).inCombat;
}

void OllamaRooms_NoteBotLine(OllamaChatRequest const& request, std::string const& text)
{
    if (!RoomsActive() || request.source == SRC_WHISPER_LOCAL)
        return;

    TimePoint const now = Clock::now();
    std::lock_guard<std::mutex> lock(g_roomsMutex);
    Room& room = RoomFor(request.scopeKey, now);
    ++room.lines;

    if (request.role == OllamaLineRole::Reply)
    {
        if (room.line.bot == request.botGuid)
            room.line.when = now;
        RestartSilence(room, IsGroupScope(request.scopeKey), now);
        return;
    }

    room.line = { request.botGuid, text, now, std::max<uint32_t>(1, g_RoomLines.followTurns), false,
                  request.role == OllamaLineRole::Opener };

    if (request.role == OllamaLineRole::Reaction)
    {
        // A busy dungeon would never get an opener if a reaction restarted the silence.
        room.holdUntil = now + std::chrono::seconds(g_Reaction.openerHold);
        ++g_reactionsSaid;
        if (!request.isSecondReaction && !room.asked.empty() && urand(1, 100) <= g_Reaction.secondChance)
            room.second = { true, now + std::chrono::seconds(urand(2, 5)), text, request.botName, room.asked };
        return;
    }

    if (request.role == OllamaLineRole::Opener)
    {
        ++g_openersSaid;
        ++room.unanswered;
        room.lastOpenerBot = request.botGuid;
        room.tries   = 0;
        room.nextTry = {};
        if (request.instanceId)
            room.openedInstances.insert(request.instanceId);
    }
    RestartSilence(room, IsGroupScope(request.scopeKey), now);
}

// --- events ---------------------------------------------------------------

bool OllamaRooms_HandlesEventsOf(Player* player)
{
    return g_Enable && g_Reaction.enable && !g_DisableForParty && player && player->IsInWorld() && player->GetGroup() &&
           !OnBattleground(player) && OllamaGroupHasRealPlayer(player);
}

void OllamaRooms_NoteGuildNews(uint32_t guildId, std::string const& text)
{
    if (!g_Opener.enable || !guildId || text.empty())
        return;

    TimePoint const now = Clock::now();
    std::lock_guard<std::mutex> lock(g_roomsMutex);
    auto it = g_rooms.find(Governor_MakeScopeKey(ChatChannelSourceLocalStr[SRC_GUILD_LOCAL], 0, "", guildId, 0));
    if (it == g_rooms.end() || SecondsSince(it->second.seen, now) > kAudienceGoneSeconds)
        return;

    it->second.recent.push_back({ text, now });
    while (it->second.recent.size() > kMaxRecent)
        it->second.recent.pop_front();
}

OllamaRoomEvents::OllamaRoomEvents()
    : PlayerScript("OllamaRoomEvents", {
          PLAYERHOOK_ON_PLAYER_JUST_DIED,
          PLAYERHOOK_ON_CREATURE_KILL_CREDIT,
          PLAYERHOOK_ON_STORE_NEW_ITEM,
          PLAYERHOOK_ON_LOOT_ITEM,
          PLAYERHOOK_ON_GROUP_ROLL_REWARD_ITEM,
          PLAYERHOOK_ON_PLAYER_COMPLETE_QUEST,
          PLAYERHOOK_ON_LEVEL_CHANGED,
      }) { }

void OllamaRoomEvents::OnPlayerJustDied(Player* player)
{
    if (!OllamaRooms_HandlesEventsOf(player))
        return;

    // A wipe is the last death of a group of at least two in the same place.
    uint32_t here = 0;
    bool anyAlive = false;
    for (GroupReference* ref = player->GetGroup()->GetFirstMember(); ref; ref = ref->next())
    {
        Player* member = ref->GetSource();
        if (!member || !member->IsInWorld() || member->GetMap() != player->GetMap())
            continue;
        ++here;
        anyAlive = anyAlive || (member != player && member->IsAlive());
    }

    if (here >= 2 && !anyAlive && player->GetMap()->IsDungeon())
        HoldEvent(player, EventKind::Wipe, "", false);
    else
        HoldEvent(player, EventKind::Death, "");
}

void OllamaRoomEvents::OnPlayerCreatureKillCredit(Player* player, Creature* killed)
{
    if (!killed || (!killed->isWorldBoss() && !killed->IsDungeonBoss()) || !OllamaRooms_HandlesEventsOf(player))
        return;

    // One kill, one event.
    {
        TimePoint const now = Clock::now();
        uint64_t const guid = killed->GetGUID().GetRawValue();
        std::lock_guard<std::mutex> lock(g_roomsMutex);
        Room& room = RoomFor(OllamaScopeKey(player, SRC_PARTY_LOCAL), now);
        for (auto const& [boss, when] : room.creditedBosses)
            if (boss == guid && SecondsSince(when, now) < 60.0)
                return;
        room.creditedBosses.push_back({ guid, now });
        if (room.creditedBosses.size() > 4)
            room.creditedBosses.pop_front();
    }

    HoldEvent(player, EventKind::Boss, killed->GetName(), false);

    for (GroupReference* ref = player->GetGroup()->GetFirstMember(); ref; ref = ref->next())
    {
        Player* member = ref->GetSource();
        if (!member || !member->IsInWorld() || member->GetMap() != player->GetMap())
            continue;

        if (!member->IsAlive())
        {
            HoldEvent(member, EventKind::CloseCall, member->GetName() + " was dead at the end", false);
            return;
        }
        if (PlayerbotAI::IsHeal(member) && member->GetMaxPower(POWER_MANA) > 0 &&
            member->GetPower(POWER_MANA) * 100 < member->GetMaxPower(POWER_MANA) * kHealerOutOfManaPct)
        {
            HoldEvent(member, EventKind::CloseCall, "the healer " + member->GetName() + " was out of mana", false);
            return;
        }
    }
}

void OllamaRoomEvents::OnPlayerStoreNewItem(Player* player, Item* item, uint32 /*count*/)
{
    NoteStored(player, item);
}

void OllamaRoomEvents::OnPlayerLootItem(Player* player, Item* /*maybeFreed*/, uint32 /*count*/, ObjectGuid /*lootguid*/)
{
    NoteLooted(player);
}

void OllamaRoomEvents::OnPlayerGroupRollRewardItem(Player* player, Item* /*maybeFreed*/, uint32 /*count*/,
                                                   RollVote /*voteType*/, Roll* /*roll*/)
{
    NoteLooted(player);
}

void OllamaRoomEvents::OnPlayerCompleteQuest(Player* player, Quest const* quest)
{
    // The dungeon finder pays its reward out as a quest.
    if (quest && !quest->IsDFQuest() && OllamaRooms_HandlesEventsOf(player))
        HoldEvent(player, EventKind::Quest, quest->GetTitle());
}

void OllamaRoomEvents::OnPlayerLevelChanged(Player* player, uint8 oldLevel)
{
    // One level: a bot that playerbots sets to a new level did not earn it here.
    if (OllamaRooms_HandlesEventsOf(player) && player->GetLevel() == oldLevel + 1)
        HoldEvent(player, EventKind::LevelUp, std::to_string(player->GetLevel()));
}

// --- maintenance ----------------------------------------------------------

void OllamaRooms_Update(uint32_t diff)
{
    static uint32_t groupTimer = kGroupTickMs;
    static uint32_t channelTimer = kChannelTickMs;
    if (!RoomsActive())
        return;

    groupTimer -= std::min(groupTimer, diff);
    channelTimer -= std::min(channelTimer, diff);
    if (groupTimer)
        return;
    groupTimer = kGroupTickMs;

    TimePoint const now = Clock::now();
    bool const channelsDue = channelTimer == 0;
    if (channelsDue)
    {
        channelTimer = kChannelTickMs;
        PruneRooms(now);
    }

    if (!g_Opener.enable && !g_Reaction.enable)
        return;

    OllamaWorldSnapshot world;
    world.Build();

    std::set<Group*> groups;
    for (Player* player : world.realPlayers)
    {
        if (Group* group = player->GetGroup())
            groups.insert(group);
        else if (channelsDue && g_Opener.enable && !player->isAFK() && !player->GetMap()->Instanceable())
            TickChannelsOf(player, now);
    }

    if (g_DisableForParty)
        return;
    for (Group* group : groups)
        TickGroup(group, now);
}

void OllamaRooms_ForgetBot(ObjectGuid botGuid)
{
    std::lock_guard<std::mutex> lock(g_roomsMutex);
    for (auto& [key, room] : g_rooms)
        if (room.line.bot == botGuid.GetRawValue())
            room.line = {};
}

OllamaRoomStats OllamaRooms_GetStats()
{
    std::lock_guard<std::mutex> lock(g_roomsMutex);
    return { static_cast<uint32_t>(g_rooms.size()), g_openersAsked.load(), g_openersSaid.load(),
             g_openersAnswered.load(), g_reactionsAsked.load(), g_reactionsSaid.load() };
}
