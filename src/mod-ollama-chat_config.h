#ifndef MOD_OLLAMA_CHAT_CONFIG_H
#define MOD_OLLAMA_CHAT_CONFIG_H

#include <array>
#include <string>
#include <cstdint>
#include <vector>
#include <deque>
#include <unordered_map>
#include <set>
#include <utility>
#include <mutex>
#include <ctime>
#include "ScriptMgr.h"  // Ensure WorldScript is defined

// --------------------------------------------
// Distance/Range Configuration
// --------------------------------------------
extern float      g_SayDistance;
extern float      g_YellDistance;
extern float      g_RandomChatterRealPlayerDistance;
extern float      g_EventChatterRealPlayerDistance;

// --------------------------------------------
// Bot/Player Chatter Probability & Limits
// --------------------------------------------
// Per-channel-type reply chances
extern uint32_t   g_PlayerReplyChance_Say;
extern uint32_t   g_BotReplyChance_Say;
extern uint32_t   g_PlayerReplyChance_Channel;
extern uint32_t   g_BotReplyChance_Channel;
extern uint32_t   g_PlayerReplyChance_Party;
extern uint32_t   g_BotReplyChance_Party;
extern uint32_t   g_PlayerReplyChance_Guild;
extern uint32_t   g_BotReplyChance_Guild;

extern uint32_t   g_MaxBotsToPick;
extern uint32_t   g_MaxBotsToPickParty;    // 0 = use MaxBotsToPick
extern uint32_t   g_MaxBotsToPickRaid;     // 0 = use MaxBotsToPick
extern uint32_t   g_PartyTankPickWeight;   // 1 = no preference
extern uint32_t   g_RandomChatterBotCommentChance;
extern uint32_t   g_RandomChatterMaxBotsPerPlayer;
extern uint32_t   g_EventChatterBotCommentChance;
extern uint32_t   g_EventChatterBotSelfCommentChance;
extern uint32_t   g_EventChatterMaxBotsPerPlayer;

// --------------------------------------------
// Ollama LLM API Configuration
// --------------------------------------------

// Which wire format OllamaChat.Url speaks. Everything in the module still
// calls this "Ollama"; the provider only changes how one request is encoded
// and decoded in mod-ollama-chat_api.cpp.
enum class OllamaProvider : uint8_t
{
    Ollama = 0,     // Ollama's native /api/generate
    OpenAI,         // OpenAI Chat Completions format: OpenAI, OpenRouter, Groq,
                    // Mistral, DeepSeek, xAI, Gemini (compat endpoint), LM Studio,
                    // vLLM, llama.cpp server, and Ollama's own /v1/chat/completions
    Anthropic,      // Anthropic Messages API (Claude)
};

OllamaProvider OllamaProvider_Parse(const std::string& text);
const char*    OllamaProvider_Name(OllamaProvider provider);
std::string    OllamaThinkEffort_Parse(const std::string& text);   // low..max, else medium

extern std::string g_OllamaUrl;
extern std::string g_OllamaModel;
extern OllamaProvider g_OllamaProvider;
extern std::string g_OllamaApiKey;            // never log this
extern std::string g_OllamaApiKeyHeader;      // empty = provider default header
extern int32_t     g_OllamaVerifyCertificates; // -1 auto (on when ApiKey set), 0 off, 1 on
extern uint32_t    g_OllamaNumPredict;
extern float       g_OllamaTemperature;
extern float       g_OllamaTopP;
extern float       g_OllamaRepeatPenalty;
extern uint32_t    g_OllamaNumCtx;
extern uint32_t    g_OllamaNumThreads;
extern std::string g_OllamaStop;
extern std::string g_OllamaSystemPrompt;
extern std::string g_OllamaSeed;

// Optional sampling controls for response diversity. All default to "unset",
// in which case the field is not sent at all and the model's default applies.
extern int32_t     g_OllamaTopK;              // -1 = unset
extern float       g_OllamaMinP;              // -1 = unset
extern float       g_OllamaPresencePenalty;   // <= -999 = unset
extern float       g_OllamaFrequencyPenalty;  // <= -999 = unset

// --------------------------------------------
// Concurrency/Queueing
// --------------------------------------------
extern uint32_t    g_MaxConcurrentQueries;

// --------------------------------------------
// Feature Toggles & Core Settings
// --------------------------------------------
extern bool        g_Enable;
extern bool        g_DisableRepliesInCombat;
extern bool        g_EnableRandomChatter;
extern bool        g_EnableEventChatter;
extern bool        g_EnableRPPersonalities;
extern bool        g_EnableWhisperReplies;
extern bool        g_DebugEnabled;
extern bool        g_DebugShowFullPrompt;

// --------------------------------------------
// Random Chatter Timing
// --------------------------------------------
extern uint32_t    g_MinRandomInterval;
extern uint32_t    g_MaxRandomInterval;

// --------------------------------------------
// Conversation History Settings
// --------------------------------------------
extern uint32_t    g_MaxConversationHistory;
extern uint32_t    g_ConversationHistorySaveInterval;

// --------------------------------------------
// Prompt Templates
// --------------------------------------------
extern std::string g_RandomChatterPromptTemplate;
extern std::vector<std::string> g_RandomChatterPromptVariations;
extern std::vector<std::string> g_RandomChatterQuestionVariations;
extern std::string g_EventChatterPromptTemplate;
extern std::string g_ChatPromptTemplate;
extern std::string g_ChatExtraInfoTemplate;

// {chat_channel} and {addressed} for ChatPromptTemplate: where a line was said and whether it was aimed at this bot.
extern std::string g_ChannelPhraseParty;
extern std::string g_ChannelPhraseRaid;
extern std::string g_ChannelPhraseGuild;
extern std::string g_ChannelPhraseOfficer;
extern std::string g_ChannelPhraseWhisper;
extern std::string g_ChannelPhraseSay;
extern std::string g_ChannelPhraseYell;
extern std::string g_ChannelPhraseCustom;     // {channel_name}
extern std::string g_AddressedNamed;
extern std::string g_AddressedWhisper;
extern std::string g_AddressedNotAimed;
extern std::string g_AddressedConversation;

// A reply that is only this token means "say nothing" (empty = feature off). Workers get it through the request.
extern std::string g_SkipToken;

// {situation} for ChatPromptTemplate. Empty template = off. g_SituationEnabled mirrors "template not empty" so the
// script hooks, which run off the world thread, never read the string itself.
extern std::string g_SituationTemplate;
extern bool        g_SituationEnabled;
extern uint32_t    g_SituationBetweenPullsSeconds;
extern uint32_t    g_SituationEventWindowSeconds;
extern uint32_t    g_SituationRaidSummaryAbove;

// Bot actions (OllamaChat.Actions.*): a real player in the bot's group asks for water, a healthstone or a buff and the
// bot does it. Off by default. The strings are read on the world thread only; a worker gets the silent line through
// the request.
extern bool        g_ActionsEnable;
extern std::string g_ActionsPromptTemplate;      // {bot_actions} {player_name} {bot_name}
extern std::string g_ActionsTextWater;
extern std::string g_ActionsTextFood;
extern std::string g_ActionsTextHealthstone;
extern std::string g_ActionsTextSoulstone;
extern std::string g_ActionsTextBuff;            // {spell_name}
extern std::string g_ActionsSilentLine;
extern std::string g_ActionsBuffSpells;
extern uint32_t    g_ActionsCooldownSeconds;
extern float       g_ActionsTradeRange;
extern uint32_t    g_ActionsTradeTimeoutSeconds;
extern float       g_ActionsWalkRange;
extern std::string g_ActionsKeywordsWater;       // comma-separated words that ask for the verb
extern std::string g_ActionsKeywordsFood;
extern std::string g_ActionsKeywordsHealthstone;
extern std::string g_ActionsKeywordsSoulstone;
extern std::string g_ActionsKeywordsBuff;
extern std::string g_ActionsKeywordsSummon;
extern std::string g_ActionsTextSummon;          // {target_name}
extern std::string g_ActionsTextSummonSelf;      // {target_name}: the asker is the one to summon
extern std::string g_ActionsTextSummonNone;      // {reason}: a summon was asked for and is not possible
extern std::string g_ActionsSummonLine;          // {target_name}
extern std::string g_ActionsSummonClickLine;     // {player_name}, {target_name}: asks a player for the click at a stone
extern std::string g_ActionsSummonRitualLine;    // {player_name}, {target_name}: asks players for the ritual's clicks
extern float       g_ActionsSummonDistance;
extern float       g_ActionsSummonHelperRange;
extern float       g_ActionsSummonStoneRange;    // 0 = no meeting stones
extern bool        g_ActionsSummonPreferStone;
extern uint32_t    g_ActionsSummonCooldownSeconds;

// Why a summon is not possible. Each has a text for the prompt, OllamaChat.Actions.SummonWhy.<name>, with
// {target_name} and {player_name} (the one asking). The order is that of the table in config.cpp.
enum class OllamaSummonWhy : uint8_t
{
    None,
    Cooldown,
    Busy,
    Combat,
    Dead,
    Travel,
    Place,
    NoWay,
    StoneLevel,
    StoneHelper,
    RitualCooldown,
    RitualCost,
    RitualHelpers,
    NobodyFar,
    TargetSelf,
    TargetOffline,
    TargetLoading,
    TargetNotInGroup,
    TargetDead,
    TargetCombat,
    TargetFlight,
    TargetPending,
    TargetNear,
    TargetWithAsker,
    TargetInstance,
    Count
};

// The <name> of the config key; also what the log and the .ollama action command say.
char const* OllamaSummonWhyName(OllamaSummonWhy why);
extern std::array<std::string, static_cast<std::size_t>(OllamaSummonWhy::Count)> g_ActionsSummonWhy;

// --------------------------------------------
// Personality and Prompt Data
// --------------------------------------------
extern std::unordered_map<uint64_t, std::string> g_BotPersonalityList;
extern std::unordered_map<std::string, std::string> g_PersonalityPrompts;
extern std::vector<std::string> g_PersonalityKeys;
extern std::vector<std::string> g_PersonalityKeysRandomOnly; // Personalities that can be randomly assigned

// The split form of a personality: how the person types (always in the prompt) apart from what they like to talk about
// (only when it fits, or now and then). A template row without a style keeps using its prompt text as one block.
struct OllamaPersonalityTraits
{
    std::string              style;
    std::string              interests;
    std::vector<std::string> keywords;       // words in a line that make the interests fit
    uint32_t                 weight = 100;   // relative chance in the random assignment; 0 = never
};
extern std::unordered_map<std::string, OllamaPersonalityTraits> g_PersonalityTraits;
extern bool        g_PersonalityHasRollColumns;        // mod_ollama_chat_personality has `manual` and `weighted`
extern uint32_t    g_PersonalityInterestChance;        // percent, when no keyword matches
extern std::string g_PersonalityInterestTemplate;      // {interests}

// --------------------------------------------
// Length hint (OllamaChat.LengthHint.*)
// --------------------------------------------
struct OllamaLengthWeights
{
    uint32_t brief  = 0;
    uint32_t medium = 0;
    uint32_t full   = 0;
};
extern bool                g_LengthHintEnable;
extern OllamaLengthWeights g_LengthHintReply;
extern OllamaLengthWeights g_LengthHintOpener;
extern OllamaLengthWeights g_LengthHintReaction;
extern std::string         g_LengthHintShortText;
extern std::string         g_LengthHintMediumText;
extern std::string         g_LengthHintLongText;

// --------------------------------------------
// Lines said to the room (OllamaChat.RoomLines.*, .Opener.*, .Reaction.*; see mod-ollama-chat_rooms.h)
// --------------------------------------------
struct OllamaRoomLinesConfig
{
    bool     remember     = false;
    uint32_t answerWindow = 180;    // seconds
    uint32_t followTurns  = 3;
};
extern OllamaRoomLinesConfig g_RoomLines;

// The strings are read on the world thread only; script hooks on a map thread read the plain values.
struct OllamaOpenerConfig
{
    bool     enable            = false;
    bool     inParty           = true;
    bool     inGeneral         = true;
    bool     inGuild           = true;
    uint32_t firstDelayMin     = 30;    // seconds, all of them
    uint32_t firstDelayMax     = 90;
    uint32_t quietGap          = 30;
    uint32_t silenceMin        = 300;
    uint32_t silenceMax        = 480;
    uint32_t channelSilenceMin = 600;
    uint32_t channelSilenceMax = 900;
    uint32_t interestChance    = 50;    // percent

    std::vector<std::string> greetings;         // a line of these does not use up the first opener of a run
    std::vector<std::string> greetingFillers;

    std::string promptTemplate;
    std::vector<std::string> askPlayer;
    std::vector<std::string> askRun;
    std::vector<std::string> askWorld;
    std::vector<std::string> askQuest;
    std::vector<std::string> askRecent;
    std::vector<std::string> followUp;
    std::vector<std::string> general;
    std::vector<std::string> generalQuest;
    std::vector<std::string> guild;
    std::vector<std::string> guildNews;
};
extern OllamaOpenerConfig g_Opener;

struct OllamaReactionConfig
{
    bool     enable          = false;
    uint32_t chanceWipe      = 100;     // percent
    uint32_t chanceBoss      = 80;
    uint32_t chanceDeath     = 50;
    uint32_t chanceLoot      = 50;
    uint32_t chanceOther     = 25;
    uint32_t secondChance    = 25;
    uint32_t expireSeconds   = 30;
    uint32_t maxHoldSeconds  = 180;
    uint32_t cooldownSeconds = 15;
    uint32_t openerHold      = 120;     // seconds

    std::string promptTemplate;
    std::string alsoTemplate;
    std::string secondTemplate;
};
extern OllamaReactionConfig g_Reaction;

extern std::string g_AddressedAfterOpener;          // {bot_line}
extern std::string g_ChatHistoryOpenerTemplate;     // {player_name}, {bot_reply}
extern bool        g_EventChatterSay;

// Drop a reply in which the model talks itself through what to say.
extern bool                g_RejectReasoning;
extern std::string g_DefaultPersonalityPrompt;

// --------------------------------------------
// Chat History Templates and Toggles
// --------------------------------------------
extern bool        g_EnableChatHistory;
extern std::string g_ChatHistoryHeaderTemplate;
extern std::string g_ChatHistoryLineTemplate;
extern std::string g_ChatHistoryFooterTemplate;

// --------------------------------------------
// Chatbot Snapshot Template
// --------------------------------------------
extern bool        g_EnableChatBotSnapshotTemplate;
extern std::string g_ChatBotSnapshotTemplate;

// --------------------------------------------
// Conversation History Store and Mutex
// --------------------------------------------
// One turn of a bot/player conversation.
//
// `persisted` is what keeps SaveBotConversationHistoryToDB() from rewriting
// the whole window every save interval. It is set once the row has been handed
// to the database, and is false for anything appended since the last save.
struct BotConversationEntry
{
    std::string playerMessage;
    std::string botReply;
    bool        persisted = false;
};

extern std::unordered_map<uint64_t, std::unordered_map<uint64_t, std::deque<BotConversationEntry>>> g_BotConversationHistory;
extern std::mutex   g_ConversationHistoryMutex;
extern time_t       g_LastHistorySaveTime;

// --------------------------------------------
// Blacklist: Prefixes for Commands (not chat)
// --------------------------------------------
extern std::vector<std::string> g_BlacklistCommands;

// --------------------------------------------
// Think Mode (see mod-ollama-chat_capability.h)
// --------------------------------------------
extern bool     g_ThinkModeEnableForModule;   // deprecated; maps onto ThinkMode
extern uint8_t  g_ThinkModePolicy;            // OllamaThinkPolicy
extern uint32_t g_ThinkMaxLatencyMs;
// Extra num_predict headroom granted when reasoning tokens are expected --
// either because think mode is on, or because the model reasons whether or not
// it is asked to. Without it a small NumPredict is spent on reasoning and the
// reply comes back empty. 0 disables the headroom entirely.
extern uint32_t g_ReasoningTokenReserve;
// How hard the model reasons when think mode asks it to: low/medium/high/xhigh/
// max. Sent as reasoning_effort (openai) or output_config.effort (anthropic).
extern std::string g_ThinkEffort;
extern uint32_t g_CapabilityProbeTimeoutSeconds;

// --------------------------------------------
// HTTP / dispatcher
// --------------------------------------------
extern uint32_t g_HttpTimeoutSeconds;
extern uint32_t g_RateLimitRetries;          // retries on HTTP 429/503/529
extern uint32_t g_RateLimitMaxWaitSeconds;   // cap on one back-off sleep
extern uint32_t g_DispatchWorkerThreads;
extern uint32_t g_MaxQueueDepth;

// --------------------------------------------
// Response post-processing
// --------------------------------------------
extern uint32_t g_MaxReplyLength;
extern bool     g_ResponseStripMarkdown;
extern bool     g_ResponseStripDecorativeUnicode;

// --------------------------------------------
// Conversation governor
// --------------------------------------------
extern uint8_t  g_MaxChainDepth;
extern uint32_t g_ChainChanceDecayPct;
extern bool     g_RequireRecentHuman;
extern uint32_t g_HumanWindowSeconds;
extern uint32_t g_BotCooldownSeconds;
extern uint32_t g_ScopeCooldownSeconds;
// Party/raid groups at or below this many members count as direct address,
// so a bot answering a person in them is not held back by the ambient
// pacing cooldowns. 0 disables the group case entirely.
extern uint32_t g_DirectAddressGroupSize;
// How long after a bot answers someone that person keeps its attention in
// that scope. 0 disables the open-conversation rule.
extern uint32_t g_ConversationWindowSeconds;
// Reply chance used instead of the ambient per-channel chance when the line
// is aimed at this bot.
extern uint32_t g_DirectAddressReplyChance;
extern uint32_t g_ScopeMessagesPerMinute;
extern uint32_t g_GlobalMessagesPerMinute;
extern uint32_t g_BotHistorySize;
extern uint32_t g_ScopeHistorySize;
extern float    g_RepetitionSimilarityThreshold;
extern uint32_t g_RepetitionWindowSeconds;
extern uint32_t g_OpenerHistorySize;

// --------------------------------------------
// Topic engine
// --------------------------------------------
extern uint32_t g_TopicWeightPeople;
extern uint32_t g_TopicWeightWorld;
extern uint32_t g_TopicWeightActivity;
extern uint32_t g_TopicWeightSelf;
extern uint32_t g_TopicWeightGuild;
extern uint32_t g_TopicMemoryCount;
extern uint32_t g_TopicEventMemorySize;
extern uint32_t g_TopicEventMemorySeconds;
extern float    g_TopicPlayerRadius;
extern uint32_t g_RandomChatterQuestionChance;

extern std::vector<std::string> g_EnvCommentNearbyPlayer;
extern std::vector<std::string> g_EnvCommentGroupMember;
extern std::vector<std::string> g_EnvCommentGuildMemberOnline;
extern std::vector<std::string> g_EnvCommentRecentEvent;
extern std::vector<std::string> g_EnvCommentNamedNpc;
extern std::vector<std::string> g_EnvCommentZoneLandmark;
extern std::vector<std::string> g_EnvCommentTimeOfDay;
extern std::vector<std::string> g_EnvCommentCorpse;
extern std::vector<std::string> g_EnvCommentDanger;
extern std::vector<std::string> g_EnvCommentQuestObjective;
extern std::vector<std::string> g_EnvCommentGroupNeed;

// --------------------------------------------
// Game-state snapshot limits
// --------------------------------------------
extern bool     g_SnapshotIncludeSpells;
extern uint32_t g_SnapshotMaxSpells;
extern uint32_t g_SnapshotMaxCreatures;
extern uint32_t g_SnapshotMaxObjects;
extern uint32_t g_SnapshotMaxPlayers;

// --------------------------------------------
// Roleplay mode
// --------------------------------------------
extern bool        g_RoleplayEnable;
extern uint8_t     g_RoleplayStrictness;
extern bool        g_RoleplayUseRaceVoice;
extern bool        g_RoleplayUseClassVoice;
extern bool        g_RoleplayFactionAttitude;
extern bool        g_RoleplayBlockMetaTerms;
extern std::string g_RoleplayMetaTermList;
extern bool        g_RoleplayCrossFactionGibberish;
extern std::vector<std::string> g_RoleplayPromptVariations;
extern std::vector<std::string> g_RoleplayQuestionVariations;

// --------------------------------------------
// How long a looping emote state (dance) is allowed to run before the module
// clears it. Nothing else clears it for a bot: the core only does so on a
// movement packet from a real client. 0 leaves it set forever.
extern uint32_t g_StateEmoteDurationMs;

// Percent chance (0-100) that a reply's prompt invites a gesture at all.
// Offering it on every line makes bots gesture almost constantly. 0 = never.
extern int      g_GestureChance;

// TEXT_EMOTE_* to play when the model supplies a gesture name the table does
// not know. Resolved from its config name on the world thread at load, because
// ExtractEmoteTag runs on a worker and must not read a config string. 0 = none.
extern uint32_t g_EmoteFallbackId;

// Embodiment: facing, gestures, emote reactions
// --------------------------------------------
extern bool     g_EnableBotFacing;
extern bool     g_EnableBotEmotes;
extern uint32_t g_BotExpressionDelayMs;
extern float    g_BotFacingMaxDistance;
extern bool     g_EnableEmoteReactions;
extern uint32_t g_EmoteReplyChance;
extern uint32_t g_EmoteReplyMirrorWeight;
extern uint32_t g_EmoteReplyCounterWeight;
extern uint32_t g_EmoteReplySpeakWeight;
extern uint32_t g_EmoteReactionCooldownSeconds;
extern std::string g_EmoteReactionPromptTemplate;

// --------------------------------------------
// Long-term memory and relationships
// --------------------------------------------
extern bool        g_MemoryEnable;
extern uint32_t    g_MemoryHistoryTokenLimit;   // condense once history exceeds this
extern uint32_t    g_MemoryPromptTokenBudget;   // how much of the prompt memories may use
extern uint32_t    g_MemoryMaxPerBot;
extern uint32_t    g_MemorySaveInterval;        // minutes
extern std::string g_MemoryCondensePrompt;
extern std::string g_MemoryPromptTemplate;

extern bool        g_RelationshipEnable;
extern uint32_t    g_RelationshipMentionThreshold;
extern uint32_t    g_RelationshipMaxPerPrompt;
extern uint32_t    g_RelationshipMaxLength;
extern std::string g_RelationshipUpdatePrompt;
extern std::string g_RelationshipPromptTemplate;

extern time_t      g_LastMemorySaveTime;

// --------------------------------------------
// Environment/Contextual Random Chatter Templates
// --------------------------------------------
extern std::vector<std::string> g_EnvCommentCreature;
extern std::vector<std::string> g_EnvCommentGameObject;
extern std::vector<std::string> g_EnvCommentEquippedItem;
extern std::vector<std::string> g_EnvCommentBagItem;
extern std::vector<std::string> g_EnvCommentBagItemSell;
extern std::vector<std::string> g_EnvCommentSpell;
extern std::vector<std::string> g_EnvCommentQuestArea;
extern std::vector<std::string> g_EnvCommentVendor;
extern std::vector<std::string> g_EnvCommentQuestgiver;
extern std::vector<std::string> g_EnvCommentBagSlots;
extern std::vector<std::string> g_EnvCommentDungeon;
extern std::vector<std::string> g_EnvCommentUnfinishedQuest;

// --------------------------------------------
// Guild-Specific Random Chatter Templates
// --------------------------------------------
extern std::vector<std::string> g_GuildEnvCommentGuildMember;
extern std::vector<std::string> g_GuildEnvCommentGuildRank;
extern std::vector<std::string> g_GuildEnvCommentGuildBank;
extern std::vector<std::string> g_GuildEnvCommentGuildMOTD;
extern std::vector<std::string> g_GuildEnvCommentGuildInfo;
extern std::vector<std::string> g_GuildEnvCommentGuildOnlineMembers;
extern std::vector<std::string> g_GuildEnvCommentGuildRaid;
extern std::vector<std::string> g_GuildEnvCommentGuildEndgame;
extern std::vector<std::string> g_GuildEnvCommentGuildStrategy;
extern std::vector<std::string> g_GuildEnvCommentGuildGroup;
extern std::vector<std::string> g_GuildEnvCommentGuildPvP;
extern std::vector<std::string> g_GuildEnvCommentGuildCommunity;

// --------------------------------------------
// Guild-Specific Random Chatter Configuration
// --------------------------------------------
extern bool        g_EnableGuildEventChatter;
extern bool        g_EnableGuildRandomAmbientChatter;
extern uint32_t    g_GuildRandomChatterChance;
extern uint32_t    g_GuildChatterBotCommentChance;
extern uint32_t    g_GuildChatterMaxBotsPerEvent;

// --------------------------------------------
// Guild-Specific Event Chatter Templates
// --------------------------------------------
extern std::string g_GuildEventTypeLevelUp;
extern std::string g_GuildEventTypeDungeonComplete;
extern std::string g_GuildEventTypeEpicGear;
extern std::string g_GuildEventTypeRareGear;
extern std::string g_GuildEventTypeGuildJoin;
extern std::string g_GuildEventTypeGuildLeave;
extern std::string g_GuildEventTypeGuildPromotion;
extern std::string g_GuildEventTypeGuildDemotion;
extern std::string g_GuildEventTypeGuildLogin;
extern std::string g_GuildEventTypeGuildAchievement;

// Chance variables for normal events
extern int g_EventTypeDefeated_Chance;
extern int g_EventTypeDefeatedPlayer_Chance;
extern int g_EventTypePetDefeated_Chance;
extern int g_EventTypeGotItem_Chance;
extern int g_EventTypeDied_Chance;
extern int g_EventTypeCompletedQuest_Chance;
extern int g_EventTypeLearnedSpell_Chance;
extern int g_EventTypeRequestedDuel_Chance;
extern int g_EventTypeStartedDueling_Chance;
extern int g_EventTypeWonDuel_Chance;
extern int g_EventTypeLeveledUp_Chance;
extern int g_EventTypeAchievement_Chance;
extern int g_EventTypeUsedObject_Chance;

// Chance variables for guild events
extern int g_GuildEventTypeEpicGear_Chance;
extern int g_GuildEventTypeRareGear_Chance;
extern int g_GuildEventTypeGuildJoin_Chance;
extern int g_GuildEventTypeGuildLogin_Chance;
extern int g_GuildEventTypeGuildLeave_Chance;
extern int g_GuildEventTypeGuildPromotion_Chance;
extern int g_GuildEventTypeGuildDemotion_Chance;
extern int g_GuildEventTypeGuildAchievement_Chance;
extern int g_GuildEventTypeLevelUp_Chance;
extern int g_GuildEventTypeDungeonComplete_Chance;

// --------------------------------------------
// Bot-Player Sentiment Tracking System
// --------------------------------------------
extern bool        g_EnableSentimentTracking;
extern float       g_SentimentDefaultValue;              // Default sentiment value (0.5 = neutral)
extern float       g_SentimentAdjustmentStrength;        // How much to adjust sentiment per message (0.1)
extern uint32_t    g_SentimentSaveInterval;              // How often to save sentiment to DB (minutes)
extern std::string g_SentimentAnalysisPrompt;            // Prompt template for sentiment analysis
extern std::string g_SentimentPromptTemplate;            // Template for including sentiment in bot prompts

// In-memory sentiment storage and mutex
extern std::unordered_map<uint64_t, std::unordered_map<uint64_t, float>> g_BotPlayerSentiments;
// (bot_guid, player_guid) pairs changed since the last save. Only these are
// written; the map as a whole is not re-REPLACE INTO'd every interval.
extern std::set<std::pair<uint64_t, uint64_t>> g_DirtySentiments;
extern std::mutex g_SentimentMutex;
extern time_t g_LastSentimentSaveTime;

// --------------------------------------------
// RAG (Retrieval-Augmented Generation) System
// --------------------------------------------
extern bool        g_EnableRAG;                          // Enable/disable RAG feature
extern std::string g_RAGDataPath;                        // Path to RAG data files
extern uint32_t    g_RAGMaxRetrievedItems;               // Max items to retrieve
extern float       g_RAGSimilarityThreshold;             // Similarity threshold for retrieval
extern float       g_RAGLocationBoost;                   // Rank boost for entries mentioning the bot's zone/area (0 = off)
extern uint32_t    g_RAGMinQueryWords;                   // Skip retrieval when the query has fewer non-common words (0 = off)
extern bool        g_RAGIgnoreCommonWords;               // Drop common words (the, is, in, ...) from entries and queries
extern std::string g_RAGPromptTemplate;                  // Template for RAG info in prompts

class OllamaRAGSystem;
extern OllamaRAGSystem* g_RAGSystem;                     // Global RAG system instance

// --------------------------------------------
// Event Chatter: Event Type Strings
// These control the event type string sent to eventChatter for world event prompts.
// Values are loaded from conf (see mod_ollama_chat.conf.dist)
// --------------------------------------------
extern std::string g_EventTypeDefeated;           // "defeated"
extern std::string g_EventTypeDefeatedPlayer;     // "defeated player"
extern std::string g_EventTypePetDefeated;        // "pet defeated"
extern std::string g_EventTypeGotItem;            // "got item"
extern std::string g_EventTypeDied;               // "died"
extern std::string g_EventTypeCompletedQuest;     // "completed quest"
extern std::string g_EventTypeLearnedSpell;       // "learned spell"
extern std::string g_EventTypeRequestedDuel;      // "requested to duel"
extern std::string g_EventTypeStartedDueling;     // "started dueling"
extern std::string g_EventTypeWonDuel;            // "won duel against"
extern std::string g_EventTypeLeveledUp;          // "leveled up"
extern std::string g_EventTypeAchievement;        // "earned achievement"
extern std::string g_EventTypeUsedObject;         // "used object"

// Event Cooldown
extern uint32_t g_EventCooldownTime;

// --------------------------------------------
// Channel Disable Settings
// --------------------------------------------
extern bool g_DisableForCustomChannels;
extern bool g_DisableForSayYell;
extern bool g_DisableForGuild;
extern bool g_DisableForParty;

// Which numbered channels ambient chatter may use.
extern bool g_ChatterUseGeneralChannel;
extern bool g_ChatterUseTradeChannel;
extern bool g_ChatterUseLfgChannel;
extern bool g_ChatterUseGuildRecruitmentChannel;

// --------------------------------------------
// Typing Simulation Settings
// --------------------------------------------
extern bool g_EnableTypingSimulation;
extern uint32_t g_TypingSimulationBaseDelay;      // Base delay in milliseconds
extern uint32_t g_TypingSimulationDelayPerChar;   // Delay per character in milliseconds
extern uint32_t g_TypingSimulationMaxDelay;       // Ceiling, so a long reply is not lost

// --------------------------------------------
// Loader Functions
// --------------------------------------------
void LoadOllamaChatConfig();
void LoadBotPersonalityList();
void LoadBotConversationHistoryFromDB();
void LoadPersonalityTemplatesFromDB();

// --------------------------------------------
// Declaration of the configuration WorldScript.
// --------------------------------------------
class OllamaChatConfigWorldScript : public WorldScript
{
public:
    OllamaChatConfigWorldScript();
    void OnStartup() override;
    void OnShutdown() override;
};

#endif // MOD_OLLAMA_CHAT_CONFIG_H
