#include "mod-ollama-chat_personality.h"
#include "Player.h"
#include "PlayerbotMgr.h"
#include "Log.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat-utilities.h"
#include "DatabaseEnv.h"
#include <cctype>
#include <vector>

// Draw from the randomly assignable personalities by weight. "" when every weight is 0.
static std::string PickWeightedPersonality()
{
    auto weightOf = [](std::string const& key) -> uint32
    {
        auto it = g_PersonalityTraits.find(key);
        return it == g_PersonalityTraits.end() ? 100 : it->second.weight;
    };

    uint32 total = 0;
    for (std::string const& key : g_PersonalityKeysRandomOnly)
        total += weightOf(key);

    if (!total)
        return "";

    uint32 roll = urand(1, total);
    for (std::string const& key : g_PersonalityKeysRandomOnly)
    {
        uint32 const weight = weightOf(key);
        if (roll <= weight)
            return key;
        roll -= weight;
    }
    return "";
}

// Internal personality map
std::string GetBotPersonality(Player* bot)
{
    uint64_t botGuid = bot->GetGUID().GetRawValue();

    // If personality already assigned, return it (but only if RP personalities are enabled)
    auto it = g_BotPersonalityList.find(botGuid);
    if (it != g_BotPersonalityList.end())
    {
        // If RP personalities are disabled, reset to default
        if (!g_EnableRPPersonalities)
        {
            g_BotPersonalityList[botGuid] = "default";
            return "default";
        }
        if(g_DebugEnabled)
        {
            LOG_INFO("module.ollamachat", "[Ollama Chat] Using existing personality '{}' for bot {}", it->second, bot->GetName());
        }
        return it->second;
    }

    // RP personalities disabled or config not loaded
    if (!g_EnableRPPersonalities || g_PersonalityKeysRandomOnly.empty())
    {
        g_BotPersonalityList[botGuid] = "default";
        return "default";
    }

    // Try to load from database if you have persistence
    if (g_BotPersonalityList.find(botGuid) != g_BotPersonalityList.end())
    {
        // DB stores string keys now
        std::string dbPersonality = g_BotPersonalityList[botGuid];

        if (dbPersonality.empty())
        {
            dbPersonality = "default";
        }

        g_BotPersonalityList[botGuid] = dbPersonality;

        if(g_DebugEnabled)
        {
            LOG_INFO("module.ollamachat", "[Ollama Chat] Using database personality '{}' for bot {}", dbPersonality, bot->GetName());
        }
        return dbPersonality;
    }

    // Otherwise, assign randomly from config (only from non-manual personalities)
    std::string chosenPersonality = PickWeightedPersonality();
    if (chosenPersonality.empty())
        chosenPersonality = "default";
    g_BotPersonalityList[botGuid] = chosenPersonality;

    // Save to database if schema supports string (recommend TEXT or VARCHAR column for personality)
    QueryResult tableExists = CharacterDatabase.Query(
        "SELECT * FROM information_schema.tables WHERE table_schema = DATABASE() AND table_name = 'mod_ollama_chat_personality' LIMIT 1;");
    if (!tableExists)
    {
        LOG_INFO("module.ollamachat", "[Ollama Chat] Please source the required database table first");
    }
    else
    {
        // REPLACE: a row from before the weights may still be there (see LoadBotPersonalityList).
        if (g_PersonalityHasRollColumns)
            CharacterDatabase.Execute("REPLACE INTO mod_ollama_chat_personality (guid, personality, `weighted`) "
                                      "VALUES ({}, '{}', 1)", botGuid, chosenPersonality);
        else
            CharacterDatabase.Execute("INSERT INTO mod_ollama_chat_personality (guid, personality) VALUES ({}, '{}')",
                                      botGuid, chosenPersonality);
    }

    if(g_DebugEnabled)
    {
        LOG_INFO("module.ollamachat", "[Ollama Chat] Assigned new personality '{}' to bot {}", chosenPersonality, bot->GetName());
    }
    return chosenPersonality;
}


std::string GetPersonalityPromptAddition(const std::string& personality)
{
    auto it = g_PersonalityPrompts.find(personality);
    if (it != g_PersonalityPrompts.end())
        return it->second;
    return g_DefaultPersonalityPrompt;
}

bool ContainsKeyword(const std::string& text, const std::vector<std::string>& keywords)
{
    auto lower = [](std::string v)
    {
        for (char& c : v)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return v;
    };
    auto isWord = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };

    std::string const hay = lower(text);
    for (std::string const& keyword : keywords)
    {
        std::string const needle = lower(keyword);
        if (needle.empty())
            continue;

        for (size_t pos = hay.find(needle); pos != std::string::npos; pos = hay.find(needle, pos + 1))
        {
            size_t end = pos + needle.size();
            if (end < hay.size() && hay[end] == 's')
                ++end;
            if ((pos == 0 || !isWord(hay[pos - 1])) && (end >= hay.size() || !isWord(hay[end])))
                return true;
        }
    }
    return false;
}

std::string BuildPersonalityText(const std::string& type, const std::string& topic, uint32_t interestChance)
{
    auto it = g_PersonalityTraits.find(type);
    if (it == g_PersonalityTraits.end() || it->second.style.empty())
        return GetPersonalityPromptAddition(type);

    OllamaPersonalityTraits const& traits = it->second;
    std::string text = traits.style;
    if (!traits.interests.empty() && !g_PersonalityInterestTemplate.empty() &&
        (ContainsKeyword(topic, traits.keywords) || urand(1, 100) <= interestChance))
        text += SafeFormat(g_PersonalityInterestTemplate, fmt::arg("interests", traits.interests));

    return text;
}

bool SetBotPersonality(Player* bot, const std::string& personality)
{
    if (!bot)
        return false;
    
    uint64_t botGuid = bot->GetGUID().GetRawValue();
    
    // Check if personality exists
    if (g_PersonalityPrompts.find(personality) == g_PersonalityPrompts.end() && personality != "default")
    {
        return false;
    }
    
    // Update in memory
    g_BotPersonalityList[botGuid] = personality;
    
    // Update in database
    // Marked as set by hand where the table can say so, so a later re-roll of the random ones can leave it alone.
    if (g_PersonalityHasRollColumns)
        CharacterDatabase.Execute("REPLACE INTO mod_ollama_chat_personality (guid, personality, `manual`) "
                                  "VALUES ({}, '{}', 1)", botGuid, personality);
    else
        CharacterDatabase.Execute("REPLACE INTO mod_ollama_chat_personality (guid, personality) VALUES ({}, '{}')",
                                  botGuid, personality);
    
    if(g_DebugEnabled)
    {
        LOG_INFO("module.ollamachat", "[Ollama Chat] Set personality '{}' for bot {}", personality, bot->GetName());
    }
    
    return true;
}

std::vector<std::string> GetAllPersonalityKeys()
{
    return g_PersonalityKeys;
}

bool PersonalityExists(const std::string& personality)
{
    if (personality == "default")
        return true;
    return g_PersonalityPrompts.find(personality) != g_PersonalityPrompts.end();
}

void ClearAllBotPersonalities()
{
    g_BotPersonalityList.clear();
    if(g_DebugEnabled)
    {
        LOG_INFO("module.ollamachat", "[Ollama Chat] Cleared all bot personality assignments due to RP personalities being disabled");
    }
}
