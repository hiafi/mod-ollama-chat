#ifndef MOD_OLLAMA_CHAT_PERSONALITY_H
#define MOD_OLLAMA_CHAT_PERSONALITY_H

#include <unordered_map>
#include <string>
#include <cstdint>
#include <vector>

class Player; // forward declaration

// Returns the personality key (as a string) assigned to the given bot.
// Will randomly assign from the loaded config if not yet set.
std::string GetBotPersonality(Player* bot);

// Given a personality key, returns the prompt addition string from config.
// Falls back to a default if not found.
std::string GetPersonalityPromptAddition(const std::string& type);

// The {bot_personality} text of one prompt. A personality with a style gives the style, plus its interests when `topic`
// (the line being answered, or what the bot is about to talk about) holds one of its keywords, or on `interestChance`
// percent of the calls. A personality without a style gives its whole prompt text, as before.
std::string BuildPersonalityText(const std::string& type, const std::string& topic, uint32_t interestChance);

// True when `text` holds one of `keywords` as a whole word or phrase (any case, optional plural s).
bool ContainsKeyword(const std::string& text, const std::vector<std::string>& keywords);

// Set a bot's personality manually (saves to database)
bool SetBotPersonality(Player* bot, const std::string& personality);

// Get all available personality keys
std::vector<std::string> GetAllPersonalityKeys();

// Check if a personality exists
bool PersonalityExists(const std::string& personality);

// Clear all personality assignments (used when RP personalities are disabled)
void ClearAllBotPersonalities();

#endif // MOD_OLLAMA_CHAT_PERSONALITY_H
