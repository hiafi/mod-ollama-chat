#include "mod-ollama-chat_style.h"

#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_personality.h"

#include "Random.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <vector>

bool LooksLikeQuestion(std::string const& message)
{
    static std::vector<std::string> const words =
    {
        "how", "where", "what", "whats", "wheres", "who", "whos", "when", "why", "which", "anyone know"
    };

    return message.find('?') != std::string::npos || ContainsKeyword(message, words);
}

bool IsGreetingLine(std::string const& message, std::vector<std::string> const& greetings,
                    std::vector<std::string> const& fillers, std::vector<std::string> const& names)
{
    // Lowercase, and a repeated letter counts once: "Heyyy" -> "hey", "hello" -> "helo" on both sides.
    auto fold = [](std::string const& in)
    {
        std::string out;
        for (char ch : in)
        {
            char const c = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (out.empty() || out.back() != c)
                out.push_back(c);
        }
        return out;
    };
    auto bare = [](std::string const& in)
    {
        auto isWord = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || (c & 0x80); };
        auto const first = std::find_if(in.begin(), in.end(), isWord);
        auto const last = std::find_if(in.rbegin(), std::make_reverse_iterator(first), isWord).base();
        return std::string(first, last);
    };
    // With its punctuation first, for "o/".
    auto isIn = [&](std::string const& word, std::vector<std::string> const& list)
    {
        return std::any_of(list.begin(), list.end(), [&](std::string const& entry)
        {
            return fold(entry) == word || fold(entry) == bare(word);
        });
    };

    constexpr uint32_t maxWords = 5;
    uint32_t words = 0;
    bool greets = false;
    std::istringstream line(message);
    for (std::string token; line >> token;)
    {
        std::string const word = fold(token);
        bool const greeting = isIn(word, greetings);
        if (!greeting && bare(word).empty())
            continue;           // "!" or ":)"
        if (++words > maxWords || (!greeting && !isIn(word, fillers) && !isIn(word, names)))
            return false;
        greets = greets || greeting;
    }
    return greets;
}

std::string BuildLengthHint(OllamaLengthKind kind, std::string const& message)
{
    if (!g_LengthHintEnable)
        return "";

    OllamaLengthWeights weights = kind == OllamaLengthKind::Opener   ? g_LengthHintOpener
                                : kind == OllamaLengthKind::Reaction ? g_LengthHintReaction
                                                                     : g_LengthHintReply;
    if (!message.empty() && LooksLikeQuestion(message))
        weights.brief = 0;

    uint32_t const total = weights.brief + weights.medium + weights.full;
    if (!total)
        return "";

    uint32_t const roll = urand(1, total);
    std::string const& text = roll <= weights.brief                  ? g_LengthHintShortText
                            : roll <= weights.brief + weights.medium ? g_LengthHintMediumText
                                                                     : g_LengthHintLongText;
    return text.empty() ? "" : " " + text;
}
