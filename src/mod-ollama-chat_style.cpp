#include "mod-ollama-chat_style.h"

#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_personality.h"

#include "Random.h"

#include <vector>

bool LooksLikeQuestion(std::string const& message)
{
    static std::vector<std::string> const words =
    {
        "how", "where", "what", "whats", "wheres", "who", "whos", "when", "why", "which", "anyone know"
    };

    return message.find('?') != std::string::npos || ContainsKeyword(message, words);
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
