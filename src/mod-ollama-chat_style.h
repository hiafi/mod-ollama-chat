#ifndef MOD_OLLAMA_CHAT_STYLE_H
#define MOD_OLLAMA_CHAT_STYLE_H

#include <cstdint>
#include <string>
#include <vector>

// --------------------------------------------------------------------------
// How long a line should be.
//
// Told only "keep it short", a model writes every line at the top of the range: one clause that answers and a second
// one that adds colour. Rolling the length in code, per line, gives the spread real chat has.
//
// World thread only (reads config strings).
// --------------------------------------------------------------------------

enum class OllamaLengthKind : uint8_t
{
    Reply,      // an answer, or an ambient line
    Opener,     // starts a conversation
    Reaction    // rip, gz, that was close
};

// The hint to put at the very end of a prompt, with a leading space. Empty when OllamaChat.LengthHint.Enable is off or
// the kind has no weights. `message` is the line being answered: a question never gets the shortest length.
std::string BuildLengthHint(OllamaLengthKind kind, std::string const& message = std::string());

// A question mark, or a question word (how, where, what, ...) anywhere in the line.
bool LooksLikeQuestion(std::string const& message);

// A line of at most five words that only says hello or ready: at least one of `greetings`, and nothing besides them,
// `fillers` ("all", "guys") and `names`. Case, punctuation and stretched letters ("heyyy") do not matter.
bool IsGreetingLine(std::string const& message, std::vector<std::string> const& greetings,
                    std::vector<std::string> const& fillers, std::vector<std::string> const& names);

#endif // MOD_OLLAMA_CHAT_STYLE_H
