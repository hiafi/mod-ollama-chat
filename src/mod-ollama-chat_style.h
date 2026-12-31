#ifndef MOD_OLLAMA_CHAT_STYLE_H
#define MOD_OLLAMA_CHAT_STYLE_H

#include <cstdint>
#include <string>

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

#endif // MOD_OLLAMA_CHAT_STYLE_H
