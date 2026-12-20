#include "mod-ollama-chat_actions.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_governor.h"
#include "mod-ollama-chat-utilities.h"
#include "mod-ollama-chat_world.h"

#include "Bag.h"
#include "Group.h"
#include "Item.h"
#include "Log.h"
#include "ObjectAccessor.h"
#include "ObjectMgr.h"
#include "Opcodes.h"
#include "Player.h"
#include "PlayerbotAI.h"
#include "PlayerbotMgr.h"
#include "Spell.h"
#include "SpellAuras.h"
#include "SpellHistory.h"
#include "SpellInfo.h"
#include "SpellMgr.h"
#include "TradeData.h"
#include "WorldPacket.h"
#include "WorldSession.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <deque>
#include <fmt/core.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Everything in this file runs on the world thread (the module's WorldScript tick, chat delivery, the GM command and
// CMSG_BEGIN_TRADE, which is PROCESS_THREADUNSAFE), except the two tag helpers marked worker-safe. The containers
// below are therefore not locked.

namespace
{
    using Clock = std::chrono::steady_clock;

    enum class Verb : uint8_t { Water, Food, Healthstone, Soulstone, Buff, None };

    constexpr std::array<Verb, 5> AllVerbs = { Verb::Water, Verb::Food, Verb::Healthstone, Verb::Soulstone,
                                               Verb::Buff };

    // How a verb is carried out.
    enum class Kind : uint8_t
    {
        TradeItem,      // make the item if needed, then hand it over in a trade window
        UseItemOnAsker, // make the item if needed, then use it on the asker (soulstone)
        CastOnAsker     // cast a spell on the asker (buff)
    };

    char const* VerbName(Verb verb)
    {
        switch (verb)
        {
            case Verb::Water:       return "water";
            case Verb::Food:        return "food";
            case Verb::Healthstone: return "healthstone";
            case Verb::Soulstone:   return "soulstone";
            case Verb::Buff:        return "buff";
            default:                return "";
        }
    }

    Verb ParseVerb(std::string const& name)
    {
        for (Verb verb : AllVerbs)
            if (name == VerbName(verb))
                return verb;

        return Verb::None;
    }

    Kind KindOf(Verb verb)
    {
        switch (verb)
        {
            case Verb::Soulstone: return Kind::UseItemOnAsker;
            case Verb::Buff:      return Kind::CastOnAsker;
            default:              return Kind::TradeItem;
        }
    }

    // The spells that make a verb's item, by their English name, preferred first. Conjure Refreshment makes one item
    // that is both food and drink; it is listed first because it is the better spell wherever a bot knows both.
    std::vector<std::string> CreateSpellNames(Verb verb)
    {
        switch (verb)
        {
            case Verb::Water:       return { "Conjure Refreshment", "Conjure Water" };
            case Verb::Food:        return { "Conjure Refreshment", "Conjure Food" };
            case Verb::Healthstone: return { "Create Healthstone" };
            case Verb::Soulstone:   return { "Create Soulstone" };
            default:                return {};
        }
    }

    // Create Healthstone picks its item in a spell script (by rank and talent), so the item is not in the spell data:
    // a conjured item with this word in its name counts as one.
    char const* ItemKeyword(Verb verb)
    {
        switch (verb)
        {
            case Verb::Healthstone: return "Healthstone";
            case Verb::Soulstone:   return "Soulstone";
            default:                return nullptr;
        }
    }

    std::string const& VerbText(Verb verb)
    {
        switch (verb)
        {
            case Verb::Water:       return g_ActionsTextWater;
            case Verb::Food:        return g_ActionsTextFood;
            case Verb::Healthstone: return g_ActionsTextHealthstone;
            case Verb::Soulstone:   return g_ActionsTextSoulstone;
            default:                return g_ActionsTextBuff;
        }
    }

    // --- spell and item tables (built once per config load) -----------------

    struct SpellTable
    {
        bool built = false;

        // Per create verb (Water..Soulstone): the matching spells, best first, and the items they create.
        std::array<std::vector<uint32>, 4> create;
        std::array<std::unordered_set<uint32>, 4> items;

        // The use spells of the soulstone items, and their names: any aura of that name means "already soulstoned",
        // whichever rank of stone cast it.
        std::vector<uint32> soulstoneUseSpells;
        std::unordered_set<std::string> soulstoneAuraNames;

        // One entry per OllamaChat.Actions.BuffSpells name, in config order: its ranks, best first.
        std::vector<std::vector<uint32>> buffs;
    };

    SpellTable g_table;

    std::size_t VerbIndex(Verb verb) { return static_cast<std::size_t>(verb); }

    bool IsSpace(char c)
    {
        return std::isspace(static_cast<unsigned char>(c)) != 0;
    }

    std::string TrimSpaces(std::string const& s)
    {
        std::size_t begin = 0;
        std::size_t end = s.size();
        while (begin < end && IsSpace(s[begin]))
            ++begin;

        while (end > begin && IsSpace(s[end - 1]))
            --end;

        return s.substr(begin, end - begin);
    }

    // Higher learn level first, then the higher id, so the best rank a bot knows is the first one it has.
    void SortRanks(std::vector<uint32>& ids)
    {
        std::sort(ids.begin(), ids.end(), [](uint32 a, uint32 b)
        {
            SpellInfo const* x = sSpellMgr->GetSpellInfo(a);
            SpellInfo const* y = sSpellMgr->GetSpellInfo(b);
            if (x->SpellLevel != y->SpellLevel)
                return x->SpellLevel > y->SpellLevel;

            return a > b;
        });
    }

    uint32 ItemUseSpell(ItemTemplate const* proto)
    {
        for (auto const& spell : proto->Spells)
            if (spell.SpellId > 0 && spell.SpellTrigger == ITEM_SPELLTRIGGER_ON_USE)
                return uint32(spell.SpellId);

        return 0;
    }

    void BuildTable()
    {
        g_table = SpellTable{};

        std::unordered_map<std::string, std::size_t> buffIndex;
        for (std::string name : SplitString(g_ActionsBuffSpells, ','))
        {
            name = TrimSpaces(name);
            if (!name.empty() && buffIndex.emplace(name, g_table.buffs.size()).second)
                g_table.buffs.emplace_back();
        }

        // Spell names are matched in their DBC locale (English on this module's target realms), the way playerbots
        // resolves its own spell names. Preference among several names goes before rank.
        std::array<std::vector<std::string>, 4> names;
        std::array<std::vector<std::vector<uint32>>, 4> byName;
        for (Verb verb : { Verb::Water, Verb::Food, Verb::Healthstone, Verb::Soulstone })
        {
            names[VerbIndex(verb)] = CreateSpellNames(verb);
            byName[VerbIndex(verb)].resize(names[VerbIndex(verb)].size());
        }

        for (uint32 id = 1; id < sSpellMgr->GetSpellInfoStoreSize(); ++id)
        {
            SpellInfo const* info = sSpellMgr->GetSpellInfo(id);
            if (!info || info->IsPassive() || !info->SpellName[0] || !*info->SpellName[0])
                continue;

            std::string const name = info->SpellName[0];

            for (std::size_t v = 0; v < names.size(); ++v)
            {
                auto const match = std::find(names[v].begin(), names[v].end(), name);
                if (match == names[v].end())
                    continue;

                byName[v][std::distance(names[v].begin(), match)].push_back(id);
                for (SpellEffectInfo const& effect : info->Effects)
                    if (effect.Effect == SPELL_EFFECT_CREATE_ITEM && effect.ItemType)
                        g_table.items[v].insert(effect.ItemType);
            }

            auto const buff = buffIndex.find(name);
            if (buff != buffIndex.end())
                g_table.buffs[buff->second].push_back(id);
        }

        for (std::size_t v = 0; v < byName.size(); ++v)
        {
            for (std::vector<uint32>& ranks : byName[v])
            {
                SortRanks(ranks);
                g_table.create[v].insert(g_table.create[v].end(), ranks.begin(), ranks.end());
            }
        }

        for (std::vector<uint32>& ranks : g_table.buffs)
            SortRanks(ranks);

        for (uint32 itemId : g_table.items[VerbIndex(Verb::Soulstone)])
        {
            ItemTemplate const* proto = sObjectMgr->GetItemTemplate(itemId);
            if (!proto)
                continue;

            uint32 const useSpell = ItemUseSpell(proto);
            SpellInfo const* info = sSpellMgr->GetSpellInfo(useSpell);
            if (!info || !info->SpellName[0])
                continue;

            g_table.soulstoneUseSpells.push_back(useSpell);
            g_table.soulstoneAuraNames.insert(info->SpellName[0]);
        }

        g_table.built = true;

        LOG_INFO("module.ollamachat", "[Ollama Chat] Actions: {} water, {} food, {} healthstone, {} soulstone spells, "
                 "{} of {} buff names found.",
                 g_table.create[0].size(), g_table.create[1].size(), g_table.create[2].size(),
                 g_table.create[3].size(),
                 std::count_if(g_table.buffs.begin(), g_table.buffs.end(),
                               [](std::vector<uint32> const& ranks) { return !ranks.empty(); }),
                 g_table.buffs.size());
    }

    void EnsureTable()
    {
        if (!g_table.built)
            BuildTable();
    }

    // --- checks --------------------------------------------------------------

    uint32 BestKnownSpell(Player* bot, std::vector<uint32> const& ranks)
    {
        for (uint32 id : ranks)
            if (bot->HasSpell(id))
                return id;

        return 0;
    }

    // Off cooldown, affordable, and every reagent in the bags. Reworked classes dropped reagents such as the Soul
    // Shard, so the reagents come from the spell data instead of a list.
    bool CanCastNow(Player* bot, SpellInfo const* info)
    {
        if (bot->GetSpellHistory()->HasCooldown(info->Id))
            return false;

        if (info->PowerType < MAX_POWERS)
        {
            int32 const cost = info->CalcPowerCost(bot, info->GetSchoolMask());
            if (cost > 0 && int32(bot->GetPower(Powers(info->PowerType))) < cost)
                return false;
        }

        for (uint8 i = 0; i < MAX_SPELL_REAGENTS; ++i)
            if (info->Reagent[i] > 0 && !bot->HasItemCount(uint32(info->Reagent[i]), info->ReagentCount[i]))
                return false;

        return true;
    }

    bool InSpellRange(Player* bot, Player* target, SpellInfo const* info)
    {
        return bot->IsWithinDistInMap(target, info->GetMaxRange(true, bot)) && bot->IsWithinLOSInMap(target);
    }

    float TradeRange()
    {
        return std::min(g_ActionsTradeRange, TRADE_DISTANCE);
    }

    template <typename Pred>
    Item* FindBagItem(Player* player, Pred pred)
    {
        for (uint8 slot = INVENTORY_SLOT_ITEM_START; slot < INVENTORY_SLOT_ITEM_END; ++slot)
            if (Item* item = player->GetItemByPos(INVENTORY_SLOT_BAG_0, slot))
                if (pred(item))
                    return item;

        for (uint8 bagSlot = INVENTORY_SLOT_BAG_START; bagSlot < INVENTORY_SLOT_BAG_END; ++bagSlot)
            if (Bag* bag = player->GetBagByPos(bagSlot))
                for (uint32 slot = 0; slot < bag->GetBagSize(); ++slot)
                    if (Item* item = bag->GetItemByPos(uint8(slot)))
                        if (pred(item))
                            return item;

        return nullptr;
    }

    // The verb's item in the bot's bags, ready to hand over or use.
    Item* FindVerbItem(Player* bot, Verb verb)
    {
        auto const& items = g_table.items[VerbIndex(verb)];
        char const* keyword = ItemKeyword(verb);

        return FindBagItem(bot, [&](Item* item)
        {
            if (item->IsInTrade())
                return false;

            ItemTemplate const* proto = item->GetTemplate();
            bool const match = items.count(proto->ItemId) ||
                               (keyword && proto->HasFlag(ITEM_FLAG_CONJURED) &&
                                proto->Name1.find(keyword) != std::string::npos);
            if (!match)
                return false;

            if (KindOf(verb) == Kind::TradeItem)
                return item->CanBeTraded(false, true);

            return bot->CanUseItem(item) == EQUIP_ERR_OK;
        });
    }

    bool HasSoulstone(Player* player)
    {
        for (auto const& [spellId, app] : player->GetAppliedAuras())
        {
            SpellInfo const* info = app->GetBase()->GetSpellInfo();
            if (info->SpellName[0] && g_table.soulstoneAuraNames.count(info->SpellName[0]))
                return true;
        }

        return false;
    }

    // The asker already has this buff, a rank of it, or one it would not stack with (Arcane Brilliance against
    // Arcane Intellect, another blessing from the same paladin, ...).
    bool HasBuffLike(Player* bot, Player* asker, SpellInfo const* info)
    {
        for (auto const& [spellId, app] : asker->GetAppliedAuras())
        {
            Aura const* aura = app->GetBase();
            SpellInfo const* other = aura->GetSpellInfo();
            if (other->IsRankOf(info))
                return true;

            switch (sSpellMgr->CheckSpellGroupStackRules(info, other))
            {
                case SPELL_GROUP_STACK_RULE_EXCLUSIVE:
                case SPELL_GROUP_STACK_RULE_EXCLUSIVE_SAME_EFFECT:
                case SPELL_GROUP_STACK_RULE_EXCLUSIVE_HIGHEST:
                    return true;
                case SPELL_GROUP_STACK_RULE_EXCLUSIVE_FROM_SAME_CASTER:
                    if (aura->GetCasterGUID() == bot->GetGUID())
                        return true;
                    break;
                default:
                    break;
            }

            if (aura->GetCasterGUID() == bot->GetGUID() && info->IsAuraExclusiveBySpecificPerCasterWith(other))
                return true;
        }

        return false;
    }

    // Intellect, spirit and mana regeneration do nothing for a warrior or a rogue.
    bool OnlyHelpsManaUsers(SpellInfo const* info)
    {
        for (SpellEffectInfo const& effect : info->Effects)
        {
            if (effect.Effect != SPELL_EFFECT_APPLY_AURA)
                continue;

            switch (effect.ApplyAuraName)
            {
                case SPELL_AURA_MOD_POWER_REGEN:
                case SPELL_AURA_MOD_POWER_REGEN_PERCENT:
                    if (effect.MiscValue == POWER_MANA)
                        return true;
                    break;
                case SPELL_AURA_MOD_STAT:
                    if (effect.MiscValue == STAT_INTELLECT || effect.MiscValue == STAT_SPIRIT)
                        return true;
                    break;
                default:
                    break;
            }
        }

        return false;
    }

    // The first configured buff this bot knows, can cast now, and the asker lacks and would use.
    uint32 PickBuff(Player* bot, Player* asker)
    {
        for (std::vector<uint32> const& ranks : g_table.buffs)
        {
            uint32 const spellId = BestKnownSpell(bot, ranks);
            if (!spellId)
                continue;

            SpellInfo const* info = sSpellMgr->GetSpellInfo(spellId);
            if (!CanCastNow(bot, info) || !InSpellRange(bot, asker, info))
                continue;

            if (OnlyHelpsManaUsers(info) && PlayerbotAI::BotPowerType(asker) != POWER_MANA)
                continue;

            if (HasBuffLike(bot, asker, info))
                continue;

            return spellId;
        }

        return 0;
    }

    // What the action will start from: a spell to cast (the item's create spell, or the buff), or an item it already
    // holds.
    struct Plan
    {
        uint32     spellId = 0;
        ObjectGuid itemGuid;
    };

    // Who may command whom: a real player and a bot of the same group, both alive and in the world, the bot out of
    // combat. nullptr when they may.
    char const* CheckPair(Player* bot, Player* asker)
    {
        if (!bot || !asker || bot == asker)
            return "no bot or no asker";

        if (!bot->IsInWorld() || !asker->IsInWorld())
            return "not in the world";

        if (!OllamaIsRealPlayer(asker))
            return "the asker is a bot";

        if (!PlayerbotsMgr::instance().GetPlayerbotAI(bot))
            return "not a bot";

        if (!bot->GetGroup() || bot->GetGroup() != asker->GetGroup())
            return "not in the same group";

        if (bot->GetMap() != asker->GetMap())
            return "not on the same map";

        if (!bot->IsAlive() || !asker->IsAlive())
            return "someone is dead";

        if (bot->IsInCombat())
            return "the bot is in combat";

        return nullptr;
    }

    // Why the bot cannot do `verb` for `asker` right now, or nullptr; fills `plan` when it can. Used for the prompt
    // menu, for the check at delivery and again when the action starts.
    char const* CheckVerb(Player* bot, Player* asker, Verb verb, Plan& plan)
    {
        if (!Governor_ActionReady(bot->GetGUID(), asker->GetGUID(), VerbName(verb), g_ActionsCooldownSeconds))
            return "on cooldown";

        switch (KindOf(verb))
        {
            case Kind::TradeItem:
            {
                if (!bot->IsWithinDistInMap(asker, TradeRange()))
                    return "too far away to trade";

                if (Item* item = FindVerbItem(bot, verb))
                {
                    plan.itemGuid = item->GetGUID();
                    return nullptr;
                }

                plan.spellId = BestKnownSpell(bot, g_table.create[VerbIndex(verb)]);
                if (!plan.spellId)
                    return "knows no spell for it and holds none";

                if (!CanCastNow(bot, sSpellMgr->GetSpellInfo(plan.spellId)))
                    return "cannot cast it now";

                return nullptr;
            }
            case Kind::UseItemOnAsker:
            {
                if (HasSoulstone(asker))
                    return "the asker already has one";

                if (g_table.soulstoneUseSpells.empty())
                    return "no soulstone spell in the data";

                // The stones' use spells share one cooldown category and one range.
                SpellInfo const* use = sSpellMgr->GetSpellInfo(g_table.soulstoneUseSpells.front());
                if (bot->GetSpellHistory()->HasCooldown(use->Id))
                    return "the stone is on cooldown";

                if (!InSpellRange(bot, asker, use))
                    return "out of range";

                if (Item* item = FindVerbItem(bot, verb))
                {
                    plan.itemGuid = item->GetGUID();
                    return nullptr;
                }

                plan.spellId = BestKnownSpell(bot, g_table.create[VerbIndex(verb)]);
                if (!plan.spellId)
                    return "knows no spell for it and holds none";

                if (!CanCastNow(bot, sSpellMgr->GetSpellInfo(plan.spellId)))
                    return "cannot cast it now";

                return nullptr;
            }
            case Kind::CastOnAsker:
            default:
                plan.spellId = PickBuff(bot, asker);
                return plan.spellId ? nullptr : "no buff to give";
        }
    }

    // --- the queue -------------------------------------------------------------

    enum class Step : uint8_t
    {
        Start,          // re-check, start the cooldown, pick the first step
        Cast,           // cast the create spell or the buff
        CastWait,       // wait for that cast to land
        OpenTrade,      // ask the asker to trade
        AwaitBegin,     // wait for them to accept the request (their window opens)
        PutItem,        // put the item in and accept on the bot's side
        AwaitComplete,  // wait for the player to accept
        UseItem,        // use the stone on the asker
        UseWait         // wait for it to land
    };

    struct PendingAction
    {
        uint32      id = 0;
        Verb        verb = Verb::None;
        ObjectGuid  bot;            // the bot that acts; this entry is in its queue
        ObjectGuid  asker;
        // Other bots taking part (a ritual, stage L2). They count as busy while the action runs. Empty for now.
        std::vector<ObjectGuid> helpers;
        std::string arg;            // the tag's argument ([do:<verb> <name>]); no L1 verb reads it

        Step              step = Step::Start;
        Clock::time_point stepDeadline;
        Clock::time_point waitUntil;   // earliest moment a wait step judges the result
        Clock::time_point deadline;    // the whole action

        uint32     spellId = 0;
        ObjectGuid itemGuid;
        uint8      attempts = 0;
    };

    constexpr std::size_t kMaxQueuedPerBot = 3;
    constexpr uint8       kMaxCastAttempts = 2;
    constexpr uint32      kHoldMs = 600;        // extra AI pause around a cast

    std::unordered_map<uint64, std::deque<PendingAction>> g_queues;   // bot guid -> its actions, front = running
    std::unordered_set<uint64> g_tradeOpened;                          // askers who accepted a bot's trade request
    uint32 g_nextActionId = 1;
    OllamaActionStats g_stats;

    bool IsBotBusy(ObjectGuid guid)
    {
        auto const own = g_queues.find(guid.GetRawValue());
        if (own != g_queues.end() && !own->second.empty())
            return true;

        for (auto const& [botRaw, queue] : g_queues)
            if (!queue.empty())
                for (ObjectGuid const& helper : queue.front().helpers)
                    if (helper == guid)
                        return true;

        return false;
    }

    void Go(PendingAction& a, Step step, Clock::time_point now, std::chrono::milliseconds limit)
    {
        a.step = step;
        a.stepDeadline = now + limit;
        a.waitUntil = now;
    }

    void Hold(PlayerbotAI* ai, uint32 ms)
    {
        // The bot's own strategies do nothing until this runs out (combat cuts it short unless the bot is casting),
        // so they do not walk it off mid-cast or cast something else over it.
        ai->SetNextCheckDelay(ms);
    }

    void CancelTradeWith(Player* bot, ObjectGuid asker)
    {
        if (!bot || !bot->GetTrader() || bot->GetTrader()->GetGUID() != asker)
            return;

        WorldPacket packet(CMSG_CANCEL_TRADE, 0);
        bot->GetSession()->HandleCancelTradeOpcode(packet);
    }

    bool Finish(PendingAction& a, Player* bot, bool ok, std::string const& why)
    {
        g_tradeOpened.erase(a.asker.GetRawValue());

        if (ok)
        {
            ++g_stats.done;
            LOG_DEBUG("module.ollamachat", "[Ollama Chat] Action {} ({}) done for {}.", a.id, VerbName(a.verb),
                      a.asker.ToString());
            return true;
        }

        CancelTradeWith(bot, a.asker);
        ++g_stats.failed;
        g_stats.lastFailure = fmt::format("{} {}: {}", bot ? bot->GetName() : a.bot.ToString(), VerbName(a.verb), why);
        LOG_DEBUG("module.ollamachat", "[Ollama Chat] Action {} ({}) failed: {}", a.id, VerbName(a.verb), why);
        return true;
    }

    // Starts a cast for a cast step; false to wait for the next tick, true when the cast went out or failed for good
    // (`failure` then says why).
    bool TryCast(PendingAction& a, Player* bot, Player* asker, PlayerbotAI* ai, Clock::time_point now,
                 char const*& failure)
    {
        failure = nullptr;

        if (bot->IsNonMeleeSpellCast(false))
            return false;

        if (bot->isMoving())
        {
            bot->StopMoving();
            Hold(ai, kHoldMs * 2);
            return false;
        }

        SpellInfo const* info = sSpellMgr->GetSpellInfo(a.spellId);
        if (!info)
        {
            failure = "the spell is gone";
            return true;
        }

        Unit* target = KindOf(a.verb) == Kind::CastOnAsker ? static_cast<Unit*>(asker) : static_cast<Unit*>(bot);
        if (target == asker && !InSpellRange(bot, asker, info))
        {
            failure = "out of range";
            return true;
        }

        if (!bot->IsStandState())
            bot->SetStandState(UNIT_STAND_STATE_STAND);

        if (bot->CastSpell(target, a.spellId, TRIGGERED_NONE) != SPELL_CAST_OK)
        {
            if (++a.attempts >= kMaxCastAttempts)
                failure = "the cast failed";
            else
                a.waitUntil = now + std::chrono::seconds(1);

            return failure != nullptr;
        }

        uint32 const castMs = info->CalcCastTime(bot);
        Hold(ai, castMs + kHoldMs);
        Go(a, Step::CastWait, now, std::chrono::milliseconds(castMs + 5000));
        a.waitUntil = now + std::chrono::milliseconds(castMs + 400);
        return true;
    }

    // One step of one action. True when it is finished, either way.
    bool Advance(PendingAction& a, Clock::time_point now)
    {
        Player* bot = ObjectAccessor::FindPlayer(a.bot);
        Player* asker = ObjectAccessor::FindPlayer(a.asker);
        auto fail = [&](std::string const& why) { return Finish(a, bot, false, why); };

        if (char const* why = CheckPair(bot, asker))
            return fail(why);

        if (now > a.deadline)
            return fail("took too long");

        if (now < a.waitUntil)
            return false;

        PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(bot);

        switch (a.step)
        {
            case Step::Start:
            {
                Plan plan;
                if (char const* why = CheckVerb(bot, asker, a.verb, plan))
                    return fail(why);

                Governor_NoteAction(a.bot, a.asker, VerbName(a.verb));
                ++g_stats.started;
                a.spellId = plan.spellId;
                a.itemGuid = plan.itemGuid;

                Step next = Step::Cast;
                if (!a.itemGuid.IsEmpty())
                    next = KindOf(a.verb) == Kind::TradeItem ? Step::OpenTrade : Step::UseItem;

                Go(a, next, now, Seconds(10));
                return false;
            }

            case Step::Cast:
            {
                if (now > a.stepDeadline)
                    return fail("could not start the cast");

                char const* failure = nullptr;
                if (TryCast(a, bot, asker, ai, now, failure) && failure)
                    return fail(failure);

                return false;
            }

            case Step::CastWait:
            {
                if (bot->IsNonMeleeSpellCast(false))
                    return now > a.stepDeadline ? fail("the cast never finished") : false;

                if (KindOf(a.verb) == Kind::CastOnAsker)
                    return asker->HasAura(a.spellId, bot->GetGUID()) ? Finish(a, bot, true, "")
                                                                      : fail("the buff did not land");

                if (Item* item = FindVerbItem(bot, a.verb))
                {
                    a.itemGuid = item->GetGUID();
                    Go(a, KindOf(a.verb) == Kind::TradeItem ? Step::OpenTrade : Step::UseItem, now, Seconds(10));
                    return false;
                }

                // Interrupted (the bot was pushed or moved): one more try.
                if (++a.attempts >= kMaxCastAttempts)
                    return fail("the item was not made");

                Go(a, Step::Cast, now, Seconds(10));
                return false;
            }

            case Step::OpenTrade:
            {
                if (now > a.stepDeadline)
                    return fail("could not open a trade");

                if (!bot->IsWithinDistInMap(asker, TradeRange()))
                    return fail("too far away to trade");

                if (bot->GetTradeData() || asker->GetTradeData())
                    return false;   // one of them is still trading with someone; wait

                WorldPacket packet(CMSG_INITIATE_TRADE, 8);
                packet << asker->GetGUID();
                bot->GetSession()->HandleInitiateTradeOpcode(packet);

                if (bot->GetTrader() != asker)
                    return fail("the trade would not open");

                g_tradeOpened.erase(a.asker.GetRawValue());
                Go(a, Step::AwaitBegin, now, Seconds(g_ActionsTradeTimeoutSeconds));
                return false;
            }

            case Step::AwaitBegin:
            {
                if (bot->GetTrader() != asker)
                    return fail("the trade was declined");

                if (g_tradeOpened.erase(a.asker.GetRawValue()))
                {
                    Go(a, Step::PutItem, now, Seconds(10));
                    return false;
                }

                return now > a.stepDeadline ? fail("the trade request was not answered") : false;
            }

            case Step::PutItem:
            {
                if (bot->GetTrader() != asker)
                    return fail("the trade was cancelled");

                Item* item = bot->GetItemByGuid(a.itemGuid);
                if (!item || item->IsInTrade())
                    item = FindVerbItem(bot, a.verb);

                if (!item)
                    return fail("the item is gone");

                WorldPacket setItem(CMSG_SET_TRADE_ITEM, 3);
                setItem << uint8(0) << uint8(item->GetBagSlot()) << uint8(item->GetSlot());
                bot->GetSession()->HandleSetTradeItemOpcode(setItem);

                TradeData* trade = bot->GetTradeData();
                if (!trade || trade->GetItem(TradeSlots(0)) != item)
                    return fail("could not put the item in the trade");

                a.itemGuid = item->GetGUID();

                // The bot accepts its side now; the trade goes through when the player accepts theirs.
                WorldPacket accept(CMSG_ACCEPT_TRADE, 4);
                accept << uint32(0);
                bot->GetSession()->HandleAcceptTradeOpcode(accept);

                // Refused on the spot (the asker stepped out of range, ...); a finished trade has no data left.
                if (bot->GetTradeData() && !bot->GetTradeData()->IsAccepted())
                    return fail("could not accept the trade");

                Go(a, Step::AwaitComplete, now, Seconds(g_ActionsTradeTimeoutSeconds));
                return false;
            }

            case Step::AwaitComplete:
            {
                if (!bot->GetTradeData())
                    return bot->GetItemByGuid(a.itemGuid) ? fail("the trade was cancelled") : Finish(a, bot, true, "");

                if (bot->GetTrader() != asker)
                    return fail("the trade was cancelled");

                return now > a.stepDeadline ? fail("the trade was not accepted in time") : false;
            }

            case Step::UseItem:
            {
                if (now > a.stepDeadline)
                    return fail("could not use the stone");

                if (bot->IsNonMeleeSpellCast(false))
                    return false;

                if (bot->isMoving())
                {
                    bot->StopMoving();
                    Hold(ai, kHoldMs * 2);
                    return false;
                }

                Item* item = bot->GetItemByGuid(a.itemGuid);
                if (!item)
                    item = FindVerbItem(bot, a.verb);

                if (!item)
                    return fail("the stone is gone");

                SpellInfo const* use = sSpellMgr->GetSpellInfo(ItemUseSpell(item->GetTemplate()));
                if (!use)
                    return fail("the stone has no use spell");

                if (!InSpellRange(bot, asker, use))
                    return fail("out of range");

                if (!bot->IsStandState())
                    bot->SetStandState(UNIT_STAND_STATE_STAND);

                SpellCastTargets targets;
                targets.SetUnitTarget(asker);
                bot->CastItemUseSpell(item, targets, 0, 0);

                uint32 const castMs = use->CalcCastTime(bot);
                Hold(ai, castMs + kHoldMs);
                Go(a, Step::UseWait, now, std::chrono::milliseconds(castMs + 5000));
                a.waitUntil = now + std::chrono::milliseconds(castMs + 400);
                return false;
            }

            case Step::UseWait:
            {
                if (bot->IsNonMeleeSpellCast(false))
                    return now > a.stepDeadline ? fail("the cast never finished") : false;

                return HasSoulstone(asker) ? Finish(a, bot, true, "") : fail("the soulstone did not take");
            }
        }

        return fail("unknown step");
    }

    // --- tag parsing (worker-safe: strings only) --------------------------------

    char Lower(char c)
    {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    // A tag longer than this is not a tag; it keeps a stray bracket from eating the rest of a line.
    constexpr std::size_t kMaxTagLength = 48;

    // If a tag opens at `open` ('[' or '(' then optional spaces, "do", optional spaces, ':'), the position just past
    // its end (its closing bracket, or the end of the text for a tag cut off by the length limit) and its inside.
    bool MatchTag(std::string const& text, std::size_t open, std::size_t& end, std::string& inside)
    {
        std::size_t i = open + 1;
        while (i < text.size() && IsSpace(text[i]))
            ++i;

        if (i + 1 >= text.size() || Lower(text[i]) != 'd' || Lower(text[i + 1]) != 'o')
            return false;

        i += 2;
        while (i < text.size() && IsSpace(text[i]))
            ++i;

        if (i >= text.size() || text[i] != ':')
            return false;

        // Closed by the next bracket, if that is a closing one: ']' or ')', whichever the model typed.
        std::size_t const body = i + 1;
        std::size_t const closeAt = text.find_first_of("[]()", body);
        if (closeAt != std::string::npos && (text[closeAt] == ']' || text[closeAt] == ')'))
        {
            if (closeAt - open > kMaxTagLength)
                return false;

            inside = text.substr(body, closeAt - body);
            end = closeAt + 1;
            return true;
        }

        // Never closed: only a tag at the very end of the reply (cut off) is taken.
        if (closeAt == std::string::npos && text.size() - open <= kMaxTagLength)
        {
            inside = text.substr(body);
            end = text.size();
            return true;
        }

        return false;
    }
}

bool OllamaActions_ExtractTag(std::string& text, std::string& verb, std::string& arg)
{
    bool found = false;
    std::string out;
    out.reserve(text.size());

    std::size_t i = 0;
    while (i < text.size())
    {
        std::size_t end = 0;
        std::string inside;
        if ((text[i] == '[' || text[i] == '(') && MatchTag(text, i, end, inside))
        {
            if (!found)
            {
                found = true;
                std::size_t s = 0;
                while (s < inside.size() && IsSpace(inside[s]))
                    ++s;

                std::size_t e = s;
                while (e < inside.size() && !IsSpace(inside[e]))
                    ++e;

                verb.clear();
                for (std::size_t k = s; k < e; ++k)
                    verb += Lower(inside[k]);

                arg = TrimSpaces(inside.substr(e));
            }

            // Keep the words on both sides apart, and close up before punctuation ("sure [do:water]." -> "sure.").
            if (end < text.size() && std::isalnum(static_cast<unsigned char>(text[end])))
            {
                if (!out.empty() && !IsSpace(out.back()))
                    out += ' ';
            }
            else if (end < text.size() && !IsSpace(text[end]))
                while (!out.empty() && IsSpace(out.back()))
                    out.pop_back();

            i = end;
            continue;
        }

        out += text[i];
        ++i;
    }

    if (found)
        text = TrimSpaces(out);

    return found;
}

bool OllamaActions_IsKnownVerb(std::string const& verb)
{
    return ParseVerb(verb) != Verb::None;
}

std::string OllamaActions_BuildPromptSection(Player* bot, Player* asker, ChatChannelSourceLocal source)
{
    if (!g_ActionsEnable || g_ActionsPromptTemplate.empty())
        return "";

    if (source != SRC_PARTY_LOCAL && source != SRC_RAID_LOCAL && source != SRC_WHISPER_LOCAL)
        return "";

    // Checked first: a bot's own say reaches the prompt builder from a map thread (see CLAUDE.md), and its speaker is
    // that bot, so it must leave before touching the queues.
    if (!OllamaIsRealPlayer(asker) || CheckPair(bot, asker))
        return "";

    if (IsBotBusy(bot->GetGUID()))
        return "";

    EnsureTable();

    std::string list;
    for (Verb verb : AllVerbs)
    {
        Plan plan;
        if (CheckVerb(bot, asker, verb, plan))
            continue;

        std::string text = VerbText(verb);
        if (verb == Verb::Buff)
        {
            SpellInfo const* info = sSpellMgr->GetSpellInfo(plan.spellId);
            text = SafeFormat(text, fmt::arg("spell_name", info && info->SpellName[0] ? info->SpellName[0] : ""));
        }

        // An empty description takes the verb off the menu.
        if (text.empty())
            continue;

        if (!list.empty())
            list += "; ";

        list += fmt::format("[do:{}] {}", VerbName(verb), text);
    }

    if (list.empty())
        return "";

    std::string section = SafeFormat(g_ActionsPromptTemplate, fmt::arg("bot_actions", list),
                                     fmt::arg("player_name", asker->GetName()), fmt::arg("bot_name", bot->GetName()));

    // It is appended straight after the rest of the prompt; keep it from running into the last sentence.
    if (!section.empty() && !IsSpace(section.front()))
        section.insert(section.begin(), ' ');

    return section;
}

bool OllamaActions_Request(Player* bot, Player* asker, std::string const& verbName, std::string const& arg,
                           bool fromCommand, std::string& reason)
{
    ++g_stats.requested;

    auto reject = [&](std::string const& why)
    {
        reason = why;
        ++g_stats.rejected;
        LOG_DEBUG("module.ollamachat", "[Ollama Chat] Action '{}' for {} by {} rejected: {}", verbName,
                  asker ? asker->GetName() : "?", bot ? bot->GetName() : "?", why);
        return false;
    };

    if (!fromCommand && !g_ActionsEnable)
        return reject("actions are off");

    Verb const verb = ParseVerb(verbName);
    if (verb == Verb::None)
        return reject("unknown verb");

    if (char const* why = CheckPair(bot, asker))
        return reject(why);

    auto const queued = g_queues.find(bot->GetGUID().GetRawValue());
    std::size_t const waiting = queued != g_queues.end() ? queued->second.size() : 0;
    if (!waiting)
    {
        // Seconds passed since the prompt was built; the bot may be busy with a cast of its own now. Its own queued
        // actions cast too, so this is only asked of an idle bot.
        if (bot->IsNonMeleeSpellCast(false))
            return reject("the bot is casting");

        if (IsBotBusy(bot->GetGUID()))
            return reject("the bot is helping with another action");
    }
    else
    {
        if (waiting >= kMaxQueuedPerBot)
            return reject("too many actions queued");

        for (PendingAction const& other : queued->second)
            if (other.verb == verb && other.asker == asker->GetGUID())
                return reject("already on it");
    }

    EnsureTable();

    Plan plan;
    if (char const* why = CheckVerb(bot, asker, verb, plan))
        return reject(why);

    PendingAction action;
    action.id = g_nextActionId++;
    action.verb = verb;
    action.bot = bot->GetGUID();
    action.asker = asker->GetGUID();
    action.arg = arg;
    action.deadline = Clock::now() + Seconds(60 + 2 * g_ActionsTradeTimeoutSeconds);
    action.stepDeadline = action.deadline;
    g_queues[bot->GetGUID().GetRawValue()].push_back(std::move(action));

    LOG_DEBUG("module.ollamachat", "[Ollama Chat] Action {} ({}) queued: {} for {}.", g_nextActionId - 1, verbName,
              bot->GetName(), asker->GetName());
    return true;
}

void OllamaActions_Update(uint32_t /*diff*/)
{
    if (g_queues.empty())
        return;

    auto const now = Clock::now();
    for (auto it = g_queues.begin(); it != g_queues.end(); )
    {
        std::deque<PendingAction>& queue = it->second;
        if (!queue.empty() && Advance(queue.front(), now))
            queue.pop_front();

        it = queue.empty() ? g_queues.erase(it) : std::next(it);
    }
}

void OllamaActions_InvalidateCache()
{
    g_table.built = false;
}

OllamaActionStats OllamaActions_GetStats()
{
    OllamaActionStats stats = g_stats;
    stats.pending = 0;
    for (auto const& [botRaw, queue] : g_queues)
        stats.pending += static_cast<uint32_t>(queue.size());

    return stats;
}

OllamaActionTradeWatch::OllamaActionTradeWatch() : ServerScript("OllamaActionTradeWatch", { SERVERHOOK_CAN_PACKET_RECEIVE })
{
}

bool OllamaActionTradeWatch::CanPacketReceive(WorldSession* session, WorldPacket const& packet)
{
    // The opcode test comes first: this hook sees every packet, some of them on map threads. CMSG_BEGIN_TRADE itself
    // is handled on the world thread.
    if (packet.GetOpcode() != CMSG_BEGIN_TRADE || g_queues.empty() || !session)
        return true;

    Player* player = session->GetPlayer();
    Player* trader = player ? player->GetTrader() : nullptr;
    if (!trader)
        return true;

    auto const it = g_queues.find(trader->GetGUID().GetRawValue());
    if (it != g_queues.end() && !it->second.empty() && it->second.front().step == Step::AwaitBegin &&
        it->second.front().asker == player->GetGUID())
        g_tradeOpened.insert(player->GetGUID().GetRawValue());

    return true;
}
