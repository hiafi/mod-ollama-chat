#include "mod-ollama-chat_actions.h"
#include "mod-ollama-chat-utilities.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_governor.h"
#include "mod-ollama-chat_world.h"

#include "Bag.h"
#include "CellImpl.h"
#include "DisableMgr.h"
#include "GameObject.h"
#include "GameTime.h"
#include "GridNotifiers.h"
#include "GridNotifiersImpl.h"
#include "Group.h"
#include "Item.h"
#include "Log.h"
#include "MotionMaster.h"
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
#include "Util.h"
#include "WorldPacket.h"
#include "WorldSession.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <deque>
#include <fmt/core.h>
#include <list>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Everything in this file runs on the world thread (the module's WorldScript tick, chat delivery, the GM command and
// CMSG_BEGIN_TRADE, which is PROCESS_THREADUNSAFE), except the two tag helpers marked worker-safe. The containers
// below are therefore not locked.

namespace
{
    using Clock = std::chrono::steady_clock;
    using Why = OllamaSummonWhy;

    enum class Verb : uint8_t { Water, Food, Healthstone, Soulstone, Buff, Summon, None };

    constexpr std::array<Verb, 6> AllVerbs = { Verb::Water, Verb::Food, Verb::Healthstone, Verb::Soulstone,
                                               Verb::Buff, Verb::Summon };

    // How a verb is carried out.
    enum class Kind : uint8_t
    {
        TradeItem,      // make the item if needed, then hand it over in a trade window
        UseItemOnAsker, // make the item if needed, then use it on the asker (soulstone)
        CastOnAsker,    // cast a spell on the asker (buff)
        Summon          // a meeting stone or Ritual of Summoning, with helper bots, for the member the tag names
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
            case Verb::Summon:      return "summon";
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

    uint32 VerbBit(Verb verb)
    {
        return verb == Verb::None ? 0 : 1u << static_cast<uint32>(verb);
    }

    std::string const& KeywordList(Verb verb)
    {
        switch (verb)
        {
            case Verb::Water:       return g_ActionsKeywordsWater;
            case Verb::Food:        return g_ActionsKeywordsFood;
            case Verb::Healthstone: return g_ActionsKeywordsHealthstone;
            case Verb::Soulstone:   return g_ActionsKeywordsSoulstone;
            case Verb::Summon:      return g_ActionsKeywordsSummon;
            default:                return g_ActionsKeywordsBuff;
        }
    }

    Kind KindOf(Verb verb)
    {
        switch (verb)
        {
            case Verb::Soulstone: return Kind::UseItemOnAsker;
            case Verb::Buff:      return Kind::CastOnAsker;
            case Verb::Summon:    return Kind::Summon;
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
            case Verb::Summon:      return g_ActionsTextSummon;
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

        // The names of the soulstone items' use spells: any aura of that name means "already soulstoned", whichever
        // rank of stone cast it.
        std::unordered_set<std::string> soulstoneAuraNames;

        // Per verb: the lowercase words that make a chat line a request for it (OllamaChat.Actions.Keywords.*).
        std::array<std::vector<std::string>, 6> keywords;

        // Ritual of Summoning: the channeled spells of that name that open a ritual portal, best first. (61993, the
        // spell the finished ritual casts, shares the name but is neither.)
        std::vector<uint32> ritual;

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

            if (name == "Ritual of Summoning" && info->IsChanneled() && info->HasEffect(SPELL_EFFECT_TRANS_DOOR))
                g_table.ritual.push_back(id);
        }

        SortRanks(g_table.ritual);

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

            g_table.soulstoneAuraNames.insert(info->SpellName[0]);
        }

        for (Verb verb : AllVerbs)
        {
            for (std::string word : SplitString(KeywordList(verb), ','))
            {
                word = TrimSpaces(word);
                std::transform(word.begin(), word.end(), word.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (!word.empty())
                    g_table.keywords[VerbIndex(verb)].push_back(std::move(word));
            }
        }

        g_table.built = true;

        LOG_INFO("module.ollamachat",
                 "[Ollama Chat] Actions: {} water, {} food, {} healthstone, {} soulstone, {} ritual spells, "
                 "{} of {} buff names found.",
                 g_table.create[0].size(), g_table.create[1].size(), g_table.create[2].size(),
                 g_table.create[3].size(), g_table.ritual.size(),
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

    float SpellRange(Player* bot, SpellInfo const* info)
    {
        return info->GetMaxRange(true, bot);
    }

    float TradeRange()
    {
        return std::min(g_ActionsTradeRange, TRADE_DISTANCE);
    }

    float WalkRange()
    {
        return std::max(0.0f, g_ActionsWalkRange);
    }

    std::chrono::seconds TradeTimeout()
    {
        // 0 would fail every trade on the next tick.
        return std::chrono::seconds(std::max<uint32>(5, g_ActionsTradeTimeoutSeconds));
    }

    // Close enough to act right now: within `range` and in sight.
    bool InRangeNow(Player* bot, Player* asker, float range)
    {
        return bot->IsWithinDistInMap(asker, range) && bot->IsWithinLOSInMap(asker);
    }

    // Close enough to act, or to walk over first (OllamaChat.Actions.WalkRange).
    bool InReach(Player* bot, Player* asker, float range)
    {
        return InRangeNow(bot, asker, range) || bot->IsWithinDistInMap(asker, std::max(range, WalkRange()));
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

        TradeData const* trade = bot->GetTradeData();

        return FindBagItem(bot, [&](Item* item)
        {
            // Already in the trade window (a stack the action put in a moment ago).
            if (trade && trade->HasItem(item->GetGUID()))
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
            if (!CanCastNow(bot, info) || !InReach(bot, asker, SpellRange(bot, info)))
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
        ObjectGuid target;                  // summon: who is summoned
        ObjectGuid stone;                   // summon: the meeting stone or standing portal; empty for the ritual
        bool       standing = false;        // summon: `stone` is a summoning portal an earlier ritual of the bot left
        // summon: the bots that click the portals (stone: one, ritual: two), and how many real players nearby are asked
        // to click because there are not enough of them.
        std::vector<ObjectGuid> helpers;
        std::size_t playerClicks = 0;
        float clickRange = 0.0f;            // summon: how far from the portal such a player may be
    };

    // The item a create spell makes (Create Soulstone: the stone of that rank).
    ItemTemplate const* CreatedItem(uint32 spellId)
    {
        SpellInfo const* info = sSpellMgr->GetSpellInfo(spellId);
        if (!info)
            return nullptr;

        for (SpellEffectInfo const& effect : info->Effects)
            if (effect.Effect == SPELL_EFFECT_CREATE_ITEM && effect.ItemType)
                return sObjectMgr->GetItemTemplate(effect.ItemType);

        return nullptr;
    }

    // Moved by something other than itself. An action clears the bot's movement, which would drop it out of a flight.
    bool IsCarried(Player* player)
    {
        return player->IsInFlight() || player->GetVehicle() || player->IsBeingTeleported();
    }

    // Whether the bot itself can act at all: a real bot, in the world, alive, out of combat, on its own feet.
    // nullptr when it can.
    char const* CheckBot(Player* bot)
    {
        if (!bot || !bot->IsInWorld())
            return "the bot is not in the world";

        // A human running a selfbot has an AI too; only a real bot takes orders.
        if (!OllamaIsBotPlayer(bot) || !PlayerbotsMgr::instance().GetPlayerbotAI(bot))
            return "not a bot";

        if (!bot->IsAlive())
            return "the bot is dead";

        if (bot->IsInCombat())
            return "the bot is in combat";

        if (IsCarried(bot))
            return "the bot is on a flight or a vehicle, or being teleported";

        return nullptr;
    }

    // Who may command whom: a real player and a bot of the same group, both in the world, the bot able to act.
    // nullptr when they may. Where the asker is matters per kind (CheckNearAsker): a summon is asked for from far
    // away.
    char const* CheckPair(Player* bot, Player* asker)
    {
        if (!bot || !asker || bot == asker)
            return "no bot or no asker";

        if (!asker->IsInWorld())
            return "the asker is not in the world";

        if (!OllamaIsRealPlayer(asker))
            return "the asker is a bot";

        if (!bot->GetGroup() || bot->GetGroup() != asker->GetGroup())
            return "not in the same group";

        return CheckBot(bot);
    }

    // For every kind that acts on the asker in person (trade, stone, buff): same map, alive.
    char const* CheckNearAsker(Player* bot, Player* asker)
    {
        if (bot->GetMap() != asker->GetMap())
            return "not on the same map";

        if (!asker->IsAlive())
            return "the asker is dead";

        return nullptr;
    }

    // --- summon ----------------------------------------------------------------

    float SummonDistance() { return std::max(0.0f, g_ActionsSummonDistance); }
    float HelperRange()    { return std::max(0.0f, g_ActionsSummonHelperRange); }
    float StoneRange()     { return std::max(0.0f, g_ActionsSummonStoneRange); }

    // What clicking a meeting stone casts (GameObject::Use).
    constexpr uint32 kSpellMeetingStoneSummon = 23598;

    // The channel that click ends in: Meeting Stone Summon triggers it, and it opens a second, smaller ritual portal
    // at the clicker. One more click there sends the summon. The summoning portal a finished Ritual of Summoning
    // leaves is a meeting stone too, so both ways of summoning end like this.
    uint32 StonePortalSpell()
    {
        if (SpellInfo const* info = sSpellMgr->GetSpellInfo(kSpellMeetingStoneSummon))
            for (SpellEffectInfo const& effect : info->Effects)
                if (effect.TriggerSpell)
                    return effect.TriggerSpell;

        return 0;
    }

    // The spawned objects of the meeting stone type within `range` of the bot that belong to `owner` (the bot, for
    // the summoning portals of its rituals; nobody, for the stones of the world).
    std::list<GameObject*> FindStones(Player* bot, float range, ObjectGuid owner)
    {
        std::list<GameObject*> stones;
        auto check = [&](GameObject* go)
        {
            return go->GetGoType() == GAMEOBJECT_TYPE_MEETINGSTONE && go->isSpawned() && go->GetOwnerGUID() == owner &&
                   !go->HasGameObjectFlag(GO_FLAG_NOT_SELECTABLE) && bot->IsWithinDistInMap(go, range);
        };
        Acore::GameObjectListSearcher<decltype(check)> searcher(bot, stones, check);
        Cell::VisitObjects(bot, searcher, range);
        return stones;
    }

    // The nearest of the meeting `stones` that both the bot and `target` have the level for. `tooLow` is set when there
    // is one, but not for their level.
    GameObject* PickMeetingStone(Player* bot, Player* target, std::list<GameObject*> const& stones, bool& tooLow)
    {
        tooLow = false;
        GameObject* nearest = nullptr;
        for (GameObject* stone : stones)
        {
            uint32 const minLevel = stone->GetGOInfo()->meetingstone.minLevel;
            if (bot->GetLevel() < minLevel || target->GetLevel() < minLevel)
            {
                tooLow = true;
                continue;
            }

            if (!nearest || bot->GetExactDistSq(stone) < bot->GetExactDistSq(nearest))
                nearest = stone;
        }

        return nearest;
    }

    // How far from the bot its own summoning portal is looked for (the ritual makes it a few yards away).
    constexpr float kPortalRange = 30.0f;

    // A standing portal needs this much of its five minutes left, for the walk and the click. The portal that click
    // opens no longer depends on it.
    constexpr std::chrono::seconds kPortalMinLeft(15);

    // The summoning portal an earlier ritual of this very bot left, near, in sight and not about to expire; the one
    // that lasts longest when there are two. Another player's portal is never used.
    GameObject* FindStandingPortal(Player* bot)
    {
        if (!StonePortalSpell())
            return nullptr;

        GameObject* best = nullptr;
        for (GameObject* portal : FindStones(bot, kPortalRange, bot->GetGUID()))
        {
            if (portal->GetRespawnTime() < GameTime::GetGameTime().count() + kPortalMinLeft.count() ||
                !bot->IsWithinLOSInMap(portal))
                continue;

            if (!best || portal->GetRespawnTime() > best->GetRespawnTime())
                best = portal;
        }

        return best;
    }

    uint32 CooldownFor(Verb verb)
    {
        return verb == Verb::Summon ? g_ActionsSummonCooldownSeconds : g_ActionsCooldownSeconds;
    }

    // The group member `name` names ("me" is the asker), or nullptr.
    Player* FindGroupMember(Player* bot, Player* asker, std::string const& name)
    {
        std::string const wanted = TrimSpaces(name);
        if (wanted.empty())
            return nullptr;

        if (StringEqualI(wanted, "me"))
            return asker;

        Group* group = bot->GetGroup();
        if (!group)
            return nullptr;

        for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
            if (Player* member = ref->GetSource())
                if (StringEqualI(member->GetName(), wanted))
                    return member;

        return nullptr;
    }

    // Too close together for a summon to make sense.
    bool IsNear(Player* a, Player* b)
    {
        return a->GetMap() == b->GetMap() && a->IsWithinDistInMap(b, SummonDistance());
    }

    bool HasSummonWaiting(Player* player)
    {
        return player->GetSummonExpireTimer() > GameTime::GetGameTime().count();
    }

    // Whether `target` can be summoned to the bot now: grouped, online, alive, out of combat, far away (another map,
    // or beyond Actions.SummonDistance), no summon pending, and allowed into the bot's instance by the core's own
    // rule for summons (Spell::CheckCast, SPELL_EFFECT_SUMMON_PLAYER).
    // `asker`, when given, is who wants the summon.
    Why CheckSummonTarget(Player* bot, Player* target, Player* asker = nullptr)
    {
        if (!target)
            return Why::TargetOffline;

        if (!target->IsInWorld())
            return Why::TargetLoading;

        if (target == bot)
            return Why::TargetSelf;

        if (!target->GetGroup() || target->GetGroup() != bot->GetGroup())
            return Why::TargetNotInGroup;

        if (!target->IsAlive())
            return Why::TargetDead;

        if (target->IsInCombat())
            return Why::TargetCombat;

        if (target->IsInFlight())
            return Why::TargetFlight;

        if (HasSummonWaiting(target))
            return Why::TargetPending;

        if (IsNear(bot, target))
            return Why::TargetNear;

        // A player gets a dialog, a bot is moved at once: never away from the player it is with, to a bot elsewhere.
        if (asker && OllamaIsBotPlayer(target) && IsNear(target, asker) && !IsNear(bot, asker))
            return Why::TargetWithAsker;

        Map* map = bot->GetMap();
        if (map->IsDungeon())
        {
            if (!sObjectMgr->GetInstanceTemplate(map->GetId()))
                return Why::TargetInstance;

            // Asked before Satisfy, which would tell the target that the instance is closed.
            if (sDisableMgr->IsDisabledFor(DISABLE_TYPE_MAP, map->GetId(), target))
                return Why::TargetInstance;

            if (!target->Satisfy(sObjectMgr->GetAccessRequirement(map->GetId(), map->GetDifficulty()), map->GetId()))
                return Why::TargetInstance;
        }

        return Why::None;
    }

    // Can stand at the portal for the bot: a real bot of the group, near the bot, alive, out of combat and idle.
    char const* CheckHelper(Player* bot, Player* helper)
    {
        if (!helper || !helper->IsInWorld())
            return "a helper went offline";

        if (!OllamaIsBotPlayer(helper) || !PlayerbotsMgr::instance().GetPlayerbotAI(helper))
            return "a helper is not a bot";

        if (!helper->GetGroup() || helper->GetGroup() != bot->GetGroup())
            return "a helper left the group";

        if (helper->GetMap() != bot->GetMap())
            return "a helper left the map";

        if (!helper->IsAlive())
            return "a helper died";

        if (helper->IsInCombat())
            return "a helper is in combat";

        if (IsCarried(helper))
            return "a helper is on a flight or a vehicle, or being teleported";

        return nullptr;
    }

    // Spelled out further down (the queue): whether a bot already acts or helps.
    bool IsBotBusy(ObjectGuid guid);

    // The idle bots of the group within Actions.SummonHelperRange of the bot, nearest first.
    std::vector<Player*> FindHelpers(Player* bot)
    {
        std::vector<Player*> helpers;
        Group* group = bot->GetGroup();
        if (!group)
            return helpers;

        for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
        {
            Player* member = ref->GetSource();
            if (!member || member == bot || CheckHelper(bot, member))
                continue;

            if (!bot->IsWithinDistInMap(member, HelperRange()) || IsBotBusy(member->GetGUID()) ||
                member->IsNonMeleeSpellCast(false))
                continue;

            helpers.push_back(member);
        }

        std::sort(helpers.begin(), helpers.end(), [bot](Player* a, Player* b)
        {
            return bot->GetExactDist2dSq(a) < bot->GetExactDist2dSq(b);
        });

        return helpers;
    }

    // What a bot has around it for a summon, whoever is summoned: searched once for all the members on a menu. For use
    // within one tick only.
    struct SummonScene
    {
        std::vector<Player*>   helpers;
        std::list<GameObject*> stones;
        GameObject*            portal = nullptr;    // one an earlier ritual of the bot left standing
    };

    SummonScene FindSummonScene(Player* bot)
    {
        SummonScene scene;
        if (bot->GetMap()->IsBattlegroundOrArena())
            return scene;

        scene.helpers = FindHelpers(bot);
        if (StoneRange() > 0.0f && StonePortalSpell())
            scene.stones = FindStones(bot, StoneRange(), ObjectGuid::Empty);

        // Only a warlock's ritual leaves a portal.
        if (BestKnownSpell(bot, g_table.ritual))
            scene.portal = FindStandingPortal(bot);

        return scene;
    }

    // A real player who can click a portal for the bot: in the group, within `range` of `where` (the stone, the portal,
    // or the bot before its ritual), alive, out of combat and not away. Never the one to summon.
    bool CanClick(Player* bot, Player* target, Player* member, WorldObject* where, float range)
    {
        return member && member != target && member->IsInWorld() && OllamaIsRealPlayer(member) && member->GetGroup() &&
               member->GetGroup() == bot->GetGroup() && member->IsAlive() && !member->IsInCombat() &&
               !member->isAFK() && !IsCarried(member) && where->IsWithinDistInMap(member, range);
    }

    // Whom to ask for those clicks: the asker first, then the nearest. Nobody who holds a channel: a warlock's own
    // ritual or a click at another portal would be lost.
    std::vector<Player*> FindClickers(Player* bot, Player* target, Player* asker, WorldObject* where, float range)
    {
        std::vector<Player*> clickers;
        Group* group = bot->GetGroup();
        if (!group)
            return clickers;

        for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
            if (Player* member = ref->GetSource())
                if (CanClick(bot, target, member, where, range) && !member->GetCurrentSpell(CURRENT_CHANNELED_SPELL))
                    clickers.push_back(member);

        std::sort(clickers.begin(), clickers.end(), [asker, where](Player* a, Player* b)
        {
            if ((a == asker) != (b == asker))
                return a == asker;

            return where->GetExactDistSq(a) < where->GetExactDistSq(b);
        });

        return clickers;
    }

    // How the bot would summon `target` now: at a summoning portal it left standing, at a meeting stone (any class) or
    // with the ritual (a warlock). The first two take one click besides the bot's, the ritual two: from helper bots,
    // and from real players for what is missing. Where a stone and the ritual both work, Actions.SummonPreferStone
    // decides.
    Why CheckSummonWay(Player* bot, Player* target, Player* asker, SummonScene const& scene, Plan& plan)
    {
        if (bot->GetMap()->IsBattlegroundOrArena())
            return Why::Place;

        std::vector<Player*> helpers = scene.helpers;
        helpers.erase(std::remove(helpers.begin(), helpers.end(), target), helpers.end());

        // Fills in who clicks; false when there are not enough people. Players count near `where` (the stone, or the
        // bot for its ritual) and near the bot, which may stand further from the stone than Actions.SummonHelperRange.
        auto planClicks = [&](std::size_t needed, WorldObject* where)
        {
            std::size_t const bots = std::min(needed, helpers.size());
            float const range = HelperRange() + (where == bot ? 0.0f : bot->GetExactDist(where));
            if (bots < needed)
            {
                std::vector<Player*> const players = FindClickers(bot, target, asker, where, range);
                auto isNear = [&](Player* player)
                {
                    return bot->IsWithinDistInMap(player, HelperRange()) ||
                           where->IsWithinDistInMap(player, HelperRange());
                };
                if (std::size_t(std::count_if(players.begin(), players.end(), isNear)) < needed - bots)
                    return false;
            }

            plan.helpers.clear();
            for (std::size_t i = 0; i < bots; ++i)
                plan.helpers.push_back(helpers[i]->GetGUID());

            plan.playerClicks = needed - bots;
            plan.clickRange = range;
            return true;
        };

        auto planStone = [&](GameObject* stone, bool standing)
        {
            if (!planClicks(1, stone))
                return Why::StoneHelper;

            plan.stone = stone->GetGUID();
            plan.standing = standing;
            return Why::None;
        };

        // Nobody near a portal or stone does not rule out the ritual, which needs its people near the bot.
        Why noStone = Why::None;
        if (scene.portal)
        {
            noStone = planStone(scene.portal, true);
            if (noStone == Why::None)
                return noStone;
        }

        Why noRitual = Why::None;
        uint32 const ritual = BestKnownSpell(bot, g_table.ritual);
        SpellInfo const* ritualInfo = ritual ? sSpellMgr->GetSpellInfo(ritual) : nullptr;
        if (!ritualInfo)
            noRitual = Why::NoWay;
        else if (bot->GetSpellHistory()->HasCooldown(ritual))
            noRitual = Why::RitualCooldown;
        else if (!CanCastNow(bot, ritualInfo))
            noRitual = Why::RitualCost;
        else if (!planClicks(2, bot))
            noRitual = Why::RitualHelpers;

        if (noRitual != Why::None || g_ActionsSummonPreferStone)
        {
            bool tooLow = false;
            if (GameObject* stone = PickMeetingStone(bot, target, scene.stones, tooLow))
            {
                noStone = planStone(stone, false);
                if (noStone == Why::None)
                    return noStone;
            }

            if (tooLow && noRitual == Why::NoWay)
                noRitual = Why::StoneLevel;
        }

        if (noRitual != Why::None)
            return noStone != Why::None ? noStone : noRitual;

        // The helpers and clicks planned for the ritual still stand: a stone that failed left the plan alone.
        plan.spellId = ritual;
        return Why::None;
    }

    // Why the bot cannot do `verb` for `asker` right now, or nullptr; fills `plan` when it can. Used for the prompt
    // menu, for the check at delivery and again when the action starts.
    // `arg` is the tag's argument; only summon reads it (the name of whom to summon).
    char const* CheckVerb(Player* bot, Player* asker, Verb verb, Plan& plan, std::string const& arg = std::string())
    {
        if (!Governor_ActionReady(bot->GetGUID(), asker->GetGUID(), VerbName(verb), CooldownFor(verb)))
            return "on cooldown";

        if (KindOf(verb) == Kind::Summon)
        {
            Player* target = FindGroupMember(bot, asker, arg);
            if (!target)
                return "no group member by that name";

            Why why = CheckSummonTarget(bot, target, asker);
            if (why == Why::None)
                why = CheckSummonWay(bot, target, asker, FindSummonScene(bot), plan);

            plan.target = target->GetGUID();
            return why == Why::None ? nullptr : OllamaSummonWhyName(why);
        }

        if (char const* why = CheckNearAsker(bot, asker))
            return why;

        switch (KindOf(verb))
        {
            case Kind::TradeItem:
            {
                if (!InReach(bot, asker, TradeRange()))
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

                Item* held = FindVerbItem(bot, verb);
                if (!held)
                {
                    plan.spellId = BestKnownSpell(bot, g_table.create[VerbIndex(verb)]);
                    if (!plan.spellId)
                        return "knows no spell for it and holds none";

                    if (!CanCastNow(bot, sSpellMgr->GetSpellInfo(plan.spellId)))
                        return "cannot cast it now";
                }

                // The cooldown of the very stone that will be used: an item cooldown is kept under the item's id,
                // so the use spell alone would miss it.
                ItemTemplate const* stone = held ? held->GetTemplate() : CreatedItem(plan.spellId);
                SpellInfo const* use = stone ? sSpellMgr->GetSpellInfo(ItemUseSpell(stone)) : nullptr;
                if (!use)
                    return "no soulstone spell in the data";

                if (bot->GetSpellHistory()->HasCooldown(use, stone->ItemId))
                    return "the stone is on cooldown";

                if (!InReach(bot, asker, SpellRange(bot, use)))
                    return "out of range";

                if (held)
                    plan.itemGuid = held->GetGUID();

                return nullptr;
            }
            case Kind::CastOnAsker:
            case Kind::Summon:
            default:
                plan.spellId = PickBuff(bot, asker);
                return plan.spellId ? nullptr : "no buff to give";
        }
    }

    // --- the queue -------------------------------------------------------------

    enum class Step : uint8_t
    {
        Start,          // re-check, start the cooldown, pick the first step
        Approach,       // walk to the asker, then go on to `afterApproach`
        Cast,           // cast the create spell or the buff
        CastWait,       // wait for that cast to land
        OpenTrade,      // ask the asker to trade (or take the trade they opened)
        AwaitBegin,     // wait for them to accept the request (their window opens)
        PutItem,        // put the item in and accept on the bot's side
        AwaitComplete,  // wait for the player to accept
        UseItem,        // use the stone on the asker
        UseWait,        // wait for it to land
        RitualCast,     // summon: the bot starts Ritual of Summoning (the portal appears)
        RitualGather,   // summon: helpers and players click the portal; the core finishes the ritual
        StoneUse,       // summon: the bot targets the player and clicks the meeting stone or summoning portal
        StoneGather,    // summon: helpers or players click the portal that opened; the core summons
        Accept          // summon: the one summoned is a bot; accept for it
    };

    // A real player at a portal of a summon.
    struct Clicker
    {
        ObjectGuid        guid;
        Clock::time_point seen;             // when they were last able to click
        bool              clicked = false;  // they are channeling at the portal
    };

    struct PendingAction
    {
        uint32      id = 0;
        Verb        verb = Verb::None;
        ObjectGuid  bot;            // the bot that acts; this entry is in its queue
        ObjectGuid  asker;
        // Other bots taking part (the portal clickers of a summon). Reserved when the action starts: they count as
        // busy, their AI is paused and their movement cleared until it ends.
        std::vector<ObjectGuid> helpers;
        std::string arg;            // the tag's argument ([do:summon <name>])
        ObjectGuid  target;         // summon: who is summoned

        Step              step = Step::Start;
        Clock::time_point stepStart;
        Clock::time_point stepDeadline;
        Clock::time_point waitUntil;   // earliest moment a wait step judges the result
        Clock::time_point deadline;    // the whole action, set when it starts

        uint32     spellId = 0;
        ObjectGuid itemGuid;
        uint8      attempts = 0;
        bool       ownsTrade = false;  // the action opened the trade window (so a failure may close it)

        Step  afterApproach = Step::Start;
        float approachRange = 0.0f;
        bool  followIssued = false;

        uint32 closetSpell = 0;     // summon: the spell the finished ritual casts (it makes the summoning portal)
        uint32 channelSpell = 0;    // summon: the channel a helper holds at the portal
        bool   ritualEnded = false; // summon: the portal or the channel went; give the core a moment to finish
        std::vector<ObjectGuid> oldClosets; // summon: portals of earlier rituals, not the one being made
        ObjectGuid stone;           // summon: the meeting stone, or the bot's own summoning portal
        bool   standing = false;    // summon: that portal is from an earlier ritual, so it may expire on the way
        std::size_t playerClicks = 0;   // summon: clicks the portal needs from real players, who are asked for them
        float  clickRange = 0.0f;       // summon: how far from the portal they may be
        Clock::time_point shortSince;   // summon: since when there are not enough of them (zero: there are)
        std::vector<Clicker> clickers;  // summon: the players asked or clicking, for the portal that is up now
        uint8  asks = 0;                // summon: how often players were asked for it
        bool   portalSeen = false;  // summon: the portal the stone opens was there
        bool   portalFull = false;  // summon: and had all its clickers, so the core is about to send the summon
    };

    constexpr std::size_t kMaxQueuedPerBot = 3;
    constexpr uint8       kMaxCastAttempts = 2;
    constexpr uint32      kHoldMs = 2000;           // AI pause, renewed on every tick while an action runs
    constexpr std::chrono::milliseconds kRetryMs(250);
    constexpr std::chrono::seconds      kWalkTimeout(20);
    constexpr std::chrono::seconds      kRitualGatherTimeout(60);
    constexpr std::chrono::seconds      kStoneUseTimeout(60);  // the walk (kWalkTimeout), then a target who is zoning
    constexpr std::chrono::seconds      kStoneGatherTimeout(45);
    constexpr std::chrono::seconds      kPlayerClickTimeout(60);  // a person has to read the line and walk over
    constexpr std::chrono::seconds      kPlayerAgainTimeout(30);  // asked once more; both portals last two minutes
    constexpr std::chrono::seconds      kClickerGone(5);          // unable to click, or nobody to ask, for this long
    constexpr uint8                     kMaxClickAsks = 2;
    constexpr std::chrono::seconds      kPortalLimit(110);        // however often it is extended: a channel that runs
                                                                  // out does not give the ritual its cooldown back
    constexpr std::chrono::seconds      kPortalFullTimeout(15);   // the core sends the summon 5 seconds after
    constexpr std::chrono::seconds      kAcceptTimeout(15);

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

    // Whether `guid` helps in another bot's running action.
    bool IsHelping(ObjectGuid guid)
    {
        for (auto const& [botRaw, queue] : g_queues)
            if (!queue.empty())
                for (ObjectGuid const& helper : queue.front().helpers)
                    if (helper == guid)
                        return true;

        return false;
    }

    // How long a step may take before the action fails.
    std::chrono::milliseconds StepLimit(Step step)
    {
        switch (step)
        {
            case Step::Approach:
                return kWalkTimeout;
            case Step::OpenTrade:
                // The asker or the bot may still be in another trade (a second bot's action for the same player).
                return TradeTimeout() + std::chrono::seconds(10);
            case Step::AwaitBegin:
            case Step::AwaitComplete:
                return TradeTimeout();
            case Step::RitualGather:
                return kRitualGatherTimeout;
            case Step::StoneUse:
                return kStoneUseTimeout;
            case Step::StoneGather:
                return kStoneGatherTimeout;
            case Step::Accept:
                return kAcceptTimeout;
            default:
                return std::chrono::seconds(10);
        }
    }

    // How long the whole action may take once it has started.
    std::chrono::milliseconds ActionLimit(Verb verb)
    {
        if (KindOf(verb) == Kind::Summon)
            return std::chrono::seconds(30) + kRitualGatherTimeout + kPlayerAgainTimeout + 2 * kPortalFullTimeout +
                   kMaxCastAttempts * (kStoneUseTimeout + kPlayerClickTimeout + kPlayerAgainTimeout +
                                       2 * kPortalFullTimeout) + kAcceptTimeout;

        return std::chrono::seconds(60) + 2 * TradeTimeout() + 2 * kWalkTimeout;
    }

    void Go(PendingAction& a, Step step, Clock::time_point now)
    {
        a.step = step;
        a.stepStart = now;
        a.stepDeadline = now + StepLimit(step);
        a.waitUntil = now;
    }

    // Stops the bot where it stands, including playerbots' follow movement, which keeps running while the AI is
    // paused. The AI gives the follow back once the action ends and the pause runs out.
    void StopInPlace(Player* bot)
    {
        if (IsCarried(bot))
            return;

        bot->GetMotionMaster()->Clear();
        bot->GetMotionMaster()->MoveIdle();
        bot->StopMoving();
    }

    // Gets the bot ready to cast `info`: off its mount, out of a form the spell cannot be cast in, standing and
    // still. True when it can cast now; false when something changed, so the cast waits a moment.
    bool ReadyToCast(Player* bot, SpellInfo const* info)
    {
        bool ready = true;
        if (bot->IsMounted())
        {
            bot->RemoveAurasByType(SPELL_AURA_MOUNTED);
            ready = false;
        }

        if (info->CheckShapeshift(bot->GetShapeshiftForm()) != SPELL_CAST_OK)
        {
            bot->RemoveAurasByType(SPELL_AURA_MOD_SHAPESHIFT);
            ready = false;
        }

        if (!bot->IsStandState())
            bot->SetStandState(UNIT_STAND_STATE_STAND);

        if (bot->isMoving())
        {
            StopInPlace(bot);
            ready = false;
        }

        return ready;
    }

    // Casts that fail for a reason that passes on its own (the global cooldown, still moving or dismounting, ...)
    // wait and try again rather than use up an attempt; the step's time limit still applies.
    bool IsPassingFailure(SpellCastResult result)
    {
        switch (result)
        {
            case SPELL_FAILED_NOT_READY:
            case SPELL_FAILED_MOVING:
            case SPELL_FAILED_SPELL_IN_PROGRESS:
            case SPELL_FAILED_NOT_MOUNTED:
            case SPELL_FAILED_NOT_SHAPESHIFT:
            case SPELL_FAILED_NOT_STANDING:
                return true;
            default:
                return false;
        }
    }

    void CancelTradeWith(Player* bot, ObjectGuid asker)
    {
        if (!bot || !bot->GetTrader() || bot->GetTrader()->GetGUID() != asker)
            return;

        WorldPacket packet(CMSG_CANCEL_TRADE, 0);
        bot->GetSession()->HandleCancelTradeOpcode(packet);
    }

    // Ends `player`'s channel if it is `spellId` (the ritual on the bot, or the portal channel on a helper).
    void StopChannel(Player* player, uint32 spellId)
    {
        if (!player || !spellId)
            return;

        if (Spell* channel = player->GetCurrentSpell(CURRENT_CHANNELED_SPELL))
            if (channel->m_spellInfo->Id == spellId)
                player->InterruptSpell(CURRENT_CHANNELED_SPELL);
    }

    // Gives a helper back to its AI, stops it and ends its portal channel. Only when the portal is done with (the core
    // then ends the channels itself), on a failure, or when this helper is given up.
    void ReleaseHelper(PendingAction const& a, ObjectGuid guid)
    {
        Player* helper = ObjectAccessor::FindPlayer(guid);
        if (!helper)
            return;

        StopChannel(helper, a.channelSpell);
        StopInPlace(helper);
        if (PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(helper))
            ai->SetNextCheckDelay(0);
    }

    // Forgets the real players at the portal. Their channel is the core's to end (GameObject::ClearRitualList, when the
    // ritual completes and when its portal is removed): by its spell alone, it could be one at another portal.
    void ForgetClickers(PendingAction& a)
    {
        a.clickers.clear();
        a.asks = 0;
        a.shortSince = {};
    }

    void ReleaseHelpers(PendingAction& a)
    {
        for (ObjectGuid const& guid : a.helpers)
            ReleaseHelper(a, guid);

        a.helpers.clear();
        ForgetClickers(a);
    }

    // The ritual is done and only one more click is needed: keeps the nearest helper bot that can still help and
    // releases the others, so that trouble with a spare one no longer ends the action. Without one, a player is asked.
    void KeepOneHelper(PendingAction& a, Player* bot)
    {
        Player* best = nullptr;
        for (ObjectGuid const& guid : a.helpers)
        {
            Player* helper = ObjectAccessor::FindPlayer(guid);
            if (!CheckHelper(bot, helper) && (!best || bot->GetExactDistSq(helper) < bot->GetExactDistSq(best)))
                best = helper;
        }

        ForgetClickers(a);
        for (ObjectGuid const& guid : a.helpers)
            if (!best || guid != best->GetGUID())
                ReleaseHelper(a, guid);

        a.helpers.clear();
        a.playerClicks = best ? 0 : 1;
        a.clickRange = HelperRange();
        if (best)
            a.helpers.push_back(best->GetGUID());
    }

    // A helper bot that can no longer help (it died, got into a fight, went away) is given up, and its click is asked
    // of a real player when the portal is up. Without one there, the action ends then.
    void ReplaceLostHelpers(PendingAction& a, Player* bot)
    {
        a.helpers.erase(std::remove_if(a.helpers.begin(), a.helpers.end(), [&](ObjectGuid const& guid)
        {
            if (!CheckHelper(bot, ObjectAccessor::FindPlayer(guid)))
                return false;

            ReleaseHelper(a, guid);
            ++a.playerClicks;
            return true;
        }), a.helpers.end());
    }

    bool Finish(PendingAction& a, Player* bot, bool ok, std::string const& why)
    {
        // Only the action waiting for the window owns the asker's "window open" flag; another bot's action for the
        // same player may be the one waiting.
        if (a.step == Step::AwaitBegin || a.step == Step::PutItem)
            g_tradeOpened.erase(a.asker.GetRawValue());

        // A failed summon: the bot's channel ends (the ritual, or the one at the stone), which also removes its portal
        // (Spell::cancel) and gives the ritual its cooldown back. A summoning portal the ritual already made stays
        // for anyone to click.
        if (!ok && KindOf(a.verb) == Kind::Summon)
        {
            StopChannel(bot, a.spellId);
            StopChannel(bot, StonePortalSpell());
        }

        // A bot that could not take its summon must not keep it waiting: nobody would answer it, and it blocks others.
        if (!ok && a.step == Step::Accept)
            if (Player* target = ObjectAccessor::FindConnectedPlayer(a.target))
                target->SummonIfPossible(false, a.bot);

        ReleaseHelpers(a);

        if (bot)
        {
            // Give the bot back to its AI on every exit. After a player's click, a moment later: playerbots answers
            // its master's click on such a portal by teleporting the bot to them, as long as the portal still stands.
            if (PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(bot))
                ai->SetNextCheckDelay(a.playerClicks ? 1000 : 0);

            if (a.step == Step::Approach || a.step == Step::StoneUse)
                StopInPlace(bot);
        }

        if (ok)
        {
            ++g_stats.done;
            LOG_DEBUG("module.ollamachat", "[Ollama Chat] Action {} ({}) done for {}.", a.id, VerbName(a.verb),
                      a.asker.ToString());
            return true;
        }

        // Only a trade the action opened is closed; one the player opened stays theirs.
        if (a.ownsTrade)
            CancelTradeWith(bot, a.asker);

        // An action that never got past its start check did not start: it counts as rejected.
        if (a.step == Step::Start)
            ++g_stats.rejected;
        else
            ++g_stats.failed;

        g_stats.lastFailure = fmt::format("{} {}: {}", bot ? bot->GetName() : a.bot.ToString(), VerbName(a.verb), why);
        LOG_DEBUG("module.ollamachat", "[Ollama Chat] Action {} ({}) failed: {}", a.id, VerbName(a.verb), why);
        return true;
    }

    // The summoning portal this ritual made. The core gives it the bot as owner and the spell that made it, but does
    // not list it with the bot's objects. Those of the bot's earlier rituals last five minutes and are left out.
    GameObject* FindCloset(PendingAction const& a, Player* bot)
    {
        if (!a.closetSpell)
            return nullptr;

        for (GameObject* closet : FindStones(bot, kPortalRange, bot->GetGUID()))
            if (closet->GetSpellId() == a.closetSpell &&
                std::find(a.oldClosets.begin(), a.oldClosets.end(), closet->GetGUID()) == a.oldClosets.end())
                return closet;

        return nullptr;
    }

    // Set while an action's bot clicks an object (OllamaActions_IsClicking).
    bool g_clicking = false;

    // Clicks the object the way a client does.
    void Click(Player* player, GameObject* go)
    {
        WorldPacket use(CMSG_GAMEOBJ_USE, 8);
        use << go->GetGUID();
        g_clicking = true;
        player->GetSession()->HandleGameObjectUseOpcode(use);
        g_clicking = false;
    }

    // True when the player is close enough to click the object; otherwise walks it there, to the side at `angle`
    // (relative to the object's facing).
    bool WalkToObject(Player* player, GameObject* go, float angle)
    {
        if (go->IsWithinDistInMap(player, std::max(1.0f, go->GetInteractionDistance() - 0.5f)))
            return true;

        if (!player->isMoving())
        {
            float x, y, z;
            go->GetClosePoint(x, y, z, player->GetObjectSize(), 1.5f, angle, player);
            player->GetMotionMaster()->Clear();
            player->GetMotionMaster()->MovePoint(0, x, y, z);
        }

        return false;
    }

    // Has the core all the clickers it needs at this ritual portal? Anyone's click counts, real players included.
    bool IsPortalFull(GameObject* portal)
    {
        return portal->GetUniqueUseCount() >= portal->GetGOInfo()->summoningRitual.reqParticipants;
    }

    // Brings the helpers to a ritual portal and has them click it, until it has all the clickers it needs. A helper
    // that is already channeling there is left alone.
    void SendHelpers(PendingAction& a, GameObject* portal)
    {
        GameObjectTemplate const* goInfo = portal->GetGOInfo();
        a.channelSpell = goInfo->summoningRitual.animSpell ? goInfo->summoningRitual.animSpell : portal->GetSpellId();
        SpellInfo const* channelInfo = sSpellMgr->GetSpellInfo(a.channelSpell);

        for (std::size_t i = 0; i < a.helpers.size() && !IsPortalFull(portal); ++i)
        {
            Player* helper = ObjectAccessor::FindPlayer(a.helpers[i]);
            if (!helper)
                continue;

            if (Spell* own = helper->GetCurrentSpell(CURRENT_CHANNELED_SPELL))
                if (own->m_spellInfo->Id == a.channelSpell)
                    continue;

            // Each helper takes its own side of the portal.
            if (!WalkToObject(helper, portal, float(M_PI) * 0.5f * float(i * 2 + 1)))
                continue;

            if (channelInfo && !ReadyToCast(helper, channelInfo))
                continue;

            Click(helper, portal);
        }
    }

    // A short line to the bot's party or raid; nothing when empty.
    void SayToGroup(Player* bot, std::string const& text)
    {
        if (text.empty())
            return;

        PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(bot);
        Group* group = bot->GetGroup();
        if (!ai || !group)
            return;

        if (group->isRaidGroup())
            ai->SayToRaid(text);
        else
            ai->SayToParty(text);
    }

    void SaySummonLine(Player* bot, Player* target)
    {
        SayToGroup(bot, SafeFormat(g_ActionsSummonLine, fmt::arg("target_name", target->GetName())));
    }

    // The request is out and the one summoned is a bot. Playerbots never answers a summon, so accept for it, the way
    // its client would. The core refuses while the bot is dead or in combat: then try again shortly.
    bool AcceptForBot(PendingAction& a, Player* bot, Player* target, Clock::time_point now)
    {
        if (target->IsInWorld())
        {
            WorldPacket response(CMSG_SUMMON_RESPONSE, 8 + 1);
            response << bot->GetGUID() << uint8(1);
            target->GetSession()->HandleSummonResponseOpcode(response);
        }

        if (target->IsBeingTeleported())
        {
            SaySummonLine(bot, target);
            return Finish(a, bot, true, "");
        }

        if (!HasSummonWaiting(target))
            return Finish(a, bot, false, "they could not come through");

        if (now > a.stepDeadline)
            return Finish(a, bot, false, "they did not take the summon");

        a.waitUntil = now + std::chrono::milliseconds(500);
        return false;
    }

    // Sends the bot over to the asker when it is out of `range`; false when it already is in range. `failure` is set
    // when the asker is too far away to walk to.
    bool NeedsApproach(PendingAction& a, Player* bot, Player* asker, float range, Clock::time_point now,
                       char const*& failure)
    {
        failure = nullptr;
        if (InRangeNow(bot, asker, range))
            return false;

        if (!bot->IsWithinDistInMap(asker, std::max(range, WalkRange())))
        {
            failure = "too far away";
            return true;
        }

        a.afterApproach = a.step;
        a.approachRange = range;
        a.followIssued = false;
        Go(a, Step::Approach, now);
        return true;
    }

    // Starts a cast for a cast step; false to wait for the next tick, true when the cast went out or failed for good
    // (`failure` then says why).
    bool TryCast(PendingAction& a, Player* bot, Player* asker, Clock::time_point now, char const*& failure)
    {
        failure = nullptr;

        if (bot->IsNonMeleeSpellCast(false))
            return false;

        SpellInfo const* info = sSpellMgr->GetSpellInfo(a.spellId);
        if (!info)
        {
            failure = "the spell is gone";
            return true;
        }

        bool const onAsker = KindOf(a.verb) == Kind::CastOnAsker;
        if (onAsker && NeedsApproach(a, bot, asker, SpellRange(bot, info), now, failure))
            return failure != nullptr;

        if (!ReadyToCast(bot, info) || bot->GetSpellHistory()->HasGlobalCooldown(info))
        {
            a.waitUntil = now + kRetryMs;
            return false;
        }

        Unit* target = onAsker ? static_cast<Unit*>(asker) : static_cast<Unit*>(bot);
        SpellCastResult const result = bot->CastSpell(target, a.spellId, TRIGGERED_NONE);
        if (result != SPELL_CAST_OK)
        {
            if (IsPassingFailure(result))
                a.waitUntil = now + kRetryMs;
            else if (++a.attempts >= kMaxCastAttempts)
                failure = "the cast failed";
            else
                a.waitUntil = now + std::chrono::seconds(1);

            return failure != nullptr;
        }

        uint32 const castMs = info->CalcCastTime(bot);
        Go(a, Step::CastWait, now);
        a.stepDeadline = now + std::chrono::milliseconds(castMs + 5000);
        a.waitUntil = now + std::chrono::milliseconds(castMs + 400);
        return true;
    }

    // The one summoned is a bot and is here before the summon went out: playerbots teleports a player's own bots to
    // them when they click such a portal.
    bool HasArrived(PendingAction const& a, Player* bot, Player* target)
    {
        return a.attempts > 0 && OllamaIsBotPlayer(target) && target->IsInWorld() && !target->IsBeingTeleported() &&
               IsNear(bot, target);
    }

    // Keeps the list of the real players at the portal: who channels there (also one nobody asked), who is still able
    // to click, and who is gone or lost the channel (they moved or were hit), and may be asked again.
    void TrackClickers(PendingAction& a, Player* bot, Player* target, GameObject* portal, Clock::time_point now)
    {
        // The core does not show who clicked a portal, so: the right channel, within reach of this portal (moving
        // breaks it), and not a warlock's own ritual, which is the same spell.
        float const reach = portal->GetInteractionDistance() + 1.0f;
        auto isClicking = [&](Player* player)
        {
            Spell* channel = player->GetCurrentSpell(CURRENT_CHANNELED_SPELL);
            return channel && channel->m_spellInfo->Id == a.channelSpell && !player->GetGameObject(a.channelSpell) &&
                   portal->IsWithinDistInMap(player, reach);
        };

        Group* group = bot->GetGroup();
        for (GroupReference* ref = group ? group->GetFirstMember() : nullptr; ref; ref = ref->next())
        {
            Player* member = ref->GetSource();
            if (!CanClick(bot, target, member, portal, a.clickRange) || !isClicking(member))
                continue;

            if (std::none_of(a.clickers.begin(), a.clickers.end(),
                             [member](Clicker const& clicker) { return clicker.guid == member->GetGUID(); }))
                a.clickers.push_back({ member->GetGUID(), now, true });
        }

        a.clickers.erase(std::remove_if(a.clickers.begin(), a.clickers.end(), [&](Clicker& clicker)
        {
            Player* player = ObjectAccessor::FindPlayer(clicker.guid);
            if (player && isClicking(player))
            {
                clicker.clicked = true;
                clicker.seen = now;
                return false;
            }

            if (clicker.clicked)
                return true;

            // Someone who channels something else does not come.
            if (CanClick(bot, target, player, portal, a.clickRange) &&
                !player->GetCurrentSpell(CURRENT_CHANNELED_SPELL))
                clicker.seen = now;

            return now >= clicker.seen + kClickerGone;
        }), a.clickers.end());
    }

    // Gives the wait at a portal at least `more` from now, within what its channel lasts.
    void ExtendGather(PendingAction& a, Clock::time_point now, std::chrono::seconds more)
    {
        a.stepDeadline = std::max(a.stepDeadline, std::min(now + more, a.stepStart + kPortalLimit));
    }

    // Asks real players nearby for the clicks the portal still needs from them, by name and with `line`; once more when
    // a click was lost or someone went away. A reason to give up, or nullptr to go on waiting.
    char const* AskForClicks(PendingAction& a, Player* bot, Player* target, Player* asker, GameObject* portal,
                             std::string const& line, Clock::time_point now)
    {
        if (a.clickers.size() >= a.playerClicks)
        {
            a.shortSince = {};
            return nullptr;
        }

        std::size_t const missing = a.playerClicks - a.clickers.size();
        std::vector<Player*> players;
        if (a.asks < kMaxClickAsks)
            players = FindClickers(bot, target, asker, portal, a.clickRange);

        players.erase(std::remove_if(players.begin(), players.end(), [&a](Player* player)
        {
            return player->IsNonMeleeSpellCast(false) ||
                   std::any_of(a.clickers.begin(), a.clickers.end(), [player](Clicker const& clicker)
                   {
                       return clicker.guid == player->GetGUID();
                   });
        }), players.end());

        // Someone may be free again in a moment (a short cast, the end of a fight).
        if (players.size() < missing)
        {
            if (a.shortSince == Clock::time_point{})
                a.shortSince = now;

            return now >= a.shortSince + kClickerGone ? "not enough people are left to click the portal" : nullptr;
        }

        a.shortSince = {};
        players.resize(missing);
        std::string names;
        for (Player* player : players)
        {
            names += (names.empty() ? "" : ", ") + player->GetName();
            a.clickers.push_back({ player->GetGUID(), now, false });
        }

        SayToGroup(bot, SafeFormat(line, fmt::arg("player_name", names), fmt::arg("target_name", target->GetName())));
        ExtendGather(a, now, kPlayerAgainTimeout);
        ++a.asks;
        return nullptr;
    }

    // Gets the clicks at a ritual portal: sends the helper bots, asks the players. A reason to give up, or nullptr;
    // `portalFull` tells whether all the clicks are in.
    char const* GatherClicks(PendingAction& a, Player* bot, Player* target, Player* asker, GameObject* portal,
                             std::string const& line, Clock::time_point now)
    {
        if (now > a.stepDeadline)
            return a.playerClicks ? "nobody clicked the portal" : "the helpers did not get to the portal in time";

        SendHelpers(a, portal);
        TrackClickers(a, bot, target, portal, now);

        bool const wasFull = a.portalFull;
        a.portalFull = IsPortalFull(portal);

        // A click in the last moment still gets the time the core needs.
        if (a.portalFull && !wasFull)
            ExtendGather(a, now, kPortalFullTimeout);

        return a.portalFull ? nullptr : AskForClicks(a, bot, target, asker, portal, line, now);
    }

    // Takes over how to summon, and reserves the helpers: AI paused, standing still.
    void ApplySummonPlan(PendingAction& a, Plan const& plan)
    {
        a.spellId = plan.spellId;
        a.stone = plan.stone;
        a.standing = plan.standing;
        a.helpers = plan.helpers;
        a.playerClicks = plan.playerClicks;
        a.clickRange = plan.clickRange;
        a.portalFull = false;
        a.attempts = 0;

        for (ObjectGuid const& guid : a.helpers)
        {
            if (Player* helper = ObjectAccessor::FindPlayer(guid))
            {
                if (PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(helper))
                    ai->SetNextCheckDelay(kHoldMs);

                StopInPlace(helper);
            }
        }
    }

    // The standing portal expired or cannot be reached: goes on with a meeting stone or a new ritual when the bot can,
    // once (the new plan has no standing portal). False when it cannot.
    bool SummonWithoutStandingPortal(PendingAction& a, Player* bot, Player* target, Clock::time_point now)
    {
        if (!a.standing || CheckSummonTarget(bot, target) != Why::None)
            return false;

        // Free again first, or they count as busy.
        ReleaseHelpers(a);

        SummonScene scene = FindSummonScene(bot);
        scene.portal = nullptr;

        Plan plan;
        if (CheckSummonWay(bot, target, ObjectAccessor::FindPlayer(a.asker), scene, plan) != Why::None)
            return false;

        StopInPlace(bot);
        ApplySummonPlan(a, plan);
        a.deadline = now + ActionLimit(a.verb);
        Go(a, a.stone.IsEmpty() ? Step::RitualCast : Step::StoneUse, now);
        return true;
    }

    // One step of one action. True when it is finished, either way.
    bool Advance(PendingAction& a, Clock::time_point now)
    {
        Player* bot = ObjectAccessor::FindPlayer(a.bot);
        Player* asker = ObjectAccessor::FindPlayer(a.asker);
        auto fail = [&](std::string const& why) { return Finish(a, bot, false, why); };

        // Checked per kind: a trade, stone or buff needs the asker in person. A summon that is under way does not need
        // them at all (they may be on a loading screen), only its bot, its clickers and the one to summon.
        bool const summoning = KindOf(a.verb) == Kind::Summon && a.step != Step::Start;
        if (char const* why = summoning ? CheckBot(bot) : CheckPair(bot, asker))
            return fail(why);

        // Looked for before the helpers are checked: from here on only one of them is needed.
        if (summoning && a.step == Step::RitualGather)
        {
            if (GameObject* closet = FindCloset(a, bot))
            {
                a.stone = closet->GetGUID();
                a.attempts = 0;
                KeepOneHelper(a, bot);
                Go(a, Step::StoneUse, now);
            }
        }

        // The one to summon may be on a loading screen too; the steps that need them in the world wait for it.
        Player* target = nullptr;
        if (summoning)
        {
            ReplaceLostHelpers(a, bot);
            target = ObjectAccessor::FindConnectedPlayer(a.target);
            if (!target || !target->GetGroup() || target->GetGroup() != bot->GetGroup())
                return fail("the one to summon left the group or logged out");
        }
        else if (KindOf(a.verb) != Kind::Summon)
        {
            if (char const* why = CheckNearAsker(bot, asker))
                return fail(why);
        }

        // The time limit runs from the start, not from the request: the action may have waited its turn.
        if (a.step != Step::Start && now > a.deadline)
            return fail("took too long");

        // The bot's own strategies stay out of the way for the whole action (cast, walk and trade): they would follow
        // the master off mid-cast, or cast something else over it. The same for every helper. Renewed every tick,
        // released in Finish. Not absolute: a fight starting nearby wakes a bot (playerbots' reactions), and then the
        // action ends on the checks above.
        if (a.step != Step::Start)
        {
            if (PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(bot))
                ai->SetNextCheckDelay(kHoldMs);

            for (ObjectGuid const& guid : a.helpers)
                if (Player* helper = ObjectAccessor::FindPlayer(guid))
                    if (PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(helper))
                        ai->SetNextCheckDelay(kHoldMs);
        }

        if (now < a.waitUntil)
            return false;

        switch (a.step)
        {
            case Step::Start:
            {
                // Re-checked in full, helpers included: they are picked now, idle and near, and reserved here.
                Plan plan;
                if (char const* why = CheckVerb(bot, asker, a.verb, plan, a.arg))
                    return fail(why);

                Governor_NoteAction(a.bot, a.asker, VerbName(a.verb));
                ++g_stats.started;
                a.spellId = plan.spellId;
                a.itemGuid = plan.itemGuid;
                a.target = plan.target;
                a.deadline = now + ActionLimit(a.verb);

                if (PlayerbotAI* ai = PlayerbotsMgr::instance().GetPlayerbotAI(bot))
                    ai->SetNextCheckDelay(kHoldMs);

                StopInPlace(bot);

                Step next = Step::Cast;
                if (KindOf(a.verb) == Kind::Summon)
                {
                    ApplySummonPlan(a, plan);
                    next = a.stone.IsEmpty() ? Step::RitualCast : Step::StoneUse;
                }
                else if (!a.itemGuid.IsEmpty())
                    next = KindOf(a.verb) == Kind::TradeItem ? Step::OpenTrade : Step::UseItem;

                Go(a, next, now);
                return false;
            }

            case Step::Approach:
            {
                if (InRangeNow(bot, asker, a.approachRange))
                {
                    StopInPlace(bot);
                    Go(a, a.afterApproach, now);
                    return false;
                }

                if (now > a.stepDeadline)
                    return fail("could not reach them");

                if (!bot->IsWithinDistInMap(asker, std::max(a.approachRange, WalkRange()) + 10.0f))
                    return fail("they went too far away");

                // A follow, not a point: the asker may still be moving. Stopped as soon as the bot is in range.
                if (!a.followIssued || !bot->isMoving())
                {
                    bot->GetMotionMaster()->Clear();
                    bot->GetMotionMaster()->MoveFollow(asker, 1.5f, 0.0f, MOTION_SLOT_ACTIVE, false, false);
                    a.followIssued = true;
                    a.waitUntil = now + std::chrono::seconds(1);
                }

                return false;
            }

            case Step::Cast:
            {
                if (now > a.stepDeadline)
                    return fail("could not start the cast");

                char const* failure = nullptr;
                if (TryCast(a, bot, asker, now, failure) && failure)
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
                    Go(a, KindOf(a.verb) == Kind::TradeItem ? Step::OpenTrade : Step::UseItem, now);
                    return false;
                }

                // Interrupted (the bot was pushed or moved): one more try.
                if (++a.attempts >= kMaxCastAttempts)
                    return fail("the item was not made");

                Go(a, Step::Cast, now);
                return false;
            }

            case Step::OpenTrade:
            {
                if (now > a.stepDeadline)
                    return fail("could not open a trade");

                char const* failure = nullptr;
                if (NeedsApproach(a, bot, asker, TradeRange(), now, failure))
                    return failure ? fail(failure) : false;

                // The player opened a trade with the bot first (while it conjured, say): use it. The bot's side
                // accepts the request the way playerbots does, which opens the window on both clients.
                if (bot->GetTrader() == asker)
                {
                    a.ownsTrade = false;
                    WorldPacket begin(CMSG_BEGIN_TRADE, 0);
                    bot->GetSession()->HandleBeginTradeOpcode(begin);
                    Go(a, Step::PutItem, now);
                    return false;
                }

                if (bot->GetTradeData() || asker->GetTradeData())
                    return false;   // one of them is still trading with someone; wait

                WorldPacket packet(CMSG_INITIATE_TRADE, 8);
                packet << asker->GetGUID();
                bot->GetSession()->HandleInitiateTradeOpcode(packet);

                if (bot->GetTrader() != asker)
                    return fail("the trade would not open");

                a.ownsTrade = true;
                g_tradeOpened.erase(a.asker.GetRawValue());
                Go(a, Step::AwaitBegin, now);
                return false;
            }

            case Step::AwaitBegin:
            {
                if (bot->GetTrader() != asker)
                    return fail("the trade was declined");

                if (g_tradeOpened.erase(a.asker.GetRawValue()))
                {
                    Go(a, Step::PutItem, now);
                    return false;
                }

                return now > a.stepDeadline ? fail("the trade request was not answered") : false;
            }

            case Step::PutItem:
            {
                if (bot->GetTrader() != asker)
                    return fail("the trade was cancelled");

                Item* item = bot->GetItemByGuid(a.itemGuid);
                if (!item)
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

                Go(a, Step::AwaitComplete, now);
                return false;
            }

            case Step::AwaitComplete:
            {
                TradeData* trade = bot->GetTradeData();
                if (!trade)
                    return bot->GetItemByGuid(a.itemGuid) ? fail("the trade was cancelled") : Finish(a, bot, true, "");

                if (bot->GetTrader() != asker)
                    return fail("the trade was cancelled");

                if (now > a.stepDeadline)
                    return fail("the trade was not accepted in time");

                // The player changed the window (or accepted before the item went in), which clears the bot's accept.
                // Playerbots would accept again, but its AI is paused for the action, so the action does it.
                if (!trade->IsAccepted() && trade->GetItem(TradeSlots(0)) &&
                    trade->GetItem(TradeSlots(0))->GetGUID() == a.itemGuid)
                {
                    WorldPacket accept(CMSG_ACCEPT_TRADE, 4);
                    accept << uint32(0);
                    bot->GetSession()->HandleAcceptTradeOpcode(accept);
                    a.waitUntil = now + std::chrono::seconds(1);
                }

                return false;
            }

            case Step::UseItem:
            {
                if (now > a.stepDeadline)
                    return fail("could not use the stone");

                if (bot->IsNonMeleeSpellCast(false))
                    return false;

                Item* item = bot->GetItemByGuid(a.itemGuid);
                if (!item)
                    item = FindVerbItem(bot, a.verb);

                if (!item)
                    return fail("the stone is gone");

                SpellInfo const* use = sSpellMgr->GetSpellInfo(ItemUseSpell(item->GetTemplate()));
                if (!use)
                    return fail("the stone has no use spell");

                char const* failure = nullptr;
                if (NeedsApproach(a, bot, asker, SpellRange(bot, use), now, failure))
                    return failure ? fail(failure) : false;

                if (!ReadyToCast(bot, use) || bot->GetSpellHistory()->HasGlobalCooldown(use))
                {
                    a.waitUntil = now + kRetryMs;
                    return false;
                }

                SpellCastTargets targets;
                targets.SetUnitTarget(asker);
                bot->CastItemUseSpell(item, targets, 0, 0);

                uint32 const castMs = use->CalcCastTime(bot);
                Go(a, Step::UseWait, now);
                a.stepDeadline = now + std::chrono::milliseconds(castMs + 5000);
                a.waitUntil = now + std::chrono::milliseconds(castMs + 400);
                return false;
            }

            case Step::UseWait:
            {
                if (bot->IsNonMeleeSpellCast(false))
                    return now > a.stepDeadline ? fail("the cast never finished") : false;

                return HasSoulstone(asker) ? Finish(a, bot, true, "") : fail("the soulstone did not take");
            }

            case Step::RitualCast:
            {
                if (now > a.stepDeadline)
                    return fail("could not start the ritual");

                if (bot->IsNonMeleeSpellCast(false))
                    return false;

                SpellInfo const* info = sSpellMgr->GetSpellInfo(a.spellId);
                if (!info)
                    return fail("the spell is gone");

                if (!ReadyToCast(bot, info) || bot->GetSpellHistory()->HasGlobalCooldown(info))
                {
                    a.waitUntil = now + kRetryMs;
                    return false;
                }

                a.oldClosets.clear();
                for (GameObject* closet : FindStones(bot, kPortalRange * 2.0f, bot->GetGUID()))
                    a.oldClosets.push_back(closet->GetGUID());

                SpellCastResult const result = bot->CastSpell(bot, a.spellId, TRIGGERED_NONE);
                if (result != SPELL_CAST_OK)
                {
                    if (IsPassingFailure(result))
                        a.waitUntil = now + kRetryMs;
                    else if (++a.attempts >= kMaxCastAttempts)
                        return fail("the ritual would not start");
                    else
                        a.waitUntil = now + std::chrono::seconds(1);

                    return false;
                }

                Go(a, Step::RitualGather, now);
                a.waitUntil = now + std::chrono::milliseconds(500);
                return false;
            }

            case Step::RitualGather:
            {
                GameObject* portal = bot->GetGameObject(a.spellId);
                Spell* channel = bot->GetCurrentSpell(CURRENT_CHANNELED_SPELL);
                if (!portal || !channel || channel->m_spellInfo->Id != a.spellId)
                {
                    // The core ends the channel and removes the portal when the ritual completes, then casts the
                    // spell that makes the summoning portal: give it a moment before calling it a failure.
                    if (!a.ritualEnded)
                    {
                        a.ritualEnded = true;
                        a.waitUntil = now + std::chrono::seconds(2);
                        return false;
                    }

                    return fail("the ritual was interrupted");
                }

                GameObjectTemplate const* goInfo = portal->GetGOInfo();
                if (goInfo->type != GAMEOBJECT_TYPE_SUMMONING_RITUAL)
                    return fail("the ritual made no ritual portal");

                // As GameObject::Update does: the template names a spell that does not exist, the core casts 61993.
                a.closetSpell = goInfo->summoningRitual.spellId == 62330 ? 61993 : goInfo->summoningRitual.spellId;

                if (char const* why = GatherClicks(a, bot, target, asker, portal, g_ActionsSummonRitualLine, now))
                    return fail(why);

                a.waitUntil = now + std::chrono::milliseconds(500);
                return false;
            }

            case Step::StoneUse:
            {
                if (now > a.stepDeadline)
                    return fail("could not use the summoning stone");

                GameObject* stone = bot->GetMap()->GetGameObject(a.stone);
                if (!stone || !stone->isSpawned())
                    return SummonWithoutStandingPortal(a, bot, target, now) ? false
                                                                            : fail("the summoning stone is gone");

                // The bot goes there first; the one to summon may still be on a loading screen.
                if (!WalkToObject(bot, stone, stone->GetRelativeAngle(bot)))
                {
                    if (now > a.stepDeadline - kStoneUseTimeout + kWalkTimeout)
                        return SummonWithoutStandingPortal(a, bot, target, now)
                            ? false : fail("could not reach the summoning stone");

                    a.waitUntil = now + std::chrono::milliseconds(500);
                    return false;
                }

                if (!target->IsInWorld() || target->IsBeingTeleported())
                    return false;

                if (HasArrived(a, bot, target))
                    return Finish(a, bot, true, "");

                if (Why const why = CheckSummonTarget(bot, target); why != Why::None)
                    return fail(OllamaSummonWhyName(why));

                SpellInfo const* info = sSpellMgr->GetSpellInfo(kSpellMeetingStoneSummon);
                if (!info)
                    return fail("no meeting stone spell in the data");

                if (!ReadyToCast(bot, info) || bot->GetSpellHistory()->HasGlobalCooldown(info))
                {
                    a.waitUntil = now + kRetryMs;
                    return false;
                }

                // A meeting stone summons whoever its user has targeted.
                bot->SetSelection(target->GetGUID());
                Click(bot, stone);

                ++a.attempts;
                a.portalSeen = false;
                a.portalFull = false;
                ForgetClickers(a);
                Go(a, Step::StoneGather, now);
                if (a.playerClicks)
                    a.stepDeadline = now + kPlayerClickTimeout;

                a.waitUntil = now + std::chrono::milliseconds(500);
                return false;
            }

            case Step::StoneGather:
            {
                // Once the portal is full this runs on every tick, right after the map update in which the core sends
                // the request, so the request is seen before the player can answer it.
                if (a.portalFull && HasSummonWaiting(target))
                {
                    ReleaseHelpers(a);
                    if (OllamaIsBotPlayer(target))
                    {
                        Go(a, Step::Accept, now);
                        return AcceptForBot(a, bot, target, now);
                    }

                    // Accepting it is up to them.
                    SaySummonLine(bot, target);
                    return Finish(a, bot, true, "");
                }

                // Playerbots brought them over already, at the player's click: no need for the summon any more.
                if (HasArrived(a, bot, target))
                {
                    StopChannel(bot, StonePortalSpell());
                    ReleaseHelpers(a);
                    return Finish(a, bot, true, "");
                }

                GameObject* portal = bot->GetGameObject(StonePortalSpell());
                if (portal && portal->GetGoType() == GAMEOBJECT_TYPE_SUMMONING_RITUAL)
                {
                    // The core reads the target only when the portal completes.
                    if (bot->GetTarget() != a.target)
                        bot->SetSelection(a.target);

                    a.portalSeen = true;
                    if (char const* why = GatherClicks(a, bot, target, asker, portal, g_ActionsSummonClickLine, now))
                        return fail(why);

                    if (!a.portalFull)
                        a.waitUntil = now + std::chrono::milliseconds(500);

                    return false;
                }

                // Not there yet: the click's two channeled spells are each cast on a later update of the bot, which a
                // slow server can delay. A second click now would break them.
                Spell* channel = bot->GetCurrentSpell(CURRENT_CHANNELED_SPELL);
                if (channel && now <= a.stepDeadline &&
                    (channel->m_spellInfo->Id == kSpellMeetingStoneSummon ||
                     channel->m_spellInfo->Id == StonePortalSpell()))
                    return false;

                // No portal: the click did nothing, the channel broke, or the summon found the target on a loading
                // screen. One more try.
                if (a.attempts >= kMaxCastAttempts)
                    return fail(a.portalSeen ? "the summon did not go out" : "the summoning stone did nothing");

                Go(a, Step::StoneUse, now);
                a.waitUntil = now + std::chrono::seconds(1);
                return false;
            }

            case Step::Accept:
                return AcceptForBot(a, bot, target, now);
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

namespace
{
    constexpr std::size_t kMaxSummonNames = 4;

    // `word` stands alone in `text` (both lowercase), optionally with a plural s: "hs" is in "need hs" but not in
    // "this".
    bool HasWord(std::string const& text, std::string const& word)
    {
        auto isWordChar = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; };
        for (std::size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1))
        {
            if (at > 0 && isWordChar(text[at - 1]))
                continue;

            std::size_t end = at + word.size();
            if (end < text.size() && text[end] == 's')
                ++end;

            if (end >= text.size() || !isWordChar(text[end]))
                return true;
        }

        return false;
    }

    std::string ToLower(std::string text)
    {
        std::transform(text.begin(), text.end(), text.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text;
    }

    // The summon entries of the menu: one per group member the bot could summon right now (at most four), so the
    // model picks a real name. Whoever `message` names comes first, then the asker, so in a raid the limit never cuts
    // off the one asked for.
    uint32 SummonMenu(Player* bot, Player* asker, std::string const& message, std::string* list,
                      std::vector<std::string>* offeredNames)
    {
        if (g_ActionsTextSummon.empty())
            return 0;

        if (!Governor_ActionReady(bot->GetGUID(), asker->GetGUID(), VerbName(Verb::Summon), CooldownFor(Verb::Summon)))
            return 0;

        Group* group = bot->GetGroup();
        if (!group)
            return 0;

        std::vector<Player*> members = { asker };
        for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
            if (Player* member = ref->GetSource())
                if (member != asker)
                    members.push_back(member);

        std::string const words = ToLower(message);
        std::stable_partition(members.begin(), members.end(), [&words](Player* member)
        {
            return HasWord(words, ToLower(member->GetName()));
        });

        std::optional<SummonScene> scene;
        std::size_t names = 0;
        for (Player* member : members)
        {
            if (names >= kMaxSummonNames)
                break;

            if (CheckSummonTarget(bot, member, asker) != Why::None)
                continue;

            if (!scene)
                scene = FindSummonScene(bot);

            Plan plan;
            if (CheckSummonWay(bot, member, asker, *scene, plan) != Why::None)
                continue;

            std::string const text = member == asker
                ? SafeFormat(g_ActionsTextSummonSelf, fmt::arg("target_name", member->GetName()))
                : SafeFormat(g_ActionsTextSummon, fmt::arg("target_name", member->GetName()));
            if (text.empty())
                continue;

            ++names;
            if (!list)
                break;

            if (!list->empty())
                *list += "; ";

            *list += fmt::format("[do:summon {}] {}", member->GetName(), text);
            if (offeredNames)
                offeredNames->push_back(member->GetName());
        }

        if (!names)
            return 0;

        return VerbBit(Verb::Summon);
    }

    // The verbs out of `wanted` this bot can offer the asker right now, as a VerbBit mask. `list`, when given, gets the
    // menu text, and `summonNames` the names in it. `message` is the line it answers (SummonMenu).
    uint32 BuildMenu(Player* bot, Player* asker, uint32 wanted, std::string const& message = std::string(),
                     std::string* list = nullptr, std::vector<std::string>* summonNames = nullptr)
    {
        if (CheckPair(bot, asker) || IsBotBusy(bot->GetGUID()))
            return 0;

        EnsureTable();

        uint32 mask = 0;
        for (Verb verb : AllVerbs)
        {
            if (!(wanted & VerbBit(verb)))
                continue;

            if (verb == Verb::Summon)
            {
                mask |= SummonMenu(bot, asker, message, list, summonNames);
                continue;
            }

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

            mask |= VerbBit(verb);
            if (!list)
                continue;

            if (!list->empty())
                *list += "; ";

            *list += fmt::format("[do:{}] {}", VerbName(verb), text);
        }

        return mask;
    }

    // Why the summon that `message` asks for is not possible, and whom it is about (`about`, empty when it is about
    // nobody in particular). None when it is possible, or when the reason is not known.
    // It is about the group member the message names, else the asker for "me". Without either, about the first one a
    // summon would make sense for.
    Why FindSummonWhy(Player* bot, Player* asker, std::string const& message, std::vector<std::string> const& offered,
                      std::string& about)
    {
        about.clear();
        Group* group = bot->GetGroup();
        if (!group || group != asker->GetGroup())
            return Why::None;

        std::string const text = ToLower(message);
        std::vector<std::pair<ObjectGuid, std::string>> named;
        for (Group::MemberSlot const& slot : group->GetMemberSlots())
            // The bot's own name is how it is addressed.
            if (slot.guid != bot->GetGUID() && HasWord(text, ToLower(slot.name)))
                named.emplace_back(slot.guid, slot.name);

        if (named.empty() && (HasWord(text, "me") || HasWord(text, "us")))
            named.emplace_back(asker->GetGUID(), asker->GetName());

        // Someone named is on the menu, or nobody is named and the menu has anyone.
        auto isOffered = [&offered](auto const& member)
        {
            return std::find(offered.begin(), offered.end(), member.second) != offered.end();
        };
        if (named.empty() ? !offered.empty() : std::any_of(named.begin(), named.end(), isOffered))
            return Why::None;

        if (!bot->IsAlive())
            return Why::Dead;

        if (bot->IsInCombat())
            return Why::Combat;

        if (IsCarried(bot))
            return Why::Travel;

        if (CheckPair(bot, asker))
            return Why::None;

        if (IsBotBusy(bot->GetGUID()))
            return Why::Busy;

        // Who it is about comes first: a cooldown is no reason to wait when they are here already.
        Player* target = nullptr;
        if (!named.empty())
        {
            // With several names ("Bob can you get Carl summoned"), rather the one who is not close by.
            Why first = Why::None;
            for (auto const& [guid, name] : named)
            {
                Player* member = ObjectAccessor::FindConnectedPlayer(guid);
                Why const why = CheckSummonTarget(bot, member, asker);
                if (first == Why::None || first == Why::TargetNear)
                {
                    first = why;
                    about = name;
                    target = member;
                }

                if (why == Why::None)
                    break;
            }

            if (first != Why::None)
                return first;
        }
        else
        {
            Why first = Why::NobodyFar;
            std::string firstAbout;
            auto consider = [&](Player* member)
            {
                if (target || !member || member == bot)
                    return;

                Why const why = CheckSummonTarget(bot, member, asker);
                if (why == Why::None)
                    target = member;
                // Someone close by does not matter, whatever keeps them. On a loading screen there is no map to ask.
                else if (first == Why::NobodyFar && (!member->IsInWorld() || !IsNear(bot, member)))
                {
                    first = why;
                    firstAbout = member->GetName();
                }
            };

            consider(asker);
            for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
                consider(ref->GetSource());

            if (!target)
            {
                about = firstAbout;
                return first;
            }

            about = target->GetName();
        }

        if (!Governor_ActionReady(bot->GetGUID(), asker->GetGUID(), VerbName(Verb::Summon), CooldownFor(Verb::Summon)))
            return Why::Cooldown;

        Plan plan;
        return CheckSummonWay(bot, target, asker, FindSummonScene(bot), plan);
    }

    // When the message asks for a summon that is not on the bot's menu: a line with the actual reason, or the model
    // makes one up. "" otherwise.
    std::string NoSummonLine(Player* bot, Player* asker, std::string const& message,
                             std::vector<std::string> const& offered)
    {
        if (g_ActionsTextSummon.empty() || g_ActionsTextSummonNone.empty())
            return "";

        if (!(OllamaActions_MessageVerbs(message) & VerbBit(Verb::Summon)))
            return "";

        std::string about;
        Why const why = FindSummonWhy(bot, asker, message, offered, about);
        std::string const& text = g_ActionsSummonWhy[static_cast<std::size_t>(why)];
        if (why == Why::None || text.empty())
            return "";

        std::string const reason = SafeFormat(text, fmt::arg("target_name", about),
                                              fmt::arg("player_name", asker->GetName()));
        std::string const line = SafeFormat(g_ActionsTextSummonNone, fmt::arg("reason", reason));
        return line.empty() || IsSpace(line.front()) ? line : " " + line;
    }
}

std::string OllamaActions_BuildPromptSection(Player* bot, Player* asker, ChatChannelSourceLocal source,
                                             std::string const& message, OllamaActionOffer* offer)
{
    if (offer)
        *offer = OllamaActionOffer{};

    // Checked first, before any config or queue: a bot's own say reaches the prompt builder from a map thread (see
    // CLAUDE.md), and that is neither a party/raid/whisper line nor a real speaker.
    if (source != SRC_PARTY_LOCAL && source != SRC_RAID_LOCAL && source != SRC_WHISPER_LOCAL)
        return "";

    if (!OllamaIsRealPlayer(asker))
        return "";

    if (!g_ActionsEnable || g_ActionsPromptTemplate.empty())
        return "";

    std::string list;
    std::vector<std::string> summonNames;
    uint32 const mask = BuildMenu(bot, asker, ~0u, message, &list, &summonNames);
    std::string const noSummon = NoSummonLine(bot, asker, message, summonNames);
    if (!mask)
        return noSummon;

    std::string section = SafeFormat(g_ActionsPromptTemplate, fmt::arg("bot_actions", list),
                                     fmt::arg("player_name", asker->GetName()), fmt::arg("bot_name", bot->GetName()));

    // It is appended straight after the rest of the prompt; keep it from running into the last sentence.
    if (!section.empty() && !IsSpace(section.front()))
        section.insert(section.begin(), ' ');

    if (offer)
    {
        offer->verbs = mask;
        offer->summonNames = std::move(summonNames);
    }

    return section + noSummon;
}

uint32_t OllamaActions_MessageVerbs(std::string const& message)
{
    if (!g_ActionsEnable)
        return 0;

    EnsureTable();

    std::string const text = ToLower(message);
    uint32 mask = 0;
    for (Verb verb : AllVerbs)
        for (std::string const& word : g_table.keywords[VerbIndex(verb)])
            if (HasWord(text, word))
            {
                mask |= VerbBit(verb);
                break;
            }

    return mask;
}

bool OllamaActions_CanOffer(Player* bot, Player* asker, uint32_t verbs)
{
    if (!verbs || !g_ActionsEnable || !OllamaIsRealPlayer(asker))
        return false;

    return BuildMenu(bot, asker, verbs) != 0;
}

bool OllamaActions_Request(Player* bot, Player* asker, std::string const& verbName, std::string const& arg,
                           OllamaActionOffer const& offer, bool fromCommand, std::string& reason)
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

    Verb const verb = ParseVerb(verbName);
    if (verb == Verb::None)
        return reject("unknown verb");

    // A tag counts only for a verb the prompt offered, and only while the menu would still list it. The .ollama
    // action test path skips these rules (it also runs with Actions.Enable off).
    if (!fromCommand)
    {
        if (!g_ActionsEnable)
            return reject("actions are off");

        if (!(offer.verbs & VerbBit(verb)))
            return reject("not on the menu the bot was given");

        if (VerbText(verb).empty())
            return reject("taken off the menu");
    }

    if (char const* why = CheckPair(bot, asker))
        return reject(why);

    // The same for the name: the model may write that of a group member who was not on the menu.
    if (!fromCommand && verb == Verb::Summon)
    {
        Player* target = FindGroupMember(bot, asker, arg);
        if (!target || std::find(offer.summonNames.begin(), offer.summonNames.end(), target->GetName()) ==
                           offer.summonNames.end())
            return reject("that name was not on the menu the bot was given");
    }

    auto const queued = g_queues.find(bot->GetGUID().GetRawValue());
    std::size_t const waiting = queued != g_queues.end() ? queued->second.size() : 0;
    if (!fromCommand && IsBotBusy(bot->GetGUID()))
        return reject("the bot is busy with another action");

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
    if (char const* why = CheckVerb(bot, asker, verb, plan, arg))
        return reject(why);

    PendingAction action;
    action.id = g_nextActionId++;
    action.verb = verb;
    action.bot = bot->GetGUID();
    action.asker = asker->GetGUID();
    action.arg = arg;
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

        // A bot that is a helper in another bot's ritual starts nothing of its own until that ends.
        bool const helping = !queue.empty() && queue.front().step == Step::Start &&
                             IsHelping(queue.front().bot);
        if (!queue.empty() && !helping && Advance(queue.front(), now))
            queue.pop_front();

        it = queue.empty() ? g_queues.erase(it) : std::next(it);
    }
}

bool OllamaActions_IsClicking()
{
    return g_clicking;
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
