// 2591 雷·神天明闪。依据 https://github.com/twangrbag/DeepSeer/issues/11
// https://github.com/twangrbag/DeepSeer/issues/9 附件第 11 局：26、29 回合未击败，
// 第五技能满 PP 出手后仍为 5；30 回合击败对手，剩 4。两席分别检验先手和后手。
#include "scenario_harness.h"
#include <entities/pet_factory.h>

namespace {
void check_pp(int side, bool first, bool defeat, int initial) {
    using Action = BattleFsm::ActionType;
    // 不装魂印和套装，只考察技能本身。对手使用不改变雷伊体力或 PP 的充电。
    auto lei = scenario::make_pet(4946, "雷伊", {38537, 29456, 29455, 38536, 38538},
                                  first ? 600 : 200, 450, 1400);
    auto foe = scenario::make_pet(1, "对手", {20006, 10004, 10004, 10004, 10004},
                                  400, 1, defeat ? 2 : 60000);
    lei.skills[4].must_hit = 1;
    auto left = scenario::make_party(lei), right = scenario::make_party(foe);
    if (side) std::swap(left, right);
    scenario::ScenarioBattle battle(left, right, {}, {}, {}, true);
    battle.start();
    auto& bar = battle.pet(side).skills;
    CHECK_EQ(bar[4].maxPP, 5, "满 PP 前提");
    bar[4].pp = initial;
    bar[1].pp -= 3;
    const int other = bar[1].pp;
    battle.ctx().seed_rng(42);
    battle.submit_operation(side, Action::SELECT_SKILL, 4);
    battle.submit_operation(1 - side, Action::SELECT_SKILL, 0);
    battle.drive();
    CHECK_EQ(battle.ctx().is_second_mover(side), !first, "实际出手顺序");
    CHECK_EQ(battle.pet(1 - side).hp <= 0, defeat, "实际击败结果");
    CHECK_EQ(bar[4].pp, initial - int(defeat), "未击败则回补本次消耗的 PP");
    CHECK_EQ(bar[1].pp, other + int(!defeat), "其他技能只在未击败时恢复一点");
    if (!defeat && initial == 5) {
        for (int slot : {4, 0}) {
            battle.submit_operation(side, Action::SELECT_SKILL, slot);
            battle.submit_operation(1 - side, Action::NONE, -1);
            battle.drive();
            CHECK_EQ(bar[4].pp, 5, "再次出招后保持满 PP");
            CHECK_EQ(bar[1].pp, other + 2, "连用两次只补两点，换招后不再补");
        }
    }
}
}

int main() {
    REQUIRE(PetFactory::initialize_runtime_data());
    for (int side : {0, 1})
        for (bool first : {true, false})
            for (bool defeat : {false, true})
                for (int initial : {5, 4, 1}) check_pp(side, first, defeat, initial);
}
