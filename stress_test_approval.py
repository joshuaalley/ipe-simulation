"""
Stress test the political-approval ledger.

The point of approval is that protection has a political payoff, so the
Block 4 thesis -- "protection can be terrible for the country and still win
the politics" -- is playable rather than merely asserted. These checks pin
down both halves: protection must still COST welfare, and must still BUY
approval, and a country that ignores its losers must eventually lose office.
"""
import contextlib
import io
import json
import sys
import traceback

import matplotlib
matplotlib.use("Agg")

from engine import (
    IPESimulation,
    PHASE1_COUNTRIES, PHASE1_GOODS,
    PHASE2_COUNTRIES, PHASE2_GOODS,
    APPROVAL_START, APPROVAL_CRISIS_FLOOR, APPROVAL_CRISIS_ROUNDS,
    APPROVAL_COMPENSATION, COMPENSATION_MAX_SHARE, COMPENSATION_DEADWEIGHT,
    POPULIST_ROUNDS,
)

PASS, FAIL = [], []
C = ["Bosque", "Llano", "Sabine", "Trinity"]
PROD = {"Bosque": {"cloth": 50, "wine": 10}, "Llano": {"cloth": 20, "wine": 80},
        "Sabine": {"cloth": 30, "wine": 70}, "Trinity": {"cloth": 90, "wine": 30}}
SWAPS = [("Bosque", "Llano", "cloth", 25, "wine", 30),
         ("Trinity", "Sabine", "cloth", 30, "wine", 35)]


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print(f"  PASS  {name}")
    else:
        FAIL.append((name, detail))
        print(f"  FAIL  {name} -- {detail}")


def play(tariff, rounds=20, side_payments=None, quiet=True, compensation=None):
    """Everyone runs the same flat tariff for `rounds` rounds."""
    sim = IPESimulation({c: PHASE1_COUNTRIES[c] for c in C},
                        PHASE1_GOODS, phase=1)
    fell = []
    buf = io.StringIO()
    with (contextlib.redirect_stdout(buf) if quiet
          else contextlib.nullcontext()):
        for _ in range(rounds):
            tar = {c: {p: {g: tariff for g in PHASE1_GOODS}
                       for p in C if p != c} for c in C}
            dec = {c: {"production": PROD[c], "tariffs": tar[c]} for c in C}
            for c, share in (compensation or {}).items():
                dec[c]["compensation"] = share
            sim.run_round(dec, SWAPS, side_payments=side_payments or [])
            fell += sim.history[-1].get("governments_fallen", [])
    return sim, fell


def final(sim):
    r = sim.history[-1]["results"]
    return ({n: r[n]["approval"]["approval"] for n in C},
            sum(r[n]["welfare"] for n in C))


def test_seeded_and_separate():
    print("\n[1] approval exists, and never touches welfare")
    sim = IPESimulation({c: PHASE1_COUNTRIES[c] for c in C},
                        PHASE1_GOODS, phase=1)
    check("  every country seeded at the start value",
          all(sim.countries[c]["approval"] == APPROVAL_START for c in C))

    # identical rounds, one with tariffs one without: welfare must differ in
    # the direction economics predicts, and approval must move independently
    open_sim, _ = play(0.0, rounds=1)
    prot_sim, _ = play(0.30, rounds=1)
    _, w_open = final(open_sim)
    _, w_prot = final(prot_sim)
    check("  protection still destroys welfare", w_prot < w_open,
          f"open {w_open:.1f} vs protected {w_prot:.1f}")
    r = open_sim.history[-1]["results"]["Bosque"]
    check("  approval is reported as its own ledger",
          isinstance(r.get("approval"), dict) and "protection" in r["approval"])
    check("  welfare is not the approval score",
          r["welfare"] != r["approval"]["approval"])


def test_protection_buys_approval():
    print("\n[2] protection costs welfare and buys approval")
    rows = []
    for t in (0.0, 0.10, 0.20, 0.40):
        sim, _ = play(t)
        appr, w = final(sim)
        rows.append((t, w, sum(appr.values()) / len(C)))
    welfares = [w for _, w, _ in rows]
    approvals = [a for _, _, a in rows]
    check("  welfare falls monotonically as tariffs rise",
          all(welfares[i] > welfares[i + 1] for i in range(len(welfares) - 1)),
          str([round(w, 1) for w in welfares]))
    check("  approval rises monotonically as tariffs rise",
          all(approvals[i] < approvals[i + 1] for i in range(len(approvals) - 1)),
          str([round(a, 1) for a in approvals]))


def test_openness_topples_a_government():
    print("\n[3] unmanaged openness eventually costs a government")
    _, fell_open = play(0.0)
    check("  free trade topples someone over a full term", bool(fell_open),
          "nobody fell under 0% tariffs")
    _, fell_prot = play(0.20)
    check("  moderate protection prevents it", not fell_prot,
          f"fell anyway: {fell_prot}")


def test_backlash_is_endogenous():
    print("\n[4] the fall imposes protection, without the instructor")
    sim, fell = play(0.0)
    check("  a government fell", bool(fell))
    if fell:
        victim = fell[0]
        k = next((i for i, rd in enumerate(sim.history)
                  if victim in rd.get("governments_fallen", [])), None)
        check("  the fall is recorded on the round", k is not None)
        after = sim.history[k + 1]["results"][victim]["approval"]
        check("  a tariff floor governs the victim's next round",
              after.get("populist") and after.get("tariff_floor", 0) > 0, str(after))
        check("  the new government starts fresh",
              sim.history[k]["results"][victim]["approval"]["approval"]
              > APPROVAL_CRISIS_FLOOR)


def test_populist_term():
    print("\n[13] a populist government serves its term, then steps down")
    import classroom
    tar = {c: {p: {g: 0.0 for g in PHASE1_GOODS} for p in C if p != c} for c in C}
    dec = {c: {"production": PROD[c], "tariffs": tar[c]} for c in C}

    def fresh():
        return IPESimulation({c: PHASE1_COUNTRIES[c] for c in C}, PHASE1_GOODS, phase=1)

    def run(sim, n):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = [sim.run_round(dec, SWAPS) for _ in range(n)]
        return got, out.getvalue()

    # Bosque imports wine from Llano; what it charges on it is its floor, if any.
    levied = lambda r: next(t["tariff_exporter"] for t in r["trades_executed"]
                            if t["exporter"] == "Bosque")
    populist = lambda r, c="Bosque": r["results"][c]["approval"].get("populist")

    sim = fresh()            # polling at zero: ends this round below 30
    sim.countries["Bosque"].update(approval=0.0,
                                   low_approval_rounds=APPROVAL_CRISIS_ROUNDS - 1)
    r, out = run(sim, 4)
    check("  one round below 30 brings the fall",
          APPROVAL_CRISIS_ROUNDS == 1 and r[0]["governments_fallen"] == ["Bosque"]
          and "approval fell below 30" in out)
    check("  ...and the populists aren't in office until the next round",
          not populist(r[0]) and levied(r[0]) == 0.0)
    check(f"  they govern the next {POPULIST_ROUNDS} rounds, floor and all",
          POPULIST_ROUNDS == 2 and all(populist(x) and levied(x) == 0.20 for x in r[1:3]),
          str([(populist(x), levied(x)) for x in r]))
    check("  the board counts down: 1 round left, then 0",
          [x["results"]["Bosque"]["approval"]["populist_rounds_left"] for x in r[1:3]]
          == [1, 0])
    check("  ...and the last one says they step down",
          r[2]["populist_ended"] == ["Bosque"]
          and r[2]["results"]["Bosque"]["approval"]["populist_ends"]
          and "steps down" in out)
    check("  then the floor and the MNC tax minimum are gone",
          not populist(r[3]) and levied(r[3]) == 0.0
          and sim.countries["Bosque"]["tariff_floor"] == 0.0
          and sim.countries["Bosque"]["mnc_tax_rate"] == 0.0
          and "populist_rounds_left" not in sim.countries["Bosque"])
    check("  the scoreboard shows it",
          ("populist", classroom.NEGATIVE) in classroom._badges(r[1]["results"]["Bosque"])
          and ("populist ends", classroom.MUTED)
          in classroom._badges(r[2]["results"]["Bosque"]))

    # The same term when the instructor imposes it; longer, or open-ended, on request
    for rounds, expect in ((POPULIST_ROUNDS, [True, True, False]),
                           (3, [True, True, True, False]), (None, [True] * 5)):
        sim = fresh()
        with contextlib.redirect_stdout(io.StringIO()):
            if rounds == POPULIST_ROUNDS:
                sim.inject_populist_backlash("Bosque")
            else:
                sim.inject_populist_backlash("Bosque", rounds=rounds)
        r, _ = run(sim, len(expect))
        check(f"  imposed by hand, rounds={rounds}: in office {sum(expect)} round(s)",
              [bool(populist(x)) for x in r] == expect,
              str([populist(x) for x in r]))
    try:
        fresh().inject_populist_backlash("Bosque", rounds=0)
        check("  a term of 0 rounds is refused", False)
    except ValueError:
        check("  a term of 0 rounds is refused", True)

    sim = fresh()            # lifted early by hand: no step-down later
    with contextlib.redirect_stdout(io.StringIO()):
        sim.inject_populist_backlash("Bosque")
        sim.run_round(dec, SWAPS)
        sim.inject_shock("Reform", {"Bosque": {"tariff_floor": 0.0, "mnc_tax_rate": 0.0}})
    r, _ = run(sim, 2)
    check("  lifted early by hand: no countdown left, no step-down announced",
          not any(populist(x) for x in r) and all(x["populist_ended"] == [] for x in r)
          and "populist_rounds_left" not in sim.countries["Bosque"])

    # Saved mid-term: the count carries; a save from before the count is dated
    sim = fresh()
    sim.countries["Bosque"].update(approval=0.0,
                                   low_approval_rounds=APPROVAL_CRISIS_ROUNDS - 1)
    run(sim, 2)                                       # the fall, then round 1 of 2
    state = json.loads(json.dumps(sim.get_state()))
    with contextlib.redirect_stdout(io.StringIO()):
        back = IPESimulation.from_state(state)
    check("  save/restore mid-term keeps the count",
          back.countries["Bosque"]["populist_rounds_left"] == 1)
    r, _ = run(back, 2)
    check("  ...and the government steps down on schedule",
          populist(r[0]) and not populist(r[1]))
    old = json.loads(json.dumps(sim.get_state()))
    old.pop("populist_terms")
    old["countries"]["Bosque"].pop("populist_rounds_left")
    old["countries"]["Llano"].update(tariff_floor=0.15)   # imposed by hand, unrecorded
    with contextlib.redirect_stdout(io.StringIO()):
        dated = IPESimulation.from_state(old)
    check("  an older save counts the term from the recorded fall",
          dated.countries["Bosque"].get("populist_rounds_left") == 1)
    check("  ...and a hand-imposed floor with no record stays until lifted",
          "populist_rounds_left" not in dated.countries["Llano"])


def test_compensation_helps():
    print("\n[5] compensating the losers buys political peace")
    plain, _ = play(0.0, rounds=8)
    comp, _ = play(0.0, rounds=8,
                   side_payments=[("Trinity", "Sabine", "cloth", 10)])
    a_plain, _ = final(plain)
    a_comp, _ = final(comp)
    check("  side payments raise the recipient's approval",
          a_comp["Sabine"] > a_plain["Sabine"],
          f"plain {a_plain['Sabine']:.1f} vs compensated {a_comp['Sabine']:.1f}")


def test_paying_your_own_losers():
    print("\n[5b] a country can compensate its own losers")
    plain, _ = play(0.0, rounds=1)
    comp, _ = play(0.0, rounds=1, compensation={"Sabine": 0.10})
    a_plain, a_comp = final(plain)[0], final(comp)[0]
    got = a_comp["Sabine"] - a_plain["Sabine"]
    check("  10% compensation buys about 2.5 approval",
          abs(got - APPROVAL_COMPENSATION * 0.10) < 0.2, f"got {got:+.2f}")
    w_plain = plain.history[-1]["results"]["Sabine"]["welfare"]
    w_comp = comp.history[-1]["results"]["Sabine"]["welfare"]
    want = 1 - COMPENSATION_DEADWEIGHT * 0.10
    check("  ...and costs 2% of welfare (the deadweight on the transfer)",
          abs(w_comp / w_plain - want) < 1e-9, f"ratio {w_comp / w_plain:.4f}")
    check("  recorded on the round",
          comp.history[-1]["results"]["Sabine"]["compensation"]["share"] == 0.10)
    # ...and it is cheaper per approval point than closing the border
    tariff, _ = play(0.20, rounds=1)
    a_tar = final(tariff)[0]["Sabine"] - a_plain["Sabine"]
    w_tar = tariff.history[-1]["results"]["Sabine"]["welfare"]
    check("  compensation costs less welfare per approval point than a 20% tariff",
          (w_plain - w_comp) / max(got, 1e-9) < (w_plain - w_tar) / max(a_tar, 1e-9),
          f"compensation {got:+.2f} approval for {w_plain - w_comp:.2f} welfare; "
          f"tariff {a_tar:+.2f} for {w_plain - w_tar:.2f}")


def test_compensation_cap_is_enforced():
    print("\n[5c] the compensation cap is enforced")
    for bad in (COMPENSATION_MAX_SHARE + 0.05, -0.05):
        try:
            play(0.0, rounds=1, compensation={"Sabine": bad})
            check(f"  {bad:+.2f} is rejected", False, "no error")
        except ValueError as e:
            check(f"  {bad:+.2f} is rejected", "compensation" in str(e), str(e)[:80])


def test_side_payments_are_net_and_move_goods():
    print("\n[5d] side payments: goods move from Phase 1, and swaps buy nothing")
    plain, _ = play(0.0, rounds=1)
    swap, _ = play(0.0, rounds=1, side_payments=[("Trinity", "Sabine", "cloth", 10),
                                                 ("Sabine", "Trinity", "cloth", 10)])
    a_plain, a_swap = final(plain)[0], final(swap)[0]
    check("  swapping the same goods back and forth buys no approval",
          abs(a_swap["Sabine"] - a_plain["Sabine"]) < 1e-9
          and abs(a_swap["Trinity"] - a_plain["Trinity"]) < 1e-9,
          f"Sabine {a_swap['Sabine']:.2f} vs {a_plain['Sabine']:.2f}")
    paid, _ = play(0.0, rounds=1, side_payments=[("Trinity", "Sabine", "cloth", 10)])
    a_paid = final(paid)[0]
    check("  a one-way payment still does", a_paid["Sabine"] > a_plain["Sabine"] + 1.0)
    r = paid.history[-1]
    moved = (r["results"]["Sabine"]["consumption"]["cloth"]
             - plain.history[-1]["results"]["Sabine"]["consumption"]["cloth"])
    check("  and the goods actually move before Phase 7", abs(moved - 10) < 1e-6,
          f"cloth moved {moved:.2f}")
    check("  the transfer is logged",
          any("side payment" in l for l in r.get("side_payment_log", [])))


def test_survives_upgrade_and_restore():
    print("\n[6] approval survives phase upgrades and save/restore")
    sim, _ = play(0.30, rounds=4)
    before = {c: sim.countries[c]["approval"] for c in C}
    with contextlib.redirect_stdout(io.StringIO()):
        sim.upgrade_to_phase2({c: PHASE2_COUNTRIES[c] for c in C}, PHASE2_GOODS)
    after = {c: sim.countries[c]["approval"] for c in C}
    check("  carried across the Phase 2 upgrade", before == after,
          f"{before} -> {after}")

    state = sim.get_state()
    with contextlib.redirect_stdout(io.StringIO()):
        fresh = IPESimulation.from_state(state)
    check("  survives save/restore",
          {c: fresh.countries[c]["approval"] for c in C} == after,
          str({c: fresh.countries[c].get("approval") for c in C}))


def test_bounds():
    print("\n[7] approval stays inside 0-100")
    for t in (0.0, 0.9):
        sim, _ = play(t, rounds=25)
        vals = [sim.countries[c]["approval"] for c in C]
        check(f"  bounded at tariff {t:.0%}",
              all(0.0 <= v <= 100.0 for v in vals),
              str([round(v, 1) for v in vals]))


def test_phase_change_rebases_prosperity():
    print("\n[12] a new phase re-bases the prosperity baseline")
    import contextlib as _cl, io as _io
    from engine import PHASE2_COUNTRIES, PHASE2_GOODS
    sim, _ = play(0.0, rounds=2, quiet=True)
    names = list(sim.countries)
    with _cl.redirect_stdout(_io.StringIO()):
        sim.upgrade_to_phase2({c: PHASE2_COUNTRIES[c] for c in names}, PHASE2_GOODS)
    bal = {n: {"production": {
        "labor": {g: PHASE2_COUNTRIES[n]["labor"] / 3 for g in PHASE2_GOODS},
        "capital": {g: PHASE2_COUNTRIES[n]["capital"] / 3 for g in PHASE2_GOODS}}}
        for n in names}
    with _cl.redirect_stdout(_io.StringIO()):
        first = sim.run_round(bal, [])
        second = sim.run_round(bal, [])
    check("  first round of a phase: no prosperity term (the model changed)",
          all(first["results"][n]["approval"]["prosperity"] == 0.0 for n in names),
          str({n: first["results"][n]["approval"]["prosperity"] for n in names}))
    check("  second round: prosperity compares like with like again",
          all(abs(second["results"][n]["approval"]["prosperity"]) < 1e-9
              for n in names))   # same decisions both rounds -> no change


def test_collapse_costs_its_full_weight():
    print("\n[12b] a boom is capped, a collapse is not")
    sim = IPESimulation({c: PHASE1_COUNTRIES[c] for c in C}, PHASE1_GOODS, phase=1)
    base = {c: {"production": PROD[c]} for c in C}
    with contextlib.redirect_stdout(io.StringIO()):
        sim.run_round(dict(base, Bosque={"production": {"cloth": 59, "wine": 1}}), [])
        boom = sim.run_round(base, [])                          # Bosque's welfare nearly triples
        bust = sim.run_round(dict(base, Bosque={"production": {"cloth": 60, "wine": 0}}), [])
    up = boom["results"]["Bosque"]["approval"]["prosperity"]
    down = bust["results"]["Bosque"]["approval"]["prosperity"]
    check("  a boom adds at most 15 points", abs(up - 15.0) < 1e-9, str(up))
    check("  welfare falling to zero costs the full 35 points", abs(down + 35.0) < 1e-9, str(down))
    check("  ...which brings down a government a capped loss would have spared",
          bust["results"]["Bosque"]["welfare"] == 0.0
          and "Bosque" in (bust.get("governments_fallen") or []),
          str(bust["results"]["Bosque"]["approval"]))


def test_tariff_wall_is_what_was_applied():
    print("\n[13] the tariff wall records the round's own tariffs")
    dec = {c: {"production": PROD[c], "tariffs": {}} for c in C}

    def game():
        return IPESimulation({c: PHASE1_COUNTRIES[c] for c in C}, PHASE1_GOODS, phase=1)

    with contextlib.redirect_stdout(io.StringIO()):
        sim = game()
        sim.countries["Llano"]["approval"] = 0.0
        fell = sim.run_round(dec, [])
        after = sim.run_round(dec, [])
    check("  a government that falls doesn't back-date its tariff floor",
          fell["governments_fallen"] == ["Llano"] and "Llano" not in fell["tariff_wall"],
          str(fell["tariff_wall"]))
    check("  ...the floor shows from the round it applies",
          after["tariff_wall"]["Llano"]["Bosque"]["cloth"] == 0.2, str(after["tariff_wall"]))
    with contextlib.redirect_stdout(io.StringIO()):
        sim = game()
        sim.inject_populist_backlash("Llano", rounds=1)
        last = sim.run_round(dec, [])
    check("  a government stepping down still counts for its last round",
          last["populist_ended"] == ["Llano"] and last["tariff_wall"]["Llano"]["Bosque"]["cloth"] == 0.2,
          str(last["tariff_wall"]))


def main():
    for t in [test_seeded_and_separate, test_protection_buys_approval,
              test_paying_your_own_losers, test_compensation_cap_is_enforced,
              test_side_payments_are_net_and_move_goods,
              test_openness_topples_a_government, test_backlash_is_endogenous,
              test_compensation_helps, test_survives_upgrade_and_restore,
              test_bounds, test_phase_change_rebases_prosperity,
              test_collapse_costs_its_full_weight,
              test_populist_term, test_tariff_wall_is_what_was_applied]:
        try:
            t()
        except Exception:
            print(f"  EXCEPTION in {t.__name__}:")
            traceback.print_exc()
            FAIL.append((t.__name__, "exception"))
    print(f"\n{'=' * 60}")
    print(f"  PASSED: {len(PASS)}")
    print(f"  FAILED: {len(FAIL)}")
    if FAIL:
        for name, detail in FAIL:
            print(f"   - {name}: {detail}")
        sys.exit(1)
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
