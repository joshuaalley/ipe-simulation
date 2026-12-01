"""
Stress test Phase 7 institutions & power:
- upgrade requires Phase 5 monetary state
- WTO membership + bound tariffs + rules dividend (friction cut)
- defection (tariff above binding) -> loses dividend, no welfare penalty
- hegemon provision: cost to hegemon, friction stays normal; withhold: global friction up
- the hegemon's bill is a share of the average country's welfare, the same
  whoever leads, so it weighs most on a small hegemon (never below zero)
- goods-based side payments
- hegemonic challenge under the game's challenge_rule (a majority of the
  countries by default, or cumulative welfare); reserve currency moves
- global crisis mitigated by hegemon provision + WTO breadth
- save/restore; dashboard renders
"""
import contextlib, copy, io, sys, json, traceback
import matplotlib
matplotlib.use("Agg")

import engine
from engine import (
    IPESimulation, best_autarky,
    PHASE2_COUNTRIES, PHASE2_GOODS, PHASE3_FIRMS,
    WTO_DIVIDEND, HEGEMON_PROVISION_COST, HEGEMON_WITHHOLD_PENALTY,
    BASE_FX_FRICTION,
)

PASS, FAIL = [], []
def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print(f"  PASS  {name}")
    else:
        FAIL.append((name, detail))
        print(f"  FAIL  {name} -- {detail}")

BAL_DEC = {
    "Brazos":  {"production": {"labor":   {"cloth": 50, "wine": 50, "machinery": 50},
                               "capital": {"cloth": 50, "wine": 50, "machinery": 50}}, "tariffs": {}},
    "Bosque":  {"production": {"labor":   {"cloth": 30, "wine": 15, "machinery": 15},
                               "capital": {"cloth": 10, "wine": 8,  "machinery": 7}}, "tariffs": {}},
    "Llano":  {"production": {"labor":   {"cloth": 25, "wine": 50, "machinery": 25},
                               "capital": {"cloth": 20, "wine": 35, "machinery": 25}}, "tariffs": {}},
    "Trinity":  {"production": {"labor":   {"cloth": 30, "wine": 30, "machinery": 60},
                               "capital": {"cloth": 40, "wine": 40, "machinery": 120}}, "tariffs": {}},
    "Pecos":  {"production": {"labor":   {"cloth": 10, "wine": 15, "machinery": 25},
                               "capital": {"cloth": 20, "wine": 30, "machinery": 70}}, "tariffs": {}},
    "Sabine": {"production": {"labor":   {"cloth": 50, "wine": 35, "machinery": 15},
                               "capital": {"cloth": 15, "wine": 12, "machinery": 8}}, "tariffs": {}},
}

def safe_md():
    return {c: {"fx_regime": "managed", "capital_controls": False,
                "independent_monetary": True, "money_supply_growth": 0.0}
            for c in PHASE2_COUNTRIES}

def fd(sim, scale=30):
    return {fid: {"scale": scale, "relocate_to": None, "export": False}
            for fid in sim.firms}

def fresh_phase7():
    sim = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    firms = {fid: PHASE3_FIRMS[fid] for fid in
             ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10"]}
    sim.upgrade_to_phase3(firms)
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim))
    sim.phase = 4
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim))
    sim.award_reserve_currency()
    sim.upgrade_to_phase5()
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=safe_md())
    sim.upgrade_to_phase6(); sim.upgrade_to_phase7()
    return sim

def run6(sim, trades=None, inst=None, sidep=None):
    return sim.run_round(BAL_DEC, trades or [], firm_decisions=fd(sim),
                         monetary_decisions=safe_md(),
                         institutional_decisions=inst, side_payments=sidep)


# ───────────────────────────────────────────────────────────────
def test_upgrade_guard():
    print("\n[1] upgrade guard + init")
    sim = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    firms = {fid: PHASE3_FIRMS[fid] for fid in ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10"]}
    sim.upgrade_to_phase3(firms)
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim))
    sim.award_reserve_currency()
    try:
        sim.upgrade_to_phase6(); sim.upgrade_to_phase7()  # phase 5 not done
        check("  requires phase 5 first", False, "no error")
    except ValueError:
        check("  requires phase 5 first", True)
    sim.upgrade_to_phase5()
    sim.upgrade_to_phase6(); sim.upgrade_to_phase7()
    check("  phase == 7", sim.phase == 7)
    check("  hegemon = reserve holder", sim.hegemon == sim.reserve_currency_holder)
    check("  hegemon provides by default", sim.hegemon_provides is True)


# ───────────────────────────────────────────────────────────────
def test_wto_dividend():
    print("\n[2] WTO dividend cuts friction between members")
    sim = fresh_phase7()
    rc = sim.hegemon
    non_rc = [c for c in sim.countries if c != rc]
    a, b = non_rc[0], non_rc[1]
    # Baseline (not members), hegemon provides: friction stays normal
    sim.hegemon_provides = True
    d_nonmember = sim._institutional_friction_delta(a, b, set())
    check("  non-members: a hegemon that provides leaves friction alone",
          abs(d_nonmember) < 1e-9, f"got {d_nonmember}")
    # Both members, no defection
    sim.join_wto(a, b)
    d_member = sim._institutional_friction_delta(a, b, set())
    check("  members get the WTO dividend",
          abs(d_member + WTO_DIVIDEND) < 1e-9, f"got {d_member}")
    # If one defected, no dividend
    d_def = sim._institutional_friction_delta(a, b, {a})
    check("  defector loses dividend", abs(d_def) < 1e-9, f"got {d_def}")


# ───────────────────────────────────────────────────────────────
def test_wto_pays_in_real_trades():
    print("\n[2b] the WTO dividend pays in real trades, whatever the hegemon does")
    base = fresh_phase7()
    rc = base.hegemon
    a, b = [c for c in base.countries if c != rc][:2]
    swap = [(a, b, "cloth", 3, "wine", 3)]

    def played(provides, member, trades=swap):
        s = copy.deepcopy(base)
        s.hegemon_provides = provides
        with contextlib.redirect_stdout(io.StringIO()):
            if member:
                s.join_wto(a, b, rc)
            return run6(s, trades=trades)

    for provides, off, on in ((True, BASE_FX_FRICTION, 0.0),
                              (False, BASE_FX_FRICTION + HEGEMON_WITHHOLD_PENALTY,
                               BASE_FX_FRICTION + HEGEMON_WITHHOLD_PENALTY - WTO_DIVIDEND)):
        out, inn = played(provides, False), played(provides, True)
        label = "provides" if provides else "withholds"
        check(f"  hegemon {label}: members pay {on:.0%}, non-members {off:.0%}",
              abs(out["trades_executed"][0]["fx_friction"] - off) < 1e-9
              and abs(inn["trades_executed"][0]["fx_friction"] - on) < 1e-9,
              f'{out["trades_executed"][0]["fx_friction"]} {inn["trades_executed"][0]["fx_friction"]}')
        check(f"  ...and joining raises their welfare",
              inn["results"][a]["welfare"] > out["results"][a]["welfare"]
              and inn["results"][b]["welfare"] > out["results"][b]["welfare"])
    withheld = played(False, False, swap + [(b, rc, "cloth", 3, "wine", 3)])
    given = played(True, False, swap + [(b, rc, "cloth", 3, "wine", 3)])
    check("  withholding costs the countries that trade",
          all(given["results"][c]["welfare"] > withheld["results"][c]["welfare"] for c in (a, b)))
    check("  a trade with the reserve holder stays free while the hegemon provides",
          given["trades_executed"][1]["fx_friction"] == 0.0)


# ───────────────────────────────────────────────────────────────
def test_defection_flagged():
    print("\n[3] binding defection detected")
    sim = fresh_phase7()
    sim.join_wto("Bosque")
    sim.bind_tariff("Bosque", "cloth", 0.10)
    # Bosque applies a 30% tariff on cloth -> defection
    dec = {k: {kk: (dict(vv) if isinstance(vv, dict) else vv) for kk, vv in v.items()}
           for k, v in BAL_DEC.items()}
    dec["Bosque"]["tariffs"] = {"Trinity": {"cloth": 0.30}}
    r = sim.run_round(dec, [], firm_decisions=fd(sim),
                      monetary_decisions=safe_md())
    check("  Bosque flagged as defector",
          "Bosque" in r["defected"], f"got {r['defected']}")
    check("  defection counter incremented",
          sim.countries["Bosque"]["defections"] == 1)
    # Within binding -> no defection
    dec["Bosque"]["tariffs"] = {"Trinity": {"cloth": 0.05}}
    r2 = sim.run_round(dec, [], firm_decisions=fd(sim), monetary_decisions=safe_md())
    check("  within binding -> no defection", "Bosque" not in r2["defected"])


# ───────────────────────────────────────────────────────────────
def test_hegemon_provision():
    print("\n[4] hegemon provision cost + global friction")
    sim = fresh_phase7()
    heg = sim.hegemon
    # Provide
    sim.set_hegemon_provision(True)
    r = run6(sim)
    inst = r["results"][heg]["institutions"]
    check("  hegemon pays provision cost", inst["hegemon_cost"] > 0)
    # Friction delta when providing is negative for a generic pair
    non = [c for c in sim.countries if c != heg]
    d_prov = sim._institutional_friction_delta(non[0], non[1], set())
    # Withhold
    sim.set_hegemon_provision(False)
    d_with = sim._institutional_friction_delta(non[0], non[1], set())
    check("  withholding raises friction vs providing", d_with > d_prov,
          f"prov={d_prov}, with={d_with}")
    r2 = run6(sim)
    check("  withholding hegemon pays no cost",
          r2["results"][heg]["institutions"]["hegemon_cost"] == 0.0)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def test_hegemon_bill_by_size():
    print("\n[4b] the bill is a share of the AVERAGE country's welfare, whoever leads")
    base = quiet(fresh_phase7)
    size = {c: best_autarky(base.countries[c], base.goods, base.phase)["welfare"]
            for c in base.countries}
    small, big = min(size, key=size.get), max(size, key=size.get)
    runs = {}
    for heg in (small, big):
        for provides in (True, False):
            s = copy.deepcopy(base)
            s.hegemon, s.hegemon_provides = heg, provides
            runs[heg, provides] = quiet(run6, s)
    # run6 has no trades, so providing changes no one's welfare but the
    # hegemon's: the withheld round shows each country's welfare before the bill.
    w = {c: runs[small, False]["results"][c]["welfare"] for c in base.countries}
    check("  (no trades: the others' welfare is the same either way)",
          all(abs(runs[small, True]["results"][c]["welfare"] - w[c]) < 1e-9
              for c in base.countries if c != small))
    bill = HEGEMON_PROVISION_COST * sum(w.values()) / len(w)
    cost = {h: runs[h, True]["results"][h]["institutions"]["hegemon_cost"]
            for h in (small, big)}
    check(f"  the bill is {HEGEMON_PROVISION_COST:.0%} of the average country's welfare",
          abs(cost[small] - bill) < 1e-9, f"{cost[small]} vs {bill}")
    check("  ...the same bill whichever country leads",
          abs(cost[small] - cost[big]) < 1e-9, str(cost))
    check("  ...so it takes a bigger share of a small hegemon's welfare",
          cost[small] / w[small] > 2 * cost[big] / w[big],
          f"{cost[small] / w[small]:.1%} vs {cost[big] / w[big]:.1%}")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s = copy.deepcopy(base)
        s.hegemon = small
        run6(s)
        s.print_results()
    check("  the results say what leading cost",
          f"(cost it {bill:.1f} welfare)" in out.getvalue(), out.getvalue()[-400:])

    # A bill bigger than the hegemon's whole welfare stops at zero.
    saved = engine.HEGEMON_PROVISION_COST
    try:
        engine.HEGEMON_PROVISION_COST = 10.0
        s = copy.deepcopy(base)
        s.hegemon = small
        r = quiet(run6, s)
        res = r["results"][small]
        check("  the bill never takes the hegemon below zero",
              res["welfare"] >= 0.0
              and abs(res["institutions"]["hegemon_cost"] - w[small]) < 1e-9,
              f"welfare {res['welfare']}, cost {res['institutions']['hegemon_cost']}")
    finally:
        engine.HEGEMON_PROVISION_COST = saved


# ───────────────────────────────────────────────────────────────
def test_side_payments():
    print("\n[5] goods-based side payments")
    sim = fresh_phase7()
    # Trinity ships Bosque 20 machinery
    r = run6(sim, sidep=[("Trinity", "Bosque", "machinery", 20)])
    check("  side payment logged",
          any("side payment" in line for line in r["side_payment_log"]),
          f"got {r['side_payment_log']}")
    # Bosque's machinery consumption rose
    check("  recipient machinery up",
          r["results"]["Bosque"]["consumption"]["machinery"] > 0)
    # Oversized payment fails gracefully
    r2 = run6(sim, sidep=[("Bosque", "Trinity", "machinery", 99999)])
    check("  oversize side payment fails",
          any("FAILED" in line for line in r2["side_payment_log"]))


# ───────────────────────────────────────────────────────────────
def test_hegemonic_challenge():
    print("\n[6] hegemonic challenge under the game's challenge rule")
    sim = fresh_phase7()
    heg = sim.hegemon
    cum = sim._cumulative_welfare()
    # Build a coalition of everyone except hegemon -> must outweigh hegemon alone
    challenger = max((c for c in sim.countries if c != heg), key=lambda c: cum[c])
    backers = [c for c in sim.countries if c not in (heg, challenger)]
    ok = sim.challenge_hegemon(challenger, backers=backers)
    check("  all-but-hegemon coalition wins", ok)
    check("  hegemon transferred", sim.hegemon == challenger)
    check("  reserve currency moved", sim.reserve_currency_holder == challenger)

    # A lone weak challenger fails
    sim2 = fresh_phase7()
    cum2 = sim2._cumulative_welfare()
    weak = min(sim2.countries, key=lambda c: cum2[c])
    if weak == sim2.hegemon:
        weak = sorted(sim2.countries, key=lambda c: cum2[c])[1]
    ok2 = sim2.challenge_hegemon(weak, backers=[])
    check("  lone weak challenger fails", not ok2)
    check("  hegemon unchanged after failed challenge",
          sim2.hegemon == sim2.reserve_currency_holder)

    # One giant economy and many small ones: the two rules disagree.
    base = fresh_phase7()
    heg = base.hegemon
    rest = [c for c in base.countries if c != heg]
    giant, small = rest[0], rest[1:]
    need = len(base.countries) // 2 + 1
    split = {c: 10.0 for c in base.countries}
    split[giant] = 1000.0

    def tried(rule, challenger, backers):
        s = copy.deepcopy(base)
        s.challenge_rule = rule
        s._cumulative_welfare = lambda: dict(split)
        with contextlib.redirect_stdout(io.StringIO()):
            ok = s.challenge_hegemon(challenger, backers=backers)
        return ok, s

    check("  majority is the default rule", base.challenge_rule == "majority")
    ok, s = tried("majority", giant, [])
    check("  majority: the giant alone fails, however big", not ok and s.hegemon == heg)
    ok, s = tried("majority", small[0], small[1:need])
    check("  majority: small countries that are a majority win",
          ok and s.hegemon == small[0] and s.reserve_currency_holder == small[0])
    ok, s = tried("welfare", giant, [])
    check("  welfare: the giant alone wins on size", ok and s.hegemon == giant)
    ok, s = tried("welfare", small[0], small[1:need])
    check("  welfare: a majority of small countries is outweighed", not ok and s.hegemon == heg)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        base.print_institutions_dashboard()
        s.print_institutions_dashboard()
    check("  the dashboard states the game's own rule",
          "majority of the countries" in out.getvalue()
          and "outweighs the rest of the world" in out.getvalue(), out.getvalue()[-300:])
    s = copy.deepcopy(base)
    s.challenge_rule = "coinflip"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            s.challenge_hegemon(giant, backers=small)
        check("  an unknown rule is refused", False, "no error")
    except ValueError as e:
        check("  an unknown rule is refused, nothing moves",
              "coinflip" in str(e) and s.hegemon == heg)


def test_one_prize():
    print("\n[6b] the reserve currency and the hegemony are one prize")
    sim = quiet(fresh_phase7)
    heg = sim.hegemon
    others = [c for c in sim.countries if c != heg]
    ch = others[0]
    quiet(sim.run_round, BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=safe_md(),
          reserve_challenge={c: ch for c in others})
    check("  a challenge on the round form moves both, after the round",
          sim.hegemon == ch and sim.reserve_currency_holder == ch,
          f"hegemon {sim.hegemon}, reserve {sim.reserve_currency_holder}")
    s2 = quiet(fresh_phase7)
    s2.hegemon = None                                   # as if they had come apart
    quiet(s2.award_reserve_currency)
    check("  awarding the reserve currency in Phase 7 hands over the hegemony too",
          s2.hegemon == s2.reserve_currency_holder is not None)


# ───────────────────────────────────────────────────────────────
def test_global_crisis():
    print("\n[6.5] global crisis mitigation")
    # No mitigation: withhold + no WTO
    sim = fresh_phase7()
    sim.set_hegemon_provision(False)
    sim.inject_global_crisis(0.20)
    r = run6(sim)
    cf_bad = r["global_crisis_factor"]
    check("  withhold+no-WTO: full-ish pain (factor ~0.80)",
          abs(cf_bad - 0.80) < 0.01, f"got {cf_bad}")

    # Mitigated: provide + all WTO
    sim2 = fresh_phase7()
    sim2.set_hegemon_provision(True)
    sim2.join_wto(*sim2.countries)
    sim2.inject_global_crisis(0.20)
    r2 = run6(sim2)
    cf_good = r2["global_crisis_factor"]
    # 0.20 * 0.5 (provide) * (1 - 0.5*1.0 wto) = 0.05 -> factor 0.95
    check("  provide+full-WTO softens (factor ~0.95)",
          abs(cf_good - 0.95) < 0.01, f"got {cf_good}")
    check("  crisis is one-shot (cleared after round)",
          sim2._pending_global_crisis is None)
    s0 = fresh_phase7()
    told = io.StringIO()
    with contextlib.redirect_stdout(told):
        s0.inject_global_crisis(0.20)
    check("  the announcement doesn't tell students what softens it",
          "provision" not in told.getvalue().lower() and "wto" not in told.getvalue().lower()
          and "hegemon" not in told.getvalue().lower(), told.getvalue())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sim2.inject_global_crisis(0.20)                 # an unguarded cell, next class
    check("  a second crisis isn't scheduled, and the output says where the first was",
          sim2._pending_global_crisis is None
          and f"before Round {r2['round']}" in out.getvalue(), out.getvalue())
    back = IPESimulation.from_state(json.loads(json.dumps(sim2.get_state())))
    s3 = fresh_phase7()
    with contextlib.redirect_stdout(io.StringIO()):
        back.inject_global_crisis(0.20)
        s3.inject_global_crisis(0.30, description="Oil shock")
        s3.inject_global_crisis(0.50)                   # same round, before it plays
        kept = s3._pending_global_crisis
        sim2.inject_global_crisis(0.10, again=True)
    check("  ...after save and restore, and within a round; a crisis of its own name counts",
          back._pending_global_crisis is None and kept == 0.30
          and s3._shocks_before[0].startswith("Global crisis: Oil shock"))
    check("  again=True schedules a deliberate second crisis",
          sim2._pending_global_crisis == 0.10)


# ───────────────────────────────────────────────────────────────
def test_save_restore():
    print("\n[7] save/restore Phase 6")
    sim = fresh_phase7()
    sim.join_wto("Bosque", "Trinity")
    sim.bind_tariff("Bosque", "cloth", 0.10)
    sim.set_hegemon_provision(False)
    run6(sim)
    state = json.loads(json.dumps(sim.get_state()))
    sim2 = IPESimulation.from_state(state)
    check("  phase preserved", sim2.phase == 7)
    check("  hegemon preserved", sim2.hegemon == sim.hegemon)
    check("  provision flag preserved", sim2.hegemon_provides == sim.hegemon_provides)
    check("  WTO membership preserved", sim2.countries["Bosque"]["wto_member"])
    check("  bindings preserved",
          sim2.countries["Bosque"]["bound_tariffs"].get("cloth") == 0.10)
    run6(sim2)
    check("  continues after restore", sim2.round_num == sim.round_num + 1)


# ───────────────────────────────────────────────────────────────
def test_display():
    print("\n[8] dashboards render")
    sim = fresh_phase7()
    sim.join_wto("Bosque", "Trinity")
    sim.bind_tariff("Bosque", "cloth", 0.10)
    run6(sim)
    try:
        sim.print_results()
        check("  print_results works in Phase 6", True)
    except Exception as e:
        check("  print_results works in Phase 6", False, str(e))
    try:
        sim.print_institutions_dashboard()
        check("  institutions dashboard works", True)
    except Exception as e:
        check("  institutions dashboard works", False, str(e))


def main():
    for t in [test_upgrade_guard, test_wto_dividend, test_wto_pays_in_real_trades,
              test_defection_flagged,
              test_hegemon_provision, test_hegemon_bill_by_size, test_side_payments,
              test_hegemonic_challenge, test_one_prize, test_global_crisis,
              test_save_restore, test_display]:
        try:
            t()
        except Exception:
            print(f"  EXCEPTION in {t.__name__}:")
            traceback.print_exc()
            FAIL.append((t.__name__, "exception"))
    print(f"\n{'='*60}")
    print(f"  PASSED: {len(PASS)}   FAILED: {len(FAIL)}")
    if FAIL:
        for name, detail in FAIL:
            print(f"   - {name}: {detail}")
        sys.exit(1)
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
