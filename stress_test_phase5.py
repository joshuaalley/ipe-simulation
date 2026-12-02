"""
Stress test Phase 5 monetary mechanics:
- upgrade requires reserve currency holder
- monetary decision validation (regimes, discrete money growth, union consistency)
- graduated trilemma stress: peg + open + PRINTING overreaches; any 2-of-3 safe;
  warning at stress=1, crisis at stress=2
- money-supply decay
- FX friction (reserve = 0, union = 0, peg-peg = 0, baseline, warning bump)
- host-currency firm profits (real = nominal * host depreciation), except
  an exporter's, which is paid in world prices
- manual speculative attack, monetary shock, capital flight
- monetary unions: shared state, formation (FX index weighted by size),
  dissolution
- save/restore; dashboard + plot render
- what each choice buys: printing's stimulus, a weak currency's import cost,
  controls' cost to foreign firms; 'managed' = float; the open-peg exposure;
  no attack without a clear target; capital flight works in Phase 5
- tightening by 5% and 10% to climb back after a crisis; a weak currency
  pays exporters in proportion to what they export
- reserve-currency challenges: a majority of the countries, not size, decides
  by default ("welfare" lets size decide); settled after the round; the
  hegemony follows from Phase 7
"""
import copy, contextlib, io, sys, json, traceback
import matplotlib
matplotlib.use("Agg")

from engine import (
    IPESimulation, best_autarky,
    PHASE2_COUNTRIES, PHASE2_GOODS, PHASE3_FIRMS,
    PHASE5_MONEY_GROWTH_CHOICES,
    WARNING_DEVALUATION, CRISIS_DEVALUATION, CRISIS_WELFARE_HIT,
    BASE_FX_FRICTION, WARNING_FRICTION_BUMP,
    STIMULUS_PER_POINT, WEAK_FX_IMPORT_COST, WEAK_FX_WELFARE_DRAG,
    WEAK_FX_EXPORT_GAIN, CONTROLS_FIRM_CUT, UNION_EXIT_APPROVAL_COST,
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
                               "capital": {"cloth": 50, "wine": 50, "machinery": 50}}},
    "Bosque":  {"production": {"labor":   {"cloth": 30, "wine": 15, "machinery": 15},
                               "capital": {"cloth": 10, "wine": 8,  "machinery": 7}}},
    "Llano":  {"production": {"labor":   {"cloth": 25, "wine": 50, "machinery": 25},
                               "capital": {"cloth": 20, "wine": 35, "machinery": 25}}},
    "Trinity":  {"production": {"labor":   {"cloth": 30, "wine": 30, "machinery": 60},
                               "capital": {"cloth": 40, "wine": 40, "machinery": 120}}},
    "Pecos":  {"production": {"labor":   {"cloth": 10, "wine": 15, "machinery": 25},
                               "capital": {"cloth": 20, "wine": 30, "machinery": 70}}},
    "Sabine": {"production": {"labor":   {"cloth": 50, "wine": 35, "machinery": 15},
                               "capital": {"cloth": 15, "wine": 12, "machinery": 8}}},
}

def base_md():
    """Default safe monetary decision (float, open, 0% = follow the anchor)."""
    return {c: {"fx_regime": "float", "capital_controls": False,
                "money_supply_growth": 0.0}
            for c in PHASE2_COUNTRIES}


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

def fd(sim, scale=30):
    return {fid: {"scale": scale, "relocate_to": None, "export": False}
            for fid in sim.firms}

def fresh_phase5():
    sim = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    firms = {fid: PHASE3_FIRMS[fid] for fid in
             ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10"]}
    sim.upgrade_to_phase3(firms)
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim))   # Phase 3 round (history)
    sim.phase = 4
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim))   # Phase 4 round
    sim.award_reserve_currency()
    sim.upgrade_to_phase5()
    return sim


# ───────────────────────────────────────────────────────────────
# 1. Upgrade guard + initialization
# ───────────────────────────────────────────────────────────────
def test_upgrade():
    print("\n[1] upgrade_to_phase5 guard + init")
    sim = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    firms = {fid: PHASE3_FIRMS[fid] for fid in ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10"]}
    sim.upgrade_to_phase3(firms)
    try:
        sim.upgrade_to_phase5()  # no reserve currency yet
        check("  upgrade requires reserve currency", False, "no error")
    except ValueError:
        check("  upgrade requires reserve currency", True)

    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim))
    sim.award_reserve_currency()
    sim.upgrade_to_phase5()
    check("  phase == 5", sim.phase == 5)
    check("  countries have currency", all(
        "currency" in sim.countries[c] for c in sim.countries))
    check("  default dep factor 1.0", all(
        sim.countries[c]["depreciation_factor"] == 1.0 for c in sim.countries))
    check("  reserve holder set", sim.reserve_currency_holder is not None)


# ───────────────────────────────────────────────────────────────
# 2. Validation
# ───────────────────────────────────────────────────────────────
def test_validation():
    print("\n[2] monetary decision validation")
    sim = fresh_phase5()
    md = base_md()
    md["Brazos"]["money_supply_growth"] = 0.07  # not in discrete set
    try:
        sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
        check("  bad money growth rejected", False, "no error")
    except ValueError:
        check("  bad money growth rejected", True)

    md = base_md()
    md["Brazos"]["fx_regime"] = "crawling"  # invalid
    try:
        sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
        check("  bad regime rejected", False, "no error")
    except ValueError:
        check("  bad regime rejected", True)
    check("  round_num not advanced on failure", sim.round_num == 2)


# ───────────────────────────────────────────────────────────────
# 3. Trilemma: 2-of-3 safe; graduated stress to crisis
# ───────────────────────────────────────────────────────────────
def test_trilemma_graduated():
    print("\n[3] graduated trilemma stress")
    sim = fresh_phase5()

    # Safe: peg + capital controls + printing (controls give up open capital)
    md = base_md()
    md["Bosque"] = {"fx_regime": "peg", "capital_controls": True,
                    "money_supply_growth": 0.05}
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    check("  peg + controls + print -> no stress",
          r["results"]["Bosque"]["monetary"]["stress"] == 0)
    check("  peg + controls + print -> no warning",
          not r["results"]["Bosque"]["monetary"]["warning"])

    # Safe: peg + open capital + 0% (following the anchor gives up autonomy)
    md = base_md()
    md["Llano"] = {"fx_regime": "peg", "capital_controls": False,
                   "money_supply_growth": 0.0}
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    check("  peg + open + 0% (follow the anchor) -> no stress",
          r["results"]["Llano"]["monetary"]["stress"] == 0
          and not r["results"]["Llano"]["monetary"]["warning"])

    # Overreach: peg + open capital + printing
    g = 0.05
    over = base_md()
    over["Bosque"] = {"fx_regime": "peg", "capital_controls": False,
                      "money_supply_growth": g}
    dep0 = sim._mon("Bosque")["depreciation_factor"]
    r1 = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=over)
    m1 = r1["results"]["Bosque"]["monetary"]
    check("  overreach round 1 -> warning", m1["warning"] and not m1["crisis"])
    want1 = dep0 * WARNING_DEVALUATION * (1 - g)
    check("  warning devalued 10% (on top of the printing)",
          abs(m1["depreciation_factor"] - want1) < 1e-6,
          f"got {m1['depreciation_factor']}, want {want1}")
    check("  stress now 1", m1["stress"] == 1)

    # Second consecutive overreach -> full crisis
    r2 = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=over)
    m2 = r2["results"]["Bosque"]["monetary"]
    check("  overreach round 2 -> crisis", m2["crisis"])
    want2 = want1 * CRISIS_DEVALUATION * (1 - g)
    check("  crisis compounds devaluation",
          abs(m2["depreciation_factor"] - want2) < 1e-6,
          f"got {m2['depreciation_factor']}, want {want2}")
    check("  stress reset after crisis", m2["stress"] == 0)
    check("  crisis welfare loss recorded", m2["crisis_welfare_loss"] > 0)

    # Back off: float, stop printing -> stress stays 0, no new crisis
    safe = base_md()
    safe["Bosque"] = {"fx_regime": "float", "capital_controls": False,
                      "money_supply_growth": 0.0}
    r3 = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=safe)
    m3 = r3["results"]["Bosque"]["monetary"]
    check("  backing off -> no crisis", not m3["crisis"] and not m3["warning"])


# ───────────────────────────────────────────────────────────────
# 4. Money supply decay
# ───────────────────────────────────────────────────────────────
def test_money_decay():
    print("\n[4] money-supply growth depreciates currency")
    sim = fresh_phase5()
    md = base_md()
    md["Pecos"] = {"fx_regime": "float", "capital_controls": False,
                   "money_supply_growth": 0.10}
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    dep = r["results"]["Pecos"]["monetary"]["depreciation_factor"]
    check("  10% money growth -> dep factor 0.90", abs(dep - 0.90) < 1e-6, f"got {dep}")
    # Another round compounds
    r2 = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    dep2 = r2["results"]["Pecos"]["monetary"]["depreciation_factor"]
    check("  compounds to ~0.81", abs(dep2 - 0.81) < 1e-6, f"got {dep2}")


# ───────────────────────────────────────────────────────────────
# 5. FX friction
# ───────────────────────────────────────────────────────────────
def test_fx_friction():
    print("\n[5] FX friction rules")
    sim = fresh_phase5()
    rc = sim.reserve_currency_holder
    # Pick two non-reserve countries for a baseline-friction trade
    non_rc = [c for c in sim.countries if c != rc]
    a, b = non_rc[0], non_rc[1]
    f_base = sim._compute_fx_friction(a, b)
    check("  cross-currency baseline friction = 2%",
          abs(f_base - BASE_FX_FRICTION) < 1e-9, f"got {f_base}")
    # Reserve involved -> 0
    f_rc = sim._compute_fx_friction(rc, a)
    check("  reserve-involved friction = 0", f_rc == 0.0, f"got {f_rc}")
    # Same union -> 0
    sim.form_monetary_union(a, b, name="TestUnion")
    f_union = sim._compute_fx_friction(a, b)
    check("  same-union friction = 0", f_union == 0.0, f"got {f_union}")
    sim.dissolve_monetary_union("TestUnion")
    # Warning bump
    sim._mon(a)["warning_active"] = True
    f_warn = sim._compute_fx_friction(a, b)
    check("  warning bump adds friction",
          abs(f_warn - (BASE_FX_FRICTION + WARNING_FRICTION_BUMP)) < 1e-9,
          f"got {f_warn}")


# ───────────────────────────────────────────────────────────────
# 6. Host-currency firm profits
# ───────────────────────────────────────────────────────────────
def test_host_currency_profits():
    print("\n[6] firm profits accrue in host currency")
    sim = fresh_phase5()
    # Depreciate Bosque (F1's host) via money printing
    md = base_md()
    md["Bosque"] = {"fx_regime": "float", "capital_controls": False,
                    "money_supply_growth": 0.10}
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    f1 = r["firms"]["F1"]
    # F1 nominal profit = 21 (HIGH cloth at scale 30); host dep = 0.90
    check("  F1 nominal profit unchanged (21)", abs(f1["profit_nominal"] - 21.0) < 0.01,
          f"got {f1['profit_nominal']}")
    check("  F1 real profit = nominal * 0.90 = 18.9",
          abs(f1["profit"] - 18.9) < 0.01, f"got {f1['profit']}")
    # A firm in a stable host (Trinity, F7) keeps full value
    f7 = r["firms"]["F7"]
    check("  F7 (stable host) real == nominal",
          abs(f7["profit"] - f7["profit_nominal"]) < 0.01,
          f"nominal={f7['profit_nominal']}, real={f7['profit']}")


# ───────────────────────────────────────────────────────────────
# 7. Manual triggers
# ───────────────────────────────────────────────────────────────
def test_manual_triggers():
    print("\n[7] manual instructor triggers")
    sim = fresh_phase5()
    dep_before = sim.countries["Llano"]["depreciation_factor"]
    sim.inject_speculative_attack("Llano")
    check("  attack devalues immediately",
          abs(sim.countries["Llano"]["depreciation_factor"]
              - dep_before * CRISIS_DEVALUATION) < 1e-6)
    # Next round should record the crisis welfare hit
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=base_md())
    check("  forced attack delivers welfare hit next round",
          r["results"]["Llano"]["monetary"]["crisis"])

    # Monetary shock
    sim.inject_monetary_shock("Sabine", 0.10)
    check("  monetary shock set growth", sim._mon("Sabine")["money_supply_growth"] == 0.10)
    try:
        sim.inject_monetary_shock("Sabine", 0.07)  # invalid
        check("  invalid money growth rejected", False, "no error")
    except ValueError:
        check("  invalid money growth rejected", True)

    # Capital flight
    dep_b = sim.countries["Pecos"]["depreciation_factor"]
    sim.inject_capital_flight("Pecos", severity=0.5)
    check("  capital flight halves dep factor",
          abs(sim.countries["Pecos"]["depreciation_factor"] - dep_b * 0.5) < 1e-6)


# ───────────────────────────────────────────────────────────────
# 8. Monetary unions
# ───────────────────────────────────────────────────────────────
def test_monetary_union():
    print("\n[8] monetary unions")
    sim = fresh_phase5()
    sim.form_monetary_union("Bosque", "Pecos", name="BP")
    check("  members tagged with union",
          sim.countries["Bosque"]["union_id"] == "BP"
          and sim.countries["Pecos"]["union_id"] == "BP")
    check("  union shares one state object",
          sim._mon("Bosque") is sim._mon("Pecos"))

    # Members who choose different money break the union up, automatically.
    md = base_md()
    md["Bosque"]["money_supply_growth"] = 0.05
    md["Pecos"]["money_supply_growth"] = 0.10   # mismatch
    split = copy.deepcopy(sim)
    r = quiet(split.run_round, BAL_DEC, [], firm_decisions=fd(split), monetary_decisions=md)
    check("  members who disagree: the union dissolves and each plays its own choice",
          "BP" not in split.monetary_unions
          and split._mon("Bosque")["money_supply_growth"] == 0.05
          and split._mon("Pecos")["money_supply_growth"] == 0.10
          and r["results"]["Bosque"]["monetary"]["union_id"] is None)
    check("  ...both pay the break-up cost that round, and the record says why",
          all(r["results"][c]["approval"]["union_exit"] == -UNION_EXIT_APPROVAL_COST
              for c in ("Bosque", "Pecos"))
          and any("Monetary union dissolved: BP (Bosque and Pecos chose different money"
                  in s for s in r["shocks_before"]), str(r.get("shocks_before")))
    failing = copy.deepcopy(sim)
    bad = copy.deepcopy(md)
    bad["Llano"]["money_supply_growth"] = 0.07  # not a choice: the round is refused
    try:
        quiet(failing.run_round, BAL_DEC, [], firm_decisions=fd(failing), monetary_decisions=bad)
        check("  a round refused for another reason leaves the union alone", False, "no error")
    except ValueError:
        check("  a round refused for another reason leaves the union alone",
              "BP" in failing.monetary_unions and failing.round_num == sim.round_num)
    half = base_md()
    del half["Pecos"]
    try:
        quiet(copy.deepcopy(sim).run_round, BAL_DEC, [], firm_decisions=fd(sim),
              monetary_decisions=half)
        check("  typed decisions must still cover every member", False, "no error")
    except ValueError as e:
        check("  typed decisions must still cover every member",
              "all members must submit decisions together" in str(e))

    # Consistent decisions accepted; a union that pegs, stays open and
    # prints shares the stress
    md = base_md()
    md["Bosque"] = {"fx_regime": "peg", "capital_controls": False,
                    "money_supply_growth": 0.05}
    md["Pecos"] = {"fx_regime": "peg", "capital_controls": False,
                   "money_supply_growth": 0.05}
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    check("  union overreach warns both members",
          r["results"]["Bosque"]["monetary"]["warning"]
          and r["results"]["Pecos"]["monetary"]["warning"])
    check("  union members share stress",
          r["results"]["Bosque"]["monetary"]["stress"]
          == r["results"]["Pecos"]["monetary"]["stress"] == 1)

    # Dissolve
    sim.dissolve_monetary_union("BP")
    check("  dissolve clears union_id",
          sim.countries["Bosque"]["union_id"] is None)
    check("  dissolve preserves dep factor",
          sim.countries["Bosque"]["depreciation_factor"] < 1.0)


# ───────────────────────────────────────────────────────────────
# 9. Save / restore
# ───────────────────────────────────────────────────────────────
def test_save_restore():
    print("\n[9] save/restore Phase 5 state")
    sim = fresh_phase5()
    sim.form_monetary_union("Bosque", "Pecos", name="BP")
    md = base_md()
    for c in ("Bosque", "Pecos"):
        md[c] = {"fx_regime": "peg", "capital_controls": False,
                 "money_supply_growth": 0.05}
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    state = json.loads(json.dumps(sim.get_state()))
    sim2 = IPESimulation.from_state(state)
    check("  phase preserved", sim2.phase == 5)
    check("  union preserved", "BP" in sim2.monetary_unions)
    check("  union members preserved",
          set(sim2.monetary_unions["BP"]["members"]) == {"Bosque", "Pecos"})
    check("  monetary state preserved",
          sim2._mon("Bosque")["money_supply_growth"] == 0.05)
    # Continue running
    sim2.run_round(BAL_DEC, [], firm_decisions=fd(sim2), monetary_decisions=md)
    check("  continues after restore", sim2.round_num == sim.round_num + 1)


# ───────────────────────────────────────────────────────────────
# 10. Display + plot
# ───────────────────────────────────────────────────────────────
def test_display():
    print("\n[10] dashboard + plot")
    sim = fresh_phase5()
    over = base_md()
    over["Bosque"] = {"fx_regime": "peg", "capital_controls": False,
                      "money_supply_growth": 0.05}
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=over)
    sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=over)
    try:
        sim.print_results()
        check("  print_results works in Phase 5", True)
    except Exception as e:
        check("  print_results works in Phase 5", False, str(e))
    try:
        sim.print_monetary_dashboard()
        check("  print_monetary_dashboard works", True)
    except Exception as e:
        check("  print_monetary_dashboard works", False, str(e))
    try:
        sim.plot_currency_health()
        check("  plot_currency_health renders", True)
    except Exception as e:
        check("  plot_currency_health renders", False, str(e))


# ───────────────────────────────────────────────────────────────
# 11-18. What each choice buys (or costs)
# ───────────────────────────────────────────────────────────────
def non_reserve(sim):
    return [c for c in PHASE2_COUNTRIES if c != sim.reserve_currency_holder]


def test_regime_alias_and_independence():
    print("\n[11] 'managed' = float; printing IS independent policy")
    sim = fresh_phase5()
    md = base_md()
    md["Bosque"] = {"fx_regime": "managed", "capital_controls": False,
                    "independent_monetary": True, "money_supply_growth": 0.0}
    r = sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
    m = r["results"]["Bosque"]["monetary"]
    check("  old-style 'managed' + independent accepted, stored as float",
          m["fx_regime"] == "float")
    check("  independence derived: 0% growth -> not independent",
          m["independent_monetary"] is False)
    md = base_md()
    md["Bosque"] = {"fx_regime": "float", "capital_controls": False,
                    "independent_monetary": False, "money_supply_growth": 0.05}
    try:
        sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
        check("  'not independent' + printing is rejected", False, "no error")
    except ValueError as e:
        check("  'not independent' + printing is rejected", "printing money" in str(e))
    quiet(sim.form_monetary_union, "Bosque", "Pecos", name="BP")
    md = base_md()
    md["Bosque"]["fx_regime"] = "managed"
    md["Pecos"]["fx_regime"] = "float"
    try:
        sim.run_round(BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=md)
        check("  union: 'managed' and 'float' count as the same decision", True)
    except ValueError as e:
        check("  union: 'managed' and 'float' count as the same decision", False, str(e))


def test_printing_stimulus():
    print("\n[12] printing buys a stimulus, scaled by the currency's strength")
    base = fresh_phase5()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    g = 0.10
    md_b = base_md()
    md_b["Bosque"]["money_supply_growth"] = g
    ra = a.run_round(BAL_DEC, [], firm_decisions=fd(a), monetary_decisions=base_md())
    rb = b.run_round(BAL_DEC, [], firm_decisions=fd(b), monetary_decisions=md_b)
    wa = ra["results"]["Bosque"]["welfare"]
    wb = rb["results"]["Bosque"]["welfare"]
    mb = rb["results"]["Bosque"]["monetary"]
    d = mb["depreciation_factor"]
    want = (1 + STIMULUS_PER_POINT * g * d) * (1 - WEAK_FX_WELFARE_DRAG * (1 - d))
    check("  welfare x (1 + stimulus x growth x FX) x (1 - drag x (1 - FX))"
          " (no trade, so no import cost)",
          abs(wb / wa - want) < 1e-9, f"ratio {wb / wa:.6f}, want {want:.6f}")
    check("  stimulus recorded",
          abs(mb["stimulus"] - wa * STIMULUS_PER_POINT * g * d) < 1e-9)
    check("  the weaker currency's drag recorded",
          abs(mb["fx_drag"] - (wa + mb["stimulus"]) * WEAK_FX_WELFARE_DRAG * (1 - d))
          < 1e-9)
    check("  not counted as a gain from trade",
          ra["results"]["Bosque"]["gains_from_trade_pct"]
          == rb["results"]["Bosque"]["gains_from_trade_pct"])
    rb2 = b.run_round(BAL_DEC, [], firm_decisions=fd(b), monetary_decisions=md_b)
    check("  printing again stimulates less (the currency is weaker)",
          rb2["results"]["Bosque"]["monetary"]["stimulus"] < mb["stimulus"])
    check("  following the anchor: no stimulus",
          ra["results"]["Bosque"]["monetary"]["stimulus"] == 0.0)


def test_weak_currency_import_cost():
    print("\n[13] a weak currency shrinks the imports you receive")
    sim = fresh_phase5()
    rc = sim.reserve_currency_holder
    a, b = non_reserve(sim)[:2]
    sim._mon(a)["depreciation_factor"] = 0.80
    trade = [(rc, a, "machinery", 5, "cloth", 5)]      # reserve party: no friction
    r = sim.run_round(BAL_DEC, trade, firm_decisions=fd(sim), monetary_decisions=base_md())
    t = r["trades_executed"][0]
    cut = WEAK_FX_IMPORT_COST * (1 - 0.80)
    check("  weak side receives less", abs(t["qty_out_received"] - 5 * (1 - cut)) < 1e-9,
          f"got {t['qty_out_received']}")
    check("  strong side receives in full", abs(t["qty_in_received"] - 5) < 1e-9,
          f"got {t['qty_in_received']}")
    check("  recorded on the trade", abs(t["weak_fx_importer"] - cut) < 1e-12
          and t["weak_fx_exporter"] == 0.0)
    quiet(sim.form_monetary_union, a, b, name="AB")
    sim._mon(a)["depreciation_factor"] = 0.80
    r = sim.run_round(BAL_DEC, [(b, a, "wine", 4, "cloth", 4)],
                      firm_decisions=fd(sim), monetary_decisions=base_md())
    t = r["trades_executed"][0]
    check("  no cost inside a monetary union (same currency)",
          t["qty_out_received"] == 4 and t["qty_in_received"] == 4,
          f"{t['qty_out_received']}, {t['qty_in_received']}")


def test_weak_currency_welfare_drag():
    print("\n[13b] a weak currency drags welfare even without trade")
    base = fresh_phase5()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    b._mon("Llano")["depreciation_factor"] = 0.70           # e.g. after a crisis
    ra = a.run_round(BAL_DEC, [], firm_decisions=fd(a), monetary_decisions=base_md())
    rb = b.run_round(BAL_DEC, [], firm_decisions=fd(b), monetary_decisions=base_md())
    ratio = rb["results"]["Llano"]["welfare"] / ra["results"]["Llano"]["welfare"]
    want = 1 - WEAK_FX_WELFARE_DRAG * 0.30
    check("  FX 0.70 -> welfare x (1 - drag x 0.30), no printing involved",
          abs(ratio - want) < 1e-9, f"ratio {ratio:.6f}, want {want:.6f}")
    check("  a currency at par pays nothing",
          ra["results"]["Llano"]["monetary"]["fx_drag"] == 0.0)


def test_controls_cost_foreign_firms():
    print("\n[14] capital controls cut foreign firms' output")
    base = fresh_phase5()
    host = base.firms["F1"]["host"]
    other = next(f for f, st in base.firms.items() if st["host"] != host)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    md = base_md()
    md[host]["capital_controls"] = True
    ra = a.run_round(BAL_DEC, [], firm_decisions=fd(a), monetary_decisions=base_md())
    rb = b.run_round(BAL_DEC, [], firm_decisions=fd(b), monetary_decisions=md)
    ratio = rb["firms"]["F1"]["output"] / ra["firms"]["F1"]["output"]
    check(f"  a firm in {host} produces {CONTROLS_FIRM_CUT:.0%} less",
          abs(ratio - (1 - CONTROLS_FIRM_CUT)) < 1e-9, f"ratio {ratio}")
    check("  firms elsewhere unaffected",
          rb["firms"][other]["output"] == ra["firms"][other]["output"])
    check("  the host's own welfare pays for it",
          rb["results"][host]["welfare"] < ra["results"][host]["welfare"])


def test_peg_to_peg_friction():
    print("\n[15] two pegged currencies trade friction-free")
    sim = fresh_phase5()
    a, b = non_reserve(sim)[:2]
    sim._mon(a)["fx_regime"] = "peg"
    sim._mon(b)["fx_regime"] = "peg"
    check("  peg-peg friction = 0", sim._compute_fx_friction(a, b) == 0.0)
    sim._mon(b)["fx_regime"] = "float"
    check("  peg-float pays the baseline",
          abs(sim._compute_fx_friction(a, b) - BASE_FX_FRICTION) < 1e-12)


def test_open_peg_exposure():
    print("\n[16] an open peg is what speculators attack")
    sim = fresh_phase5()
    a, b, c = non_reserve(sim)[:3]
    sim._mon(a).update({"fx_regime": "peg", "capital_controls": False})
    sim._mon(b).update({"fx_regime": "peg", "capital_controls": True})
    sim._mon(c).update({"fx_regime": "float", "capital_controls": False})
    parts = {n: p for n, _s, p in sim.fx_vulnerability()}
    check("  open peg scores the peg", parts[a]["peg to defend"] == 1.0)
    check("  peg behind controls does not", parts[b]["peg to defend"] == 0.0)
    check("  a float has no peg to defend", parts[c]["peg to defend"] == 0.0)


def test_no_clear_target():
    print("\n[17] no attack without a clear weakest link")
    sim = fresh_phase5()                     # everyone: float, open, 0%, FX 1.00
    before = {c: sim._mon(c)["depreciation_factor"] for c in PHASE2_COUNTRIES}
    t = quiet(sim.trigger_speculative_attack)
    check("  dead heat -> no attack", t is None)
    check("  ...and nobody devalued",
          all(sim._mon(c)["depreciation_factor"] == before[c] for c in PHASE2_COUNTRIES))
    sim._mon("Llano")["fx_regime"] = "peg"   # the one open peg
    t = quiet(sim.trigger_speculative_attack)
    check("  a clear weakest link is attacked", t == "Llano", f"got {t}")


def test_capital_flight_in_phase5():
    print("\n[18] capital flight works in Phase 5 (currency exposure)")
    sim = fresh_phase5()
    sim._mon("Sabine")["money_supply_growth"] = 0.10    # loose money
    try:
        t = quiet(sim.trigger_capital_flight, severity=0.6)
        check("  targets the most exposed currency", t == "Sabine", f"got {t}")
        check("  currency loses 40%",
              abs(sim._mon("Sabine")["depreciation_factor"] - 0.6) < 1e-9)
    except Exception as e:
        check("  trigger_capital_flight runs before Phase 6", False, repr(e))


def test_pegs_follow_the_anchor():
    print("\n[24] a peg follows the reserve currency down")
    sim = fresh_phase5()
    anchor = sim.reserve_currency_holder
    peg, flo, late, u1, u2 = [c for c in sim.countries if c != anchor][:5]
    md = base_md()
    md[anchor]["money_supply_growth"] = 0.10
    md[peg]["fx_regime"] = "peg"
    run = lambda: quiet(sim.run_round, BAL_DEC, [], firm_decisions=fd(sim),
                        monetary_decisions=md)["results"]
    dep = lambda r, c: r[c]["monetary"]["depreciation_factor"]

    r = run()
    check("  the anchor prints 10%: the peg falls with it, the same round",
          abs(dep(r, anchor) - 0.90) < 1e-12 and abs(dep(r, peg) - 0.90) < 1e-12
          and abs(r[peg]["monetary"]["anchor_follow"] - 0.90) < 1e-12)
    check("  a float doesn't", dep(r, flo) == 1.0 and r[flo]["monetary"]["anchor_follow"] == 1.0)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sim.print_results()
    check("  the round's summary says so",
          f"{peg}'s peg followed the reserve currency down 10%" in out.getvalue())

    md[late]["fx_regime"] = "peg"                       # pegs after the anchor fell
    r = run()
    check("  pegging later starts from there: no retroactive drop",
          abs(dep(r, late) - 0.90) < 1e-12 and abs(dep(r, peg) - 0.81) < 1e-12)

    md[peg]["fx_regime"] = "float"                      # unpeg
    r = run()
    check("  a peg that floats stops following",
          abs(dep(r, peg) - 0.81) < 1e-12 and abs(dep(r, late) - 0.81) < 1e-12)

    md[anchor]["money_supply_growth"] = 0.0             # the anchor stops printing...
    quiet(sim.inject_speculative_attack, anchor)        # ...but is attacked between rounds
    before = sim.countries[late]["depreciation_factor"]
    r = run()
    check("  an attack on the anchor between rounds reaches the peg too",
          abs(dep(r, late) - before * CRISIS_DEVALUATION) < 1e-12, str(dep(r, late)))

    md[late].update(capital_controls=True, money_supply_growth=0.05)   # peg + controls + print
    md[anchor]["money_supply_growth"] = 0.10
    before = dep(r, late)
    r = run()
    check("  a peg behind controls that prints falls by both",
          abs(dep(r, late) - before * 0.95 * 0.90) < 1e-12)

    state = json.loads(json.dumps(sim.get_state()))     # save and come back
    back = IPESimulation.from_state(state)
    rb = quiet(back.run_round, BAL_DEC, [], firm_decisions=fd(back), monetary_decisions=md)["results"]
    r = run()
    check("  save/restore keeps the peg tracking where it was",
          abs(dep(rb, late) - dep(r, late)) < 1e-12)

    quiet(sim.form_monetary_union, u1, u2, name="Pact")
    for c in (u1, u2):
        md[c] = {"fx_regime": "peg", "capital_controls": False, "money_supply_growth": 0.0}
    before = sim.monetary_unions["Pact"]["state"]["depreciation_factor"]
    r = run()
    check("  a pegged union follows as one",
          abs(dep(r, u1) - before * 0.90) < 1e-12 and dep(r, u1) == dep(r, u2))

    new_anchor = flo                                     # the reserve currency changes hands
    sim.reserve_currency_holder = new_anchor
    md[anchor]["money_supply_growth"] = 0.0
    before = dep(r, late)
    r = run()
    check("  a new reserve holder: pegs start tracking it, no spurious drop",
          abs(dep(r, late) - before * 0.95) < 1e-12, f"{before} -> {dep(r, late)}")


def test_tightening():
    print("\n[25] tightening (-2%): a stronger currency for a welfare cost")
    base = fresh_phase5()
    anchor = base.reserve_currency_holder
    a, peg = [c for c in base.countries if c != anchor][:2]
    calm, tight = copy.deepcopy(base), copy.deepcopy(base)
    md = base_md()
    r0 = quiet(calm.run_round, BAL_DEC, [], firm_decisions=fd(calm), monetary_decisions=md)
    md[a].update(fx_regime="peg", money_supply_growth=-0.02)   # peg + open + tighten
    r1 = quiet(tight.run_round, BAL_DEC, [], firm_decisions=fd(tight), monetary_decisions=md)
    m = r1["results"][a]["monetary"]
    check("  the currency strengthens 2%, above par", abs(m["depreciation_factor"] - 1.02) < 1e-12)
    check("  welfare falls 2% this round",
          abs(r1["results"][a]["welfare"] / r0["results"][a]["welfare"] - 0.98) < 1e-12,
          f'{r1["results"][a]["welfare"] / r0["results"][a]["welfare"]:.6f}')
    check("  it is independent policy, but a peg that tightens builds no stress",
          m["independent_monetary"] is True and m["stress"] == 0 and not m["warning"])
    errs = tight._validate_monetary_decisions(
        {a: {"fx_regime": "float", "capital_controls": False,
             "money_supply_growth": -0.02, "independent_monetary": False}})
    check("  '-2% but not independent' is refused", any("tightening" in e for e in errs), str(errs))

    s = copy.deepcopy(base)                                    # print, then climb back
    md = base_md(); md[a]["money_supply_growth"] = 0.10
    quiet(s.run_round, BAL_DEC, [], firm_decisions=fd(s), monetary_decisions=md)
    md[a]["money_supply_growth"] = -0.02
    r = quiet(s.run_round, BAL_DEC, [], firm_decisions=fd(s), monetary_decisions=md)
    check("  a currency can climb back after printing (0.90 -> 0.918)",
          abs(r["results"][a]["monetary"]["depreciation_factor"] - 0.90 * 1.02) < 1e-12)

    s = copy.deepcopy(base)                                    # the anchor tightens
    md = base_md(); md[anchor]["money_supply_growth"] = -0.02; md[peg]["fx_regime"] = "peg"
    r = quiet(s.run_round, BAL_DEC, [], firm_decisions=fd(s), monetary_decisions=md)
    check("  a peg follows its anchor up as well as down",
          abs(r["results"][peg]["monetary"]["depreciation_factor"] - 1.02) < 1e-12
          and abs(r["results"][peg]["monetary"]["anchor_follow"] - 1.02) < 1e-12)


def test_reserve_challenge():
    print("\n[26] a challenge for the reserve currency: a majority of the countries by default")
    base = fresh_phase5()
    holder = base.reserve_currency_holder
    n = len(base.countries)
    need = n // 2 + 1
    cum = base._cumulative_welfare()
    others = sorted((c for c in base.countries if c != holder), key=cum.get)
    small, big = others[0], others[-1]

    def play(backing, sim=None, trades=()):
        s = sim or copy.deepcopy(base)
        r = quiet(s.run_round, BAL_DEC, list(trades), firm_decisions=fd(s),
                  monetary_decisions=base_md(), reserve_challenge=backing)
        return s, r

    s, r = play({big: big})
    ch = r["reserve_challenge"]["challenges"][0]
    check("  the biggest economy alone can't take it",
          s.reserve_currency_holder == holder and not ch["succeeded"] and ch["votes"] == 1)
    short = [c for c in others if c != big][:need - 2]
    s, r = play({big: big, **{b: big for b in short}})
    ch = r["reserve_challenge"]["challenges"][0]
    check(f"  {need - 1} of {n} countries is one short",
          s.reserve_currency_holder == holder and ch["votes"] == need - 1
          and ch["needed"] == need and r["reserve_challenge"]["rule"] == "majority",
          str(r["reserve_challenge"]))

    backers = [c for c in others if c != small][:need - 1]
    x = next(c for c in others if c != small)
    y = next(c for c in others if c not in (small, x))
    swaps = [(holder, x, "cloth", 2, "wine", 2), (small, y, "cloth", 2, "wine", 2)]
    s, r = play({small: small, **{b: small for b in backers}}, trades=swaps)
    rec = r["reserve_challenge"]
    check("  the smallest economy wins with a majority",
          s.reserve_currency_holder == small and rec["holder_before"] == holder
          and rec["holder_after"] == small and rec["challenges"][0]["votes"] == need,
          str(rec))
    fx = {(t["exporter"], t["importer"]): t["fx_friction"] for t in r["trades_executed"]}
    check("  settled after the round: this round still ran on the old holder",
          fx.get((holder, x)) == 0.0 and fx.get((small, y)) == BASE_FX_FRICTION, str(fx))
    check("  from the next round the new holder trades friction-free, the old one doesn't",
          s._compute_fx_friction(small, x) == 0.0
          and s._compute_fx_friction(holder, x) == BASE_FX_FRICTION)
    back = IPESimulation.from_state(json.loads(json.dumps(s.get_state())))
    check("  the new holder and the record survive save/restore",
          back.reserve_currency_holder == small
          and back.history[-1]["reserve_challenge"]["holder_after"] == small)

    s, r = play({holder: holder})
    check("  the holder can't challenge itself: nothing to settle",
          "reserve_challenge" not in r and s.reserve_currency_holder == holder)
    s, r = play({small: small, holder: small, **{b: small for b in backers[:need - 2]}})
    check("  the holder may concede: its voice counts toward the majority",
          s.reserve_currency_holder == small
          and holder in r["reserve_challenge"]["challenges"][0]["backers"])
    s, r = play({small: small, big: x})
    check("  backing a country that didn't challenge counts for nothing",
          r["reserve_challenge"]["void"] == [big]
          and r["reserve_challenge"]["challenges"][0]["votes"] == 1)
    half = (n - 1) // 2
    split = {small: small, big: big}
    split.update({b: small for b in [c for c in others if c not in (small, big)][:half - 1]})
    split.update({b: big for b in [c for c in others if c not in split][:half - 1]})
    s, r = play(split)
    check("  two challenges split the vote: neither wins",
          s.reserve_currency_holder == holder
          and len(r["reserve_challenge"]["challenges"]) == 2
          and not any(c["succeeded"] for c in r["reserve_challenge"]["challenges"]),
          str(r["reserve_challenge"]))
    s, r = play({small: "", big: None})
    check("  blank picks are no challenge", "reserve_challenge" not in r)

    s = copy.deepcopy(base)
    try:
        play({small: "Atlantis"}, sim=s)
        check("  an unknown country is refused", False, "no error")
    except ValueError as e:
        check("  an unknown country is refused, the round not advanced",
              "Atlantis" in str(e) and s.round_num == base.round_num)
    early = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    try:
        quiet(early.run_round, BAL_DEC, [], reserve_challenge={"Bosque": "Bosque"})
        check("  no challenge before Phase 5", False, "no error")
    except ValueError as e:
        check("  no challenge before Phase 5", "Phase 5" in str(e) and early.round_num == 0)

    s7 = copy.deepcopy(base)
    quiet(s7.upgrade_to_phase6)
    quiet(s7.upgrade_to_phase7)
    s7, r = play({small: small, **{b: small for b in backers}}, sim=s7)
    check("  from Phase 7 the hegemony goes with it",
          s7.reserve_currency_holder == small and s7.hegemon == small
          and r["hegemon"] == holder)

    # The other rule, for a game that wants power to follow size.
    split = {c: 10.0 for c in base.countries}
    split[big] = 1000.0

    def by_welfare(backing):
        s = copy.deepcopy(base)
        s.challenge_rule = "welfare"
        s._cumulative_welfare = lambda: dict(split)
        return play(backing, sim=s)

    s, r = by_welfare({big: big})
    ch = r["reserve_challenge"]["challenges"][0]
    check("  'welfare': the biggest economy alone takes it on size",
          s.reserve_currency_holder == big and r["reserve_challenge"]["rule"] == "welfare"
          and ch["weight"] == 1000.0 and ch["rest"] == 10.0 * (n - 1), str(ch))
    s, r = by_welfare({small: small, **{b: small for b in backers if b != big}})
    check("  'welfare': a majority of small countries is outweighed",
          s.reserve_currency_holder == holder, str(r["reserve_challenge"]))
    s = copy.deepcopy(base)
    s.challenge_rule = "coinflip"
    try:
        play({small: small}, sim=s)
        check("  an unknown rule is refused", False, "no error")
    except ValueError as e:
        check("  an unknown rule is refused before the round plays",
              "coinflip" in str(e) and s.round_num == base.round_num
              and len(s.history) == len(base.history))
    s = copy.deepcopy(base)
    s.challenge_rule = "welfare"
    state = json.loads(json.dumps(s.get_state()))
    check("  the rule is saved with the game",
          IPESimulation.from_state(state).challenge_rule == "welfare")
    state.pop("challenge_rule")
    check("  a game saved before the rule existed resumes on the default",
          IPESimulation.from_state(state).challenge_rule == "majority")


def test_bigger_tightening():
    print("\n[27] tightening 5% and 10%: the way back up after a crisis")
    base = fresh_phase5()
    anchor = base.reserve_currency_holder
    a = next(c for c in base.countries if c != anchor)
    check("  -5% and -10% are on the menu", {-0.05, -0.10} <= set(PHASE5_MONEY_GROWTH_CHOICES))
    calm = copy.deepcopy(base)
    r0 = quiet(calm.run_round, BAL_DEC, [], firm_decisions=fd(calm), monetary_decisions=base_md())
    for g in (-0.05, -0.10):
        s = copy.deepcopy(base)
        md = base_md()
        md[a].update(fx_regime="peg", money_supply_growth=g)       # peg + open + tighten
        r = quiet(s.run_round, BAL_DEC, [], firm_decisions=fd(s), monetary_decisions=md)
        m = r["results"][a]["monetary"]
        check(f"  {g:.0%}: the currency gains {-g:.0%}, welfare falls {-g:.0%}, no stress",
              abs(m["depreciation_factor"] - (1 - g)) < 1e-12
              and abs(r["results"][a]["welfare"] / r0["results"][a]["welfare"] - (1 + g)) < 1e-12
              and m["stress"] == 0 and not m["warning"],
              f'{m["depreciation_factor"]:.4f} {r["results"][a]["welfare"] / r0["results"][a]["welfare"]:.4f}')
    climbed = {}
    for g in (-0.02, -0.10):
        s = copy.deepcopy(base)
        quiet(s.inject_speculative_attack, a)                         # 30% down
        md = base_md()
        md[a]["money_supply_growth"] = g
        for _ in range(3):
            r = quiet(s.run_round, BAL_DEC, [], firm_decisions=fd(s), monetary_decisions=md)
        climbed[g] = r["results"][a]["monetary"]["depreciation_factor"]
    check("  after a 30% crisis, three rounds at -10% climb back to 0.93 (at -2%, 0.74)",
          abs(climbed[-0.10] - 0.70 * 1.10 ** 3) < 1e-9 and abs(climbed[-0.02] - 0.70 * 1.02 ** 3) < 1e-9,
          str(climbed))
    s = copy.deepcopy(base)
    other = next(c for c in s.countries if c != a)
    loss = []
    for d in (0.62, 0.62 * 1.10, 1.0, 1.04):
        s._mon(a)["depreciation_factor"] = d
        loss.append(s._weak_fx_cost(a, other))
    check("  tightening shrinks the import loss, down to none at par and above",
          loss[0] > loss[1] > 0 and loss[2] == 0.0 and loss[3] == 0.0, str(loss))


def test_export_gain():
    print("\n[28] a weak currency pays exporters, in proportion to what they export")
    import engine
    base = fresh_phase5()
    anchor = base.reserve_currency_holder
    a, b, c = [x for x in base.countries if x != anchor][:3]
    own = base._compute_production(BAL_DEC)[a]
    made = sum(q * base.world_prices[g] for g, q in own.items())

    def play(trades=(), sidep=None, dep=0.8, union=False, gain=None):
        s = copy.deepcopy(base)
        if union:
            quiet(s.form_monetary_union, a, b, name="AB")
        s._mon(a)["depreciation_factor"] = dep
        old = engine.WEAK_FX_EXPORT_GAIN
        engine.WEAK_FX_EXPORT_GAIN = old if gain is None else gain
        try:
            r = quiet(s.run_round, BAL_DEC, list(trades), firm_decisions=fd(s),
                      monetary_decisions=base_md(), side_payments=sidep)
        finally:
            engine.WEAK_FX_EXPORT_GAIN = old
        failed = [l for l in r["trade_log"] + r.get("side_payment_log", []) if "FAILED" in l]
        assert not failed and len(r["trades_executed"]) == len(trades), failed
        return r["results"][a]

    def rate(x):
        g = x["monetary"]["export_gain"]
        return g / (x["welfare"] - g)

    x = play([(a, c, "cloth", 10, "wine", 10)])
    share = 10 * base.world_prices["cloth"] / made
    check("  welfare rises by the gain x (1 - FX) x the share of its output it exports",
          x["monetary"]["export_gain"] > 0
          and abs(rate(x) - WEAK_FX_EXPORT_GAIN * 0.2 * share) < 1e-12,
          f"{rate(x):.6f} vs {WEAK_FX_EXPORT_GAIN * 0.2 * share:.6f}")
    y = play([(a, c, "cloth", 10, "wine", 10)], gain=0.0)
    check("  ...after the gains-from-trade measure, which it leaves alone",
          y["gains_from_trade_pct"] == x["gains_from_trade_pct"]
          and abs(x["welfare"] - y["welfare"] - x["monetary"]["export_gain"]) < 1e-9)
    check("  a weak currency with no exports gains nothing", play()["monetary"]["export_gain"] == 0.0)
    check("  a currency at par gains nothing from exporting",
          play([(a, c, "cloth", 10, "wine", 10)], dep=1.0)["monetary"]["export_gain"] == 0.0)
    check("  side payments are gifts, not exports",
          play(sidep=[(a, c, "cloth", 10)])["monetary"]["export_gain"] == 0.0)
    x = play([(a, b, "cloth", 5, "wine", 5), (a, c, "cloth", 5, "wine", 5)], union=True)
    check("  exports to a monetary-union partner don't count",
          abs(rate(x) - WEAK_FX_EXPORT_GAIN * 0.2 * 5 * base.world_prices["cloth"] / made) < 1e-12)


def test_refused_before_state_moves():
    print("\n[29] a bad trade stops the round before any state has moved")
    sim = fresh_phase5()
    a = next(c for c in sim.countries if c != sim.reserve_currency_holder)
    fid = next(iter(sim.firms))
    host = sim.firms[fid]["host"]
    dest = next(c for c in sim.countries if c != host)
    md = base_md()
    md[a]["money_supply_growth"] = 0.10
    firms = fd(sim)
    firms[fid]["relocate_to"] = dest
    before = (sim.round_num, sim._mon(a)["money_supply_growth"], sim._mon(a)["depreciation_factor"])
    try:
        quiet(sim.run_round, BAL_DEC, [("Atlantis", a, "cloth", 1, "wine", 1)],
              firm_decisions=firms, monetary_decisions=md)
        check("  refused", False, "no error")
    except ValueError as e:
        check("  refused, naming the problem", "Atlantis" in str(e), str(e))
    check("  the clock, the money and the firms are untouched",
          (sim.round_num, sim._mon(a)["money_supply_growth"], sim._mon(a)["depreciation_factor"]) == before
          and sim.firms[fid]["host"] == host)


def test_reserve_union_partner():
    print("\n[30] a union partner of the reserve holder uses the reserve currency")
    sim = fresh_phase5()
    rc = sim.reserve_currency_holder
    a, b, c = [x for x in sim.countries if x != rc][:3]
    quiet(sim.form_monetary_union, rc, a, name="U")
    check("  the partner trades friction-free with outsiders, like the holder",
          sim._compute_fx_friction(a, b) == 0.0 and sim._compute_fx_friction(rc, b) == 0.0)
    check("  countries outside the union still pay",
          sim._compute_fx_friction(b, c) == BASE_FX_FRICTION)


def test_dissolve_keeps_last_policy():
    print("\n[31] leaving a union, members keep its last policy, not their old one")
    sim = fresh_phase5()
    a, b = [x for x in sim.countries if x != sim.reserve_currency_holder][:2]
    sim._mon(a).update(fx_regime="peg", capital_controls=False, money_supply_growth=0.10)
    quiet(sim.form_monetary_union, a, b, name="U")
    sim._mon(a).update(fx_regime="float", capital_controls=True, money_supply_growth=0.0)
    quiet(sim.dissolve_monetary_union, "U")
    check("  both members hold the union's last policy",
          all((sim.countries[c]["fx_regime"], sim.countries[c]["capital_controls"],
               sim.countries[c]["money_supply_growth"]) == ("float", True, 0.0) for c in (a, b)),
          str({k: sim.countries[a].get(k) for k in ("fx_regime", "capital_controls", "money_supply_growth")}))


def test_once_and_shock_record():
    print("\n[32] a shock fires once per round, and the round records it")
    sim = fresh_phase5()
    a = next(c for c in sim.countries if c != sim.reserve_currency_holder)
    check("  once() says yes the first time only, per key",
          sim.once("attack") and not sim.once("attack") and sim.once("flight"))
    r = quiet(sim.run_round, BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=base_md())
    check("  a round with no shock records none", "shocks_before" not in r)
    check("  ...and once() is fresh for the next round", sim.once("attack"))
    for _ in range(2):                                       # the cell, run twice
        if sim.round_num == r["round"] and sim.once("hit"):
            quiet(sim.inject_speculative_attack, a)
    check("  re-running the cell doesn't devalue twice",
          abs(sim._mon(a)["depreciation_factor"] - CRISIS_DEVALUATION) < 1e-12,
          str(sim._mon(a)["depreciation_factor"]))
    sim.countries[a]["approval"] = 0.0                       # falls in the next round
    r = quiet(sim.run_round, BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=base_md())
    check("  the next round records the shock that hit it",
          any("Speculative attack" in s for s in r.get("shocks_before", [])), str(r.get("shocks_before")))
    check("  ...in the saved state too",
          "shocks_before" in json.loads(json.dumps(sim.get_state()))["history"][-1])
    r2 = quiet(sim.run_round, BAL_DEC, [], firm_decisions=fd(sim), monetary_decisions=base_md())
    check("  a government falling inside a round isn't logged as a shock before the next",
          a in r["governments_fallen"] and "shocks_before" not in r2, str(r2.get("shocks_before")))


def test_exporters_paid_in_world_prices():
    print("\n[33] an exporter's profit doesn't move with the host's currency")
    base = fresh_phase5()
    f = "F1"
    host = base.firms[f]["host"]

    def firm(dep, export, tax=None, units=None, controls=False):
        s = copy.deepcopy(base)
        s._mon(host)["depreciation_factor"] = dep
        if tax is not None:
            s.countries[host]["mnc_tax_choice"] = tax
        firms = fd(s, scale=40)
        firms[f]["export"] = export
        md = base_md()
        md[host]["capital_controls"] = controls
        s._mon(host)["capital_controls"] = controls
        be = s.export_breakeven(f)
        if units is not None:
            per = s.firm_config[f]["productivity"] * (0.85 if controls else 1.0)
            firms[f]["scale"] = units / per
        r = quiet(s.run_round, BAL_DEC, [], firm_decisions=firms, monetary_decisions=md)
        return r["firms"][f], be

    par, _ = firm(1.0, True)
    weak, _ = firm(0.6, True)
    check("  exporting: the same profit at FX 0.6 as at par",
          abs(weak["profit"] - par["profit"]) < 1e-9 and abs(weak["profit"] - weak["profit_nominal"]) < 1e-9,
          f'{weak["profit"]} vs {par["profit"]}')
    stay, _ = firm(0.6, False)
    check("  not exporting: the profit still falls with the currency",
          abs(stay["profit"] - stay["profit_nominal"] * 0.6) < 1e-9, str(stay["profit"]))
    up, _ = firm(1.2, True)
    up_stay, _ = firm(1.2, False)
    check("  a strong host lifts a firm that sells at home, not an exporter",
          abs(up["profit"] - par["profit"]) < 1e-9
          and abs(up_stay["profit"] - up_stay["profit_nominal"] * 1.2) < 1e-9)

    for label, kw in (("a weak host and a 10% MNC tax", dict(dep=0.7, tax=0.10)),
                      ("capital controls too", dict(dep=0.7, tax=0.10, controls=True))):
        _, be = firm(export=False, **kw)
        gain = lambda u: firm(export=True, units=u, **kw)[0]["profit"] - firm(export=False, units=u, **kw)[0]["profit"]
        check(f"  the break-even units are exact under {label} ({be:.1f})",
              be < 52 and abs(gain(be)) < 1e-9 and gain(be * 0.9) < 0 < gain(be * 1.1),
              f"{be} {gain(be)}")
    _, at_par = firm(1.0, False)
    _, at_weak = firm(0.6, False)
    check("  a weak host lowers the units it takes for exporting to pay",
          at_weak < at_par, f"{at_weak} vs {at_par}")
    s = copy.deepcopy(base)
    s._mon(host)["depreciation_factor"] = 0.6
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s.print_export_premiums()
    check("  the projected table says so", "paid in world prices" in out.getvalue(), out.getvalue()[-300:])


def test_union_exit_cost_and_names():
    print("\n[34] breaking up a union costs its members approval; names follow the union")
    base = fresh_phase5()
    rc = base.reserve_currency_holder
    a, b = [c for c in base.countries if c != rc][:2]
    quiet(base.form_monetary_union, a, b, name="U")
    quiet(base.run_round, BAL_DEC, [], firm_decisions=fd(base), monetary_decisions=base_md())
    for c in base.countries:
        base.countries[c]["approval"] = 60.0                # well clear of the floor
    free, paid = copy.deepcopy(base), copy.deepcopy(base)
    quiet(free.dissolve_monetary_union, "U", cost=0)
    quiet(paid.dissolve_monetary_union, "U")
    r0 = quiet(free.run_round, BAL_DEC, [], firm_decisions=fd(free), monetary_decisions=base_md())
    r1 = quiet(paid.run_round, BAL_DEC, [], firm_decisions=fd(paid), monetary_decisions=base_md())
    gap = {c: r0["results"][c]["approval"]["approval"] - r1["results"][c]["approval"]["approval"]
           for c in base.countries}
    check(f"  each member's approval is {UNION_EXIT_APPROVAL_COST:g} points lower the next round",
          all(abs(gap[c] - UNION_EXIT_APPROVAL_COST) < 1e-9 for c in (a, b)), str(gap))
    check("  ...shown as union_exit in that round's record, and nobody else pays",
          all(r1["results"][c]["approval"]["union_exit"] == -UNION_EXIT_APPROVAL_COST for c in (a, b))
          and all(abs(gap[c]) < 1e-9 and r1["results"][c]["approval"]["union_exit"] == 0.0
                  for c in base.countries if c not in (a, b)), str(gap))
    r2 = quiet(paid.run_round, BAL_DEC, [], firm_decisions=fd(paid), monetary_decisions=base_md())
    check("  the cost is paid once",
          all(r2["results"][c]["approval"]["union_exit"] == 0.0 for c in (a, b)))

    s = fresh_phase5()
    quiet(s.form_monetary_union, rc, a, name="Joint")
    r = quiet(s.run_round, BAL_DEC, [], firm_decisions=fd(s), monetary_decisions=base_md())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s.print_monetary_dashboard()
    check("  with the reserve holder in a union, the reserve currency is the union's",
          "Reserve currency: Joint (" in out.getvalue()
          and r["results"][rc]["monetary"]["currency"] == "Joint"
          and r["results"][a]["monetary"]["currency"] == "Joint", out.getvalue()[:300])


def test_union_starts_weighted_by_size():
    print("\n[35] a new union's FX index starts at its members' average weighted by size")
    s = fresh_phase5()
    size = {c: best_autarky(s.countries[c], s.goods, s.phase)["welfare"] for c in s.countries}
    small, big = min(size, key=size.get), max(size, key=size.get)
    s.countries[small]["depreciation_factor"] = 0.80
    s.countries[big]["depreciation_factor"] = 1.00
    plain = copy.deepcopy(s)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s.form_monetary_union(small, big, name="U")
    want = (0.80 * size[small] + 1.00 * size[big]) / (size[small] + size[big])
    got = s.monetary_unions["U"]["state"]["depreciation_factor"]
    check("  the index is the members' indices weighted by best welfare alone",
          abs(got - want) < 1e-12, f"{got} vs {want}")
    check("  ...so the big member moves it more than the plain average would",
          got > 0.90 + 1e-6, f"{got:.3f}")
    check("  the output says where it starts and why",
          f"starts at {want:.2f}" in out.getvalue() and "weighted by size" in out.getvalue(),
          out.getvalue())
    quiet(plain.form_monetary_union, small, big, name="U", by_size=False)
    check("  by_size=False keeps the plain average, for replaying an older union",
          abs(plain.monetary_unions["U"]["state"]["depreciation_factor"] - 0.90) < 1e-12)
    t = fresh_phase5()
    try:
        quiet(t.form_monetary_union, small, small, name="Twice")
        check("  a country listed twice is refused", False, "no error")
    except ValueError:
        check("  a country listed twice is refused, nothing changes",
              "Twice" not in t.monetary_unions and not t.countries[small].get("union_id"))


def main():
    for t in [test_upgrade, test_validation, test_trilemma_graduated,
              test_money_decay, test_fx_friction, test_host_currency_profits,
              test_manual_triggers, test_monetary_union, test_save_restore,
              test_display, test_regime_alias_and_independence,
              test_printing_stimulus, test_weak_currency_import_cost,
              test_weak_currency_welfare_drag,
              test_controls_cost_foreign_firms, test_peg_to_peg_friction,
              test_open_peg_exposure, test_no_clear_target,
              test_capital_flight_in_phase5, test_pegs_follow_the_anchor,
              test_tightening, test_reserve_challenge, test_bigger_tightening,
              test_export_gain, test_refused_before_state_moves,
              test_reserve_union_partner, test_dissolve_keeps_last_policy,
              test_once_and_shock_record, test_exporters_paid_in_world_prices,
              test_union_exit_cost_and_names, test_union_starts_weighted_by_size]:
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
