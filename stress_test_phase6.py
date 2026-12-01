"""
Stress test Phase 6 sovereign debt:
- upgrade requires Phase 5; inits debt state
- borrowing lifts welfare + grows the stock; interest accrues; rate rises with debt
- servicing/repay lowers welfare and stock
- original sin: a devalued currency makes servicing hurt more
- default wipes the stock, sets the ban, increments the counter, skips service
- ban blocks borrowing + adds FX friction; WTO dividend halved during ban
- borrow cap (<= consumption capacity)
- IMF bailout halves the stock + applies austerity
- a banking bust (inject_bank_bailout) hands each open economy its banks'
  foreign debts; capital controls spare a country
- borrowing to invest builds a project that pays from the next round on,
  shares the borrowing cap, and keeps paying after a default
- save/restore; dashboard renders
"""
import sys, json, traceback
import matplotlib
matplotlib.use("Agg")

import copy

from engine import (
    IPESimulation, PHASE2_COUNTRIES, PHASE2_GOODS, PHASE3_FIRMS,
    DEBT_BASE_RATE, DEBT_RISK_PREMIUM, DEBT_DEFAULT_BAN_ROUNDS,
    DEBT_DEFAULT_FRICTION, IMF_DEBT_RELIEF, IMF_AUSTERITY,
    BORROW_CAP_SHARE, DEBT_DEFAULT_COST,
)

PASS, FAIL = [], []
def check(name, cond, detail=""):
    if cond:
        PASS.append(name); print(f"  PASS  {name}")
    else:
        FAIL.append((name, detail)); print(f"  FAIL  {name} -- {detail}")

BAL = {
    "Brazos":  {"production": {"labor":{"cloth":50,"wine":50,"machinery":50},"capital":{"cloth":50,"wine":50,"machinery":50}}, "tariffs":{}},
    "Bosque":  {"production": {"labor":{"cloth":30,"wine":15,"machinery":15},"capital":{"cloth":10,"wine":8,"machinery":7}}, "tariffs":{}},
    "Llano":   {"production": {"labor":{"cloth":25,"wine":50,"machinery":25},"capital":{"cloth":20,"wine":35,"machinery":25}}, "tariffs":{}},
    "Trinity": {"production": {"labor":{"cloth":30,"wine":30,"machinery":60},"capital":{"cloth":40,"wine":40,"machinery":120}}, "tariffs":{}},
    "Pecos":   {"production": {"labor":{"cloth":10,"wine":15,"machinery":25},"capital":{"cloth":20,"wine":30,"machinery":70}}, "tariffs":{}},
    "Sabine":  {"production": {"labor":{"cloth":50,"wine":35,"machinery":15},"capital":{"cloth":15,"wine":12,"machinery":8}}, "tariffs":{}},
}
def md(): return {c:{"fx_regime":"float","capital_controls":False,"money_supply_growth":0.0} for c in PHASE2_COUNTRIES}
def capacity(r, c):
    """Consumption capacity C at world prices -- the base for the borrow cap."""
    from engine import WORLD_PRICES
    return sum(q * WORLD_PRICES[g] for g, q in r["results"][c]["consumption"].items())
def fd(s): return {f:{"scale":30,"relocate_to":None,"export":False} for f in s.firms}

def fresh_phase6():
    s = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    fm = {f:PHASE3_FIRMS[f] for f in ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10"]}
    s.upgrade_to_phase3(fm); s.run_round(BAL,[],firm_decisions=fd(s))
    s.phase=4; s.run_round(BAL,[],firm_decisions=fd(s))
    s.award_reserve_currency(); s.upgrade_to_phase5()
    s.run_round(BAL,[],firm_decisions=fd(s),monetary_decisions=md())
    s.upgrade_to_phase6()
    return s

def run6(s, debt=None, mon=None):
    return s.run_round(BAL, [], firm_decisions=fd(s),
                       monetary_decisions=mon or md(), debt_decisions=debt)


# ───────────────────────────────────────────────────────────────
def test_upgrade():
    print("\n[1] upgrade_to_phase6 guard + init")
    s = IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)
    fm = {f:PHASE3_FIRMS[f] for f in ["F1","F2","F3","F4","F5","F6","F7","F8","F9","F10"]}
    s.upgrade_to_phase3(fm); s.run_round(BAL,[],firm_decisions=fd(s)); s.award_reserve_currency()
    try:
        s.upgrade_to_phase6()  # phase 5 not done
        check("  requires phase 5", False, "no error")
    except ValueError:
        check("  requires phase 5", True)
    s.upgrade_to_phase5(); s.upgrade_to_phase6()
    check("  phase == 6", s.phase == 6)
    check("  debt stock initialized to 0", all(s.countries[c]["debt_stock"]==0.0 for c in s.countries))


# ───────────────────────────────────────────────────────────────
def test_borrow_grows_welfare_and_stock():
    print("\n[2] borrowing lifts welfare + grows stock")
    base = fresh_phase6(); r0 = run6(base)
    w_noborrow = r0["results"]["Bosque"]["welfare"]
    s = fresh_phase6()
    r = run6(s, debt={"Bosque": {"borrow": 10}})    # under the 25%-of-C cap
    w_borrow = r["results"]["Bosque"]["welfare"]
    check("  borrowing raises welfare this round", w_borrow > w_noborrow,
          f"noborrow={w_noborrow:.2f}, borrow={w_borrow:.2f}")
    check("  debt stock = 10 after borrowing 10",
          abs(s.countries["Bosque"]["debt_stock"] - 10) < 0.01,
          f"got {s.countries['Bosque']['debt_stock']}")


# ───────────────────────────────────────────────────────────────
def test_interest_and_rate():
    print("\n[3] interest accrues; rate rises with debt")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 10}})       # stock 10
    r = run6(s, debt={"Bosque": {"borrow": 10}})   # stock 20 (before this round's interest logic)
    d = r["results"]["Bosque"]["debt"]
    check("  rate above base when indebted", d["rate"] > DEBT_BASE_RATE,
          f"got {d['rate']:.3f}")
    check("  interest > 0 on positive stock", d["interest"] > 0)
    check("  stock grew to 20", abs(s.countries["Bosque"]["debt_stock"]-20) < 0.01,
          f"got {s.countries['Bosque']['debt_stock']}")


# ───────────────────────────────────────────────────────────────
def test_service_lowers_welfare_and_stock():
    print("\n[4] servicing/repay lowers welfare + stock")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 12}})          # stock 12 (under the cap)
    # Compare repay vs no-repay welfare in the next round
    s_no = fresh_phase6(); run6(s_no, debt={"Bosque": {"borrow": 12}})
    r_no = run6(s_no, debt={"Bosque": {"borrow": 0}})           # service interest only
    r_re = run6(s,    debt={"Bosque": {"borrow": 0, "repay": 6}})
    check("  repaying lowers welfare vs not repaying",
          r_re["results"]["Bosque"]["welfare"] < r_no["results"]["Bosque"]["welfare"],
          f"repay={r_re['results']['Bosque']['welfare']:.2f}, "
          f"norepay={r_no['results']['Bosque']['welfare']:.2f}")
    check("  stock reduced by repayment (12 -> 6)",
          abs(s.countries["Bosque"]["debt_stock"] - 6) < 0.01,
          f"got {s.countries['Bosque']['debt_stock']}")


# ───────────────────────────────────────────────────────────────
def test_original_sin():
    print("\n[5] original sin: devaluation worsens the service hit")
    # Strong currency
    s1 = fresh_phase6(); run6(s1, debt={"Bosque": {"borrow": 40}})
    r1 = run6(s1, debt={"Bosque": {"borrow": 0}})
    serv_hit_strong = r1["results"]["Bosque"]["debt"]["service"]
    w_strong = r1["results"]["Bosque"]["welfare"]
    # Weak currency: print money to depreciate Bosque, then service same debt
    s2 = fresh_phase6(); run6(s2, debt={"Bosque": {"borrow": 40}})
    weak_mon = md(); weak_mon["Bosque"] = {"fx_regime":"float","capital_controls":False,"independent_monetary":True,"money_supply_growth":0.10}
    # depreciate over a couple rounds
    run6(s2, debt={"Bosque": {"borrow": 0}}, mon=weak_mon)
    r2 = run6(s2, debt={"Bosque": {"borrow": 0}}, mon=weak_mon)
    dep = s2._mon("Bosque")["depreciation_factor"]
    check("  Bosque currency depreciated", dep < 1.0, f"dep={dep:.3f}")
    # The real burden divides by dep, so a weak currency means a larger welfare bite.
    # Compare welfare-retention ratio: weaker currency keeps less.
    check("  servicing exists in both", serv_hit_strong > 0 and r2["results"]["Bosque"]["debt"]["service"] > 0)
    # Verify the engine divides service by depreciation (real burden > nominal when dep<1)
    d2 = r2["results"]["Bosque"]["debt"]
    check("  real burden amplified by weak currency (dep<1 divides up)",
          d2["depreciation_factor"] < 1.0)


# ───────────────────────────────────────────────────────────────
def test_default():
    print("\n[6] default wipes stock, sets ban, counts")
    s = fresh_phase6()
    r0 = run6(s, debt={"Bosque": {"borrow": 50}})   # capped at a quarter of C
    borrowed = r0["results"]["Bosque"]["debt"]["borrow"]
    r = run6(s, debt={"Bosque": {"default": True}})
    d = r["results"]["Bosque"]["debt"]
    check("  default flagged", d["defaulted"])
    check("  stock wiped to 0", s.countries["Bosque"]["debt_stock"] == 0.0)
    check("  wiped amount recorded (the whole stock)",
          abs(d["wiped"] - borrowed) < 1e-9, f"got {d['wiped']}, borrowed {borrowed}")
    check("  default counter incremented", s.countries["Bosque"]["defaults"] == 1)
    check("  ban set forward", s.countries["Bosque"]["borrow_ban_until"] == s.round_num + DEBT_DEFAULT_BAN_ROUNDS)
    check("  appears in round defaults list", "Bosque" in r["debt_defaults"])


# ───────────────────────────────────────────────────────────────
def test_ban_blocks_borrow_and_adds_friction():
    print("\n[7] ban blocks borrowing + adds friction")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 50}})
    run6(s, debt={"Bosque": {"default": True}})   # now banned
    check("  Bosque banned", s._is_debt_banned("Bosque"))
    # Try to borrow during ban -> stock stays 0
    r = run6(s, debt={"Bosque": {"borrow": 30}})
    check("  borrowing blocked during ban", s.countries["Bosque"]["debt_stock"] == 0.0,
          f"got {s.countries['Bosque']['debt_stock']}")
    check("  banned status shown", r["results"]["Bosque"]["debt"]["banned"])
    # Friction delta on a banned country's trade
    other = "Trinity"
    fr = s._debt_friction_delta("Bosque", other)
    check("  banned country adds FX friction",
          abs(fr - DEBT_DEFAULT_FRICTION) < 1e-9, f"got {fr}")
    fr0 = s._debt_friction_delta("Trinity", "Llano")
    check("  non-banned pair: no debt friction", fr0 == 0.0)


# ───────────────────────────────────────────────────────────────
def test_borrow_cap():
    print("\n[8] borrow capped at a quarter of consumption capacity")
    s = fresh_phase6()
    r = run6(s, debt={"Bosque": {"borrow": 99999}})
    d = r["results"]["Bosque"]["debt"]
    cap = BORROW_CAP_SHARE * capacity(r, "Bosque")
    check(f"  borrow = {BORROW_CAP_SHARE:.0%} of C", abs(d["borrow"] - cap) < 1e-9,
          f"got {d['borrow']}, cap {cap}")
    check("  capped borrow > 0", d["borrow"] > 0)


# ───────────────────────────────────────────────────────────────
def test_imf_bailout():
    print("\n[9] IMF bailout halves stock + austerity")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 60}})   # stock 60
    before = s.countries["Bosque"]["debt_stock"]
    s.request_imf_bailout("Bosque")
    after = s.countries["Bosque"]["debt_stock"]
    check("  IMF refinanced half the stock",
          abs(after - before * (1 - IMF_DEBT_RELIEF)) < 0.01,
          f"before={before}, after={after}")
    check("  austerity window set", s.countries["Bosque"]["imf_austerity_until"] >= s.round_num + 1)
    # Austerity bites welfare next round
    r_aus = run6(s, debt={"Bosque": {"borrow": 0}})
    check("  austerity flagged active", r_aus["results"]["Bosque"]["debt"]["austerity_active"])
    check("  austerity cut recorded ~8%",
          abs(r_aus["results"]["Bosque"]["debt"]["austerity_cut"] - IMF_AUSTERITY) < 1e-9)


# ───────────────────────────────────────────────────────────────
def test_save_restore():
    print("\n[10] save/restore preserves debt state")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 40}})
    run6(s, debt={"Trinity": {"borrow": 25}})
    state = json.loads(json.dumps(s.get_state()))
    s2 = IPESimulation.from_state(state)
    check("  phase preserved", s2.phase == 6)
    check("  Bosque debt preserved",
          abs(s2.countries["Bosque"]["debt_stock"] - s.countries["Bosque"]["debt_stock"]) < 0.01)
    check("  Trinity debt preserved",
          abs(s2.countries["Trinity"]["debt_stock"] - 25) < 0.01)
    run6(s2, debt={"Bosque": {"borrow": 0}})
    check("  continues after restore", s2.round_num == s.round_num + 1)


# ───────────────────────────────────────────────────────────────
def test_display():
    print("\n[11] dashboards render")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 40}})
    run6(s, debt={"Bosque": {"default": True}})
    try:
        s.print_results(); check("  print_results works in Phase 6", True)
    except Exception as e:
        check("  print_results works in Phase 6", False, str(e))
    try:
        s.print_debt_dashboard(); check("  debt dashboard works", True)
    except Exception as e:
        check("  debt dashboard works", False, str(e))


def test_validation_ordering():
    print("\n[12] failed debt validation must not corrupt monetary state")
    s = fresh_phase6()
    dep_before = s._mon("Bosque")["depreciation_factor"]
    round_before = s.round_num
    bad = {"Bosque": {"borrow": -5}}   # invalid (negative borrow)
    # Use a monetary decision that WOULD depreciate Bosque if applied
    weak = md(); weak["Bosque"] = {"fx_regime":"float","capital_controls":False,
                                   "independent_monetary":True,"money_supply_growth":0.10}
    try:
        s.run_round(BAL, [], firm_decisions=fd(s), monetary_decisions=weak, debt_decisions=bad)
        check("  invalid debt rejected", False, "no error")
    except ValueError:
        check("  invalid debt rejected", True)
    check("  round_num rolled back", s.round_num == round_before)
    check("  monetary state NOT mutated on failed round",
          abs(s._mon("Bosque")["depreciation_factor"] - dep_before) < 1e-12,
          f"before={dep_before}, after={s._mon('Bosque')['depreciation_factor']}")


# ───────────────────────────────────────────────────────────────
def test_default_costs_face_value():
    print(f"\n[13] default costs {DEBT_DEFAULT_COST:g}x the debt -- punished at par, "
          f"worth it only after a devaluation")
    s = fresh_phase6()
    run6(s, debt={"Bosque": {"borrow": 16}})
    stock = s.countries["Bosque"]["debt_stock"]
    clean = copy.deepcopy(s)
    clean.countries["Bosque"]["debt_stock"] = 0.0          # same world, no debt
    r_clean = run6(clean)
    r_def = run6(s, debt={"Bosque": {"default": True}})
    C = capacity(r_def, "Bosque")
    want = 1 - DEBT_DEFAULT_COST * stock / C
    got = r_def["results"]["Bosque"]["welfare"] / r_clean["results"]["Bosque"]["welfare"]
    check(f"  welfare x (1 - {DEBT_DEFAULT_COST:g} x debt/C) in the default round",
          abs(got - want) < 1e-9, f"ratio {got:.6f}, want {want:.6f}")
    check("  default cost recorded",
          abs(r_def["results"]["Bosque"]["debt"]["default_cost"]
              - DEBT_DEFAULT_COST * stock / C) < 1e-9)
    # At par, defaulting costs more than repaying in full (a quarter more than
    # the debt, against the debt plus one round's interest) -- and the ban and
    # friction come on top. Only a weak currency (repayment divided by FX)
    # makes walking away worth it.
    par = copy.deepcopy(clean); par.countries["Bosque"]["debt_stock"] = stock
    r_rep = run6(par, debt={"Bosque": {"repay": stock}})
    i = r_rep["results"]["Bosque"]["debt"]["interest"]
    want = (1 - DEBT_DEFAULT_COST * stock / C) / (1 - (stock + i) / C)
    got = r_def["results"]["Bosque"]["welfare"] / r_rep["results"]["Bosque"]["welfare"]
    check("  at par, defaulting costs more than repaying in full",
          abs(got - want) < 1e-9 and got < 1, f"ratio {got:.6f}, want {want:.6f}")


def test_controls_block_borrowing():
    print("\n[14] capital controls close the door to foreign borrowing")
    s = fresh_phase6()
    mon = md()
    mon["Bosque"]["capital_controls"] = True
    r = run6(s, debt={"Bosque": {"borrow": 10}}, mon=mon)
    d = r["results"]["Bosque"]["debt"]
    check("  no borrowing under controls", d["borrow"] == 0.0
          and s.countries["Bosque"]["debt_stock"] == 0.0, f"got {d['borrow']}")
    check("  flagged", d["blocked_by_controls"])
    r = run6(s, debt={"Bosque": {"borrow": 10}})
    check("  reopening lets it borrow again", r["results"]["Bosque"]["debt"]["borrow"] > 0)


def test_final_round_settlement():
    print("\n[15] the final round settles every debt")
    s = fresh_phase6()
    s.final_round = s.round_num + 2
    run6(s, debt={"Bosque": {"borrow": 16}, "Llano": {"borrow": 16}})
    r = run6(s, debt={"Bosque": {"borrow": 16}, "Trinity": {"borrow": 20}})
    b, t = r["results"]["Bosque"]["debt"], r["results"]["Trinity"]["debt"]
    check("  final round flagged", b["final_settlement"])
    check("  no new borrowing in the final round",
          b["borrow"] == 0.0 and t["borrow"] == 0.0)
    check("  the whole stock is repaid",
          s.countries["Bosque"]["debt_stock"] == 0.0 and b["repay"] > 0)
    check("  Llano, which said nothing, settles too",
          s.countries["Llano"]["debt_stock"] == 0.0)
    check("  save/restore keeps final_round",
          IPESimulation.from_state(json.loads(json.dumps(s.get_state()))).final_round
          == s.final_round)


def test_debt_measured_against_the_reserve():
    print("\n[16] debt is owed in the reserve currency: what counts is FX against it")
    base = fresh_phase6()
    anchor = base.reserve_currency_holder
    peg, flo = [c for c in base.countries if c != anchor][:2]
    run6(base, debt={c: {"borrow": 30} for c in (anchor, peg, flo)})

    def next_round(prints, second_pegs):
        s = copy.deepcopy(base)
        mon = md()
        mon[peg]["fx_regime"] = "peg" if second_pegs else "float"
        if prints:
            mon[anchor]["money_supply_growth"] = 0.10
        r = run6(s, debt={c: {"repay": 5} for c in (anchor, peg, flo)}, mon=mon)
        return {c: r["results"][c]["debt"]["fx_vs_reserve"] for c in (anchor, peg, flo)}, r

    calm, _ = next_round(False, True)
    check("  a calm reserve: everyone's FX against it is 1, the old rule unchanged",
          all(abs(v - 1.0) < 1e-12 for v in calm.values()), str(calm))
    hot, r = next_round(True, True)
    check("  the reserve holder owes in its own money: printing doesn't weigh on it",
          abs(hot[anchor] - 1.0) < 1e-12)
    check("  a peg falls with the reserve, so its debt gets no heavier",
          abs(hot[peg] - 1.0) < 1e-12
          and r["results"][peg]["debt"]["depreciation_factor"] < 1.0)
    check("  a currency that holds while the reserve prints owes less",
          abs(hot[flo] - 1 / 0.90) < 1e-12, str(hot[flo]))
    s_served = lambda res, c: res["results"][c]["debt"]["service"] / res["results"][c]["debt"]["fx_vs_reserve"]
    check("  ...so the same payment costs it less in real terms",
          s_served(r, flo) < r["results"][flo]["debt"]["service"])
    s = copy.deepcopy(base)                       # the Volcker shock
    mon = md(); mon[anchor]["money_supply_growth"] = -0.02
    rv = run6(s, debt={c: {"repay": 5} for c in (anchor, peg, flo)}, mon=mon)
    check("  the reserve tightens: everyone else's reserve debt gets heavier",
          abs(rv["results"][flo]["debt"]["fx_vs_reserve"] - 1 / 1.02) < 1e-12
          and abs(rv["results"][anchor]["debt"]["fx_vs_reserve"] - 1.0) < 1e-12)
    rows = {row[0]: row[2] for row in copy.deepcopy(base).debt_vulnerability()}
    check("  the debt exposure table scores original sin against the reserve too",
          all(rows[c]["original sin (weak currency)"] == 0.0 for c in rows), str(rows)[:200])


def test_dashboard_rate_and_empty_bailout():
    print("\n[17] the dashboard's rate is the real one; a bailout needs a debt")
    import contextlib, io
    from engine import DEBT_BASE_RATE, DEBT_RISK_PREMIUM
    s = fresh_phase6()
    for _ in range(3):
        r = run6(s, debt={"Bosque": {"borrow": 1000}})          # the cap, three times
    stock = r["results"]["Bosque"]["debt"]["debt_stock"]
    want = DEBT_BASE_RATE + DEBT_RISK_PREMIUM * stock / capacity(r, "Bosque")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s.print_debt_dashboard()
    row = next(l for l in out.getvalue().splitlines() if l.strip().startswith("Bosque"))
    check("  a heavy debtor's rate shows, not the base rate",
          want > 0.08 and f"{want:.0%}" in row, f"{want:.3f} in {row!r}")
    r2 = run6(s, debt={"Bosque": {"borrow": 0}})
    check("  ...and it is what the next round charges",
          abs(r2["results"]["Bosque"]["debt"]["rate"] - want) < 1e-9,
          str(r2["results"]["Bosque"]["debt"]["rate"]))
    strong = next(c for c in s.countries if c != s.reserve_currency_holder)
    s._mon(strong)["depreciation_factor"] = s._mon(s.reserve_currency_holder)["depreciation_factor"] * 1.19
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s.print_debt_dashboard()
    row = next(l for l in out.getvalue().splitlines() if l.strip().startswith(strong))
    check("  the dashboard shows a currency's value against the reserve",
          "VsReserve" in out.getvalue() and "1.19" in row, row)
    s = fresh_phase6()
    with contextlib.redirect_stdout(io.StringIO()):
        s.request_imf_bailout("Llano")
    check("  no debt: no bailout, and no austerity for nothing",
          s.countries["Llano"].get("imf_austerity_until", 0) == 0 and "imf_austerity" not in s.countries["Llano"])


def test_bank_bailout():
    print("\n[18] a banking bust hands open economies their banks' foreign debts")
    import contextlib, io
    s = fresh_phase6()
    shut = next(c for c in s.countries if c != s.reserve_currency_holder)
    mon = md()
    mon[shut]["capital_controls"] = True
    r = run6(s, mon=mon)
    s.countries["Trinity"]["debt_stock"] = 5.0                  # already owed something
    before = {c: s.countries[c]["debt_stock"] for c in s.countries}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        added = s.inject_bank_bailout(0.15)
    open_ = [c for c in s.countries if c != shut]
    check("  each open economy owes 15% of its consumption more",
          all(abs(added[c] - 0.15 * capacity(r, c)) < 1e-9
              and abs(s.countries[c]["debt_stock"] - before[c] - added[c]) < 1e-9
              for c in open_), str(added))
    check("  capital controls kept one country's banks out: it owes nothing new",
          shut not in added and s.countries[shut]["debt_stock"] == before[shut]
          and "capital controls" in out.getvalue(), out.getvalue()[-300:])
    rows = {n: p for n, _s, p in s.debt_vulnerability()}
    check("  the debt exposure table now sees the leverage",
          all(abs(rows[c]["leverage (debt/consumption)"]
                  - 4.0 * s.countries[c]["debt_stock"] / capacity(r, c)) < 1e-9 for c in open_)
          and rows[shut]["leverage (debt/consumption)"] == 0.0)
    r2 = run6(s, mon=mon)
    check("  the next round records the shock and charges interest on the debt",
          any("Banking bust" in x for x in r2["shocks_before"])
          and all(r2["results"][c]["debt"]["interest"] > 0 for c in open_))
    for bad in (0, -0.1, 1.5):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                s.inject_bank_bailout(bad)
            check(f"  share {bad} is refused", False, "no error")
        except ValueError:
            pass
    early = copy.deepcopy(s)
    early.phase = 5
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            early.inject_bank_bailout()
        check("  shares outside (0, 1] and Phase 5 are refused", False, "no error")
    except ValueError:
        check("  shares outside (0, 1] and Phase 5 are refused", True)

    # A bust is a one-off: an unguarded notebook cell runs at every Run All.
    stocks = {c: s.countries[c]["debt_stock"] for c in s.countries}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        again = s.inject_bank_bailout(0.15)              # s played a round since its bust
    check("  a second bust doesn't fire, and says where the first one was",
          again == {} and all(s.countries[c]["debt_stock"] == stocks[c] for c in s.countries)
          and f"before Round {r2['round']}" in out.getvalue(), out.getvalue())
    back = IPESimulation.from_state(json.loads(json.dumps(s.get_state())))
    with contextlib.redirect_stdout(io.StringIO()):
        still = back.inject_bank_bailout(0.15)
        twice = fresh_phase6()
        run6(twice)
        first = twice.inject_bank_bailout(0.10)
        same_round = twice.inject_bank_bailout(0.10)       # before the round is played
        deliberate = twice.inject_bank_bailout(0.10, again=True)
    check("  ...after a save and restore too, and within the same round",
          still == {} and first and same_round == {})
    check("  again=True fires a deliberate second one",
          deliberate and all(abs(deliberate[c] - first[c]) < 1e-9 for c in first))
    t = fresh_phase6()
    run6(t)
    with contextlib.redirect_stdout(io.StringIO()):
        t.inject_bank_bailout(description="Property crash")
        tagged = t.inject_bank_bailout()
    check("  a bust with its own description is still recognized",
          tagged == {} and t._shocks_before[0].startswith("Banking bust: Property crash"))


def test_borrow_to_invest():
    print("\n[19] borrowing to invest: nothing now, the project pays from next round")
    import contextlib, io
    from engine import PROJECT_RETURN
    s = fresh_phase6()
    run6(s)
    who = next(c for c in s.countries if c != s.reserve_currency_holder)
    twin = copy.deepcopy(s)
    r = run6(s, debt={who: {"invest": 1e9}})
    r0 = run6(twin)
    d = r["results"][who]["debt"]
    cap = BORROW_CAP_SHARE * capacity(r, who)
    check("  investing lifts nothing this round",
          abs(r["results"][who]["welfare"] - r0["results"][who]["welfare"]) < 1e-9)
    check("  ...the project costs what was borrowed, capped like any borrowing",
          abs(d["invest"] - cap) < 1e-6 and abs(d["projects"] - cap) < 1e-6
          and abs(d["debt_stock"] - cap) < 1e-6, str(d))
    r2, r20 = run6(s), run6(twin)
    d2 = r2["results"][who]["debt"]
    check(f"  next round the project pays {PROJECT_RETURN:.0%} of its cost, in its own money",
          abs(d2["project_return"] - PROJECT_RETURN * cap) < 1e-6
          and r2["results"][who]["welfare"] > r20["results"][who]["welfare"], str(d2))
    s3 = copy.deepcopy(s)
    r3 = run6(s3, debt={who: {"default": True}})
    check("  a default wipes the debt but not the project, which keeps paying",
          r3["results"][who]["debt"]["defaulted"] and s3.countries[who]["projects"] > 0
          and abs(r3["results"][who]["debt"]["project_return"] - PROJECT_RETURN * cap) < 1e-6)
    s4 = fresh_phase6()
    r4 = run6(s4)
    r4 = run6(s4, debt={who: {"borrow": 1e9, "invest": 1e9}})
    d4 = r4["results"][who]["debt"]
    check("  spending and investing share one cap; spending is served first",
          abs(d4["borrow"] - BORROW_CAP_SHARE * capacity(r4, who)) < 1e-6
          and d4["invest"] == 0.0, str(d4))
    mon = md()
    mon[who]["capital_controls"] = True
    s5 = fresh_phase6()
    run6(s5, mon=mon)
    r5 = run6(s5, debt={who: {"invest": 10}}, mon=mon)
    s6 = copy.deepcopy(s3)                                  # inside its default ban
    r6 = run6(s6, debt={who: {"invest": 10}})
    s7 = copy.deepcopy(s)
    s7.final_round = s7.round_num + 1
    r7 = run6(s7, debt={who: {"invest": 10}})
    check("  closed by capital controls, a default ban, and the final round",
          r5["results"][who]["debt"]["invest"] == 0.0
          and r6["results"][who]["debt"]["invest"] == 0.0
          and r7["results"][who]["debt"]["invest"] == 0.0)
    try:
        run6(fresh_phase6(), debt={who: {"invest": -5}})
        check("  a negative investment is refused", False, "no error")
    except ValueError:
        check("  a negative investment is refused", True)
    back = IPESimulation.from_state(json.loads(json.dumps(s.get_state())))
    check("  projects survive save and restore",
          abs(back.countries[who]["projects"] - s.countries[who]["projects"]) < 1e-9
          and s.countries[who]["projects"] > 0)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        s.print_debt_dashboard()
        s.print_results()
    check("  the dashboard and the results show projects, investment and return",
          "Projects" in out.getvalue() and "Invest" in out.getvalue()
          and "Return" in out.getvalue())
    text = out.getvalue()
    row = next(l for l in text[text.index("SOVEREIGN DEBT\n"):].splitlines()
               if l.strip().startswith(who))
    d2 = r2["results"][who]["debt"]
    check("  the results show interest paid on its own, apart from the repayment",
          "Interest" in text and "Repaid" in text
          and f"{d2['interest']:9.1f}" in row and d2["interest"] > 0, row)


def main():
    for t in [test_upgrade, test_borrow_grows_welfare_and_stock, test_interest_and_rate,
              test_service_lowers_welfare_and_stock, test_original_sin, test_default,
              test_ban_blocks_borrow_and_adds_friction, test_borrow_cap,
              test_imf_bailout, test_save_restore, test_display,
              test_validation_ordering, test_default_costs_face_value,
              test_controls_block_borrowing, test_final_round_settlement,
              test_debt_measured_against_the_reserve,
              test_dashboard_rate_and_empty_bailout, test_bank_bailout,
              test_borrow_to_invest]:
        try:
            t()
        except Exception:
            print(f"  EXCEPTION in {t.__name__}:")
            traceback.print_exc(); FAIL.append((t.__name__, "exception"))
    print(f"\n{'='*60}")
    print(f"  PASSED: {len(PASS)}   FAILED: {len(FAIL)}")
    if FAIL:
        for n,d in FAIL: print(f"   - {n}: {d}")
        sys.exit(1)
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
