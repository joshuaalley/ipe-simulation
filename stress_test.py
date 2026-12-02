"""
Stress test the IPE simulation engine across normal, edge, and weird inputs.
Each TEST function prints PASS / FAIL.
Run:  python stress_test.py
"""
import sys, traceback, math
import matplotlib
matplotlib.use("Agg")  # headless

from engine import (
    IPESimulation,
    PHASE1_COUNTRIES, PHASE1_GOODS,
    PHASE2_COUNTRIES, PHASE2_GOODS,
)

PASS, FAIL = [], []

def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print(f"  PASS  {name}")
    else:
        FAIL.append((name, detail))
        print(f"  FAIL  {name} -- {detail}")

def fresh_phase1():
    return IPESimulation(PHASE1_COUNTRIES, PHASE1_GOODS, phase=1)

def fresh_phase2():
    return IPESimulation(PHASE2_COUNTRIES, PHASE2_GOODS, phase=2)


# ────────────────────────────────────────────────────────────────────
# 1. Baseline autarky balanced
# ────────────────────────────────────────────────────────────────────
def test_phase1_balanced_autarky():
    print("\n[1] phase 1 balanced autarky")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 30, "wine": 30}},
        "Llano":  {"production": {"cloth": 50, "wine": 50}},
        "Trinity":  {"production": {"cloth": 60, "wine": 60}},
        "Pecos":  {"production": {"cloth": 25, "wine": 25}},
        "Sabine": {"production": {"cloth": 50, "wine": 50}},
    }
    r = sim.run_round(dec, [])
    for name in PHASE1_COUNTRIES:
        w = r["results"][name]["welfare"]
        check(f"  {name} welfare > 0", w > 0, f"got {w}")
        check(f"  {name} gains_pct == 0 in autarky",
              r["results"][name]["gains_from_trade_pct"] == 0.0,
              f"got {r['results'][name]['gains_from_trade_pct']}")


# ────────────────────────────────────────────────────────────────────
# 2. Full specialization in autarky -> welfare 0 (Cobb-Douglas)
# ────────────────────────────────────────────────────────────────────
def test_phase1_full_specialization_autarky():
    print("\n[2] phase 1 FULL specialization, no trade -> welfare = 0")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 150, "wine": 0}},
        "Bosque":  {"production": {"cloth": 60,  "wine": 0}},
        "Llano":  {"production": {"cloth": 0,   "wine": 100}},
        "Trinity":  {"production": {"cloth": 120, "wine": 0}},
        "Pecos":  {"production": {"cloth": 50,  "wine": 0}},
        "Sabine": {"production": {"cloth": 0,   "wine": 100}},
    }
    r = sim.run_round(dec, [])
    for name in PHASE1_COUNTRIES:
        w = r["results"][name]["welfare"]
        check(f"  {name} welfare = 0 (missing one good)", w == 0.0, f"got {w}")
        # gains_pct should be 0 (welfare = 0 AND no_trade = 0)
        check(f"  {name} gains_pct = 0 (both zero)",
              r["results"][name]["gains_from_trade_pct"] == 0.0,
              f"got {r['results'][name]['gains_from_trade_pct']}")


# ────────────────────────────────────────────────────────────────────
# 3. Specialization + trade -> gains_pct = inf when no_trade=0 but trade>0
# ────────────────────────────────────────────────────────────────────
def test_phase1_specialization_with_trade():
    print("\n[3] phase 1 specialization + trade -> inf gains for specializers")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 75,  "wine": 75}},  # balanced
        "Bosque":  {"production": {"cloth": 60,  "wine": 0}},   # full spec
        "Llano":  {"production": {"cloth": 0,   "wine": 100}}, # full spec
        "Trinity":  {"production": {"cloth": 80,  "wine": 40}},
        "Pecos":  {"production": {"cloth": 25,  "wine": 25}},
        "Sabine": {"production": {"cloth": 30,  "wine": 70}},
    }
    trades = [
        ("Bosque", "Llano", "cloth", 100, "wine", 80),
    ]
    r = sim.run_round(dec, trades)
    bosque_gain = r["results"]["Bosque"]["gains_from_trade_pct"]
    llano_gain = r["results"]["Llano"]["gains_from_trade_pct"]
    check("  Bosque gains = inf (autarky welfare was 0)",
          bosque_gain == float("inf"), f"got {bosque_gain}")
    check("  Llano gains = inf (autarky welfare was 0)",
          llano_gain == float("inf"), f"got {llano_gain}")
    brazos_gain = r["results"]["Brazos"]["gains_from_trade_pct"]
    check("  Brazos (didn't trade) gains_pct = 0", brazos_gain == 0.0,
          f"got {brazos_gain}")
    # print_results should not crash on inf
    try:
        sim.print_results()
        check("  print_results handles inf gains", True)
    except Exception as e:
        check("  print_results handles inf gains", False, str(e))


# ────────────────────────────────────────────────────────────────────
# 4. Validation failures
# ────────────────────────────────────────────────────────────────────
def test_validation_failures():
    print("\n[4] validation rejects bad inputs")
    sim = fresh_phase1()

    # Over-allocation
    dec = {n: {"production": {"cloth": 0, "wine": 0}} for n in PHASE1_COUNTRIES}
    dec["Brazos"]["production"]["cloth"] = 200  # too much
    try:
        sim.run_round(dec, [])
        check("  over-allocation rejected", False, "no error raised")
    except ValueError:
        check("  over-allocation rejected", True)

    # Negative
    sim2 = fresh_phase1()
    dec = {n: {"production": {"cloth": 100, "wine": 50}} for n in PHASE1_COUNTRIES}
    dec["Brazos"]["production"] = {"cloth": 200, "wine": -50}  # sums to 150 but negative
    try:
        sim2.run_round(dec, [])
        check("  negative labor rejected", False, "no error raised")
    except ValueError:
        check("  negative labor rejected", True)

    # Missing country
    sim3 = fresh_phase1()
    dec = {n: {"production": {"cloth": 50, "wine": 50}} for n in PHASE1_COUNTRIES if n != "Pecos"}
    try:
        sim3.run_round(dec, [])
        check("  missing country rejected", False, "no error raised")
    except (ValueError, KeyError):
        check("  missing country rejected", True)

    # Bad tariff rate
    sim4 = fresh_phase1()
    dec = {n: {"production": {"cloth": 25 * (sim4.countries[n]['labor']//50),
                              "wine":  sim4.countries[n]['labor'] - 25 * (sim4.countries[n]['labor']//50)}}
           for n in PHASE1_COUNTRIES}
    # Fix Brazos (150)
    dec["Brazos"]["production"] = {"cloth": 75, "wine": 75}
    dec["Brazos"]["tariffs"] = {"Bosque": {"cloth": 1.5}}  # >100%
    try:
        sim4.run_round(dec, [])
        check("  tariff > 1.0 rejected", False, "no error raised")
    except ValueError:
        check("  tariff > 1.0 rejected", True)

    # Round counter should not have incremented after failures
    check("  round_num still 0 after failures", sim4.round_num == 0,
          f"got {sim4.round_num}")


# ────────────────────────────────────────────────────────────────────
# 5. Floating-point tolerance on allocation sums
# ────────────────────────────────────────────────────────────────────
def test_allocation_tolerance():
    print("\n[5] allocation off by tolerance")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 74.7, "wine": 75.0}},  # 149.7, off by 0.3 < 0.5
        "Bosque":  {"production": {"cloth": 30,  "wine": 30}},
        "Llano":  {"production": {"cloth": 50,  "wine": 50}},
        "Trinity":  {"production": {"cloth": 60,  "wine": 60}},
        "Pecos":  {"production": {"cloth": 25,  "wine": 25}},
        "Sabine": {"production": {"cloth": 50,  "wine": 50}},
    }
    try:
        sim.run_round(dec, [])
        check("  tolerance accepts 0.3 deviation", True)
    except Exception as e:
        check("  tolerance accepts 0.3 deviation", False, str(e))

    # Above tolerance
    sim2 = fresh_phase1()
    dec["Brazos"]["production"] = {"cloth": 74.0, "wine": 75.0}  # 149.0, off by 1.0
    try:
        sim2.run_round(dec, [])
        check("  tolerance rejects 1.0 deviation", False, "accepted")
    except ValueError:
        check("  tolerance rejects 1.0 deviation", True)


# ────────────────────────────────────────────────────────────────────
# 6. Trade order dependence
# ────────────────────────────────────────────────────────────────────
def test_trade_order_dependence():
    print("\n[6] trade order dependence (over-export)")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 60, "wine": 0}},  # 240 cloth
        "Llano":  {"production": {"cloth": 0,  "wine": 100}},
        "Trinity":  {"production": {"cloth": 60, "wine": 60}},
        "Pecos":  {"production": {"cloth": 25, "wine": 25}},
        "Sabine": {"production": {"cloth": 0,  "wine": 100}},
    }
    # Bosque has 240 cloth. Try two trades each demanding 150 cloth -> second fails
    trades = [
        ("Bosque", "Llano",  "cloth", 150, "wine", 60),  # ok (90 left)
        ("Bosque", "Sabine", "cloth", 150, "wine", 50),  # fail
    ]
    r = sim.run_round(dec, trades)
    log = "\n".join(r["trade_log"])
    check("  second trade fails (FAILED in log)", "FAILED" in log,
          f"log:\n{log}")
    # Reverse order: same trades, swapped -> still second fails
    sim2 = fresh_phase1()
    trades2 = [
        ("Bosque", "Sabine", "cloth", 150, "wine", 50),
        ("Bosque", "Llano",  "cloth", 150, "wine", 60),
    ]
    r2 = sim2.run_round(dec, trades2)
    log2 = "\n".join(r2["trade_log"])
    check("  reversed order: second still fails", "FAILED" in log2,
          f"log:\n{log2}")


# ────────────────────────────────────────────────────────────────────
# 6b. Passing on an import settles whatever order it is listed in
# ────────────────────────────────────────────────────────────────────
def test_pass_through_any_order():
    print("\n[6b] passing on an import: listing order doesn't decide it")
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 60, "wine": 0}},   # 240 cloth, no wine
        "Llano":   {"production": {"cloth": 0,  "wine": 100}},  # 300 wine
        "Trinity": {"production": {"cloth": 60, "wine": 60}},
        "Pecos":   {"production": {"cloth": 0,  "wine": 50}},   # no cloth
        "Sabine":  {"production": {"cloth": 100, "wine": 0}},   # no wine
    }
    buy = ("Bosque", "Llano", "cloth", 100, "wine", 80)    # Bosque gets 80 wine
    relay = ("Bosque", "Sabine", "wine", 30, "cloth", 40)  # ...and passes 30 on

    def play(trades, d=dec):
        r = fresh_phase1().run_round(d, trades)
        cons = {c: r["results"][c]["consumption"] for c in PHASE1_COUNTRIES}
        return r, cons

    r1, first = play([relay, buy])
    r2, second = play([buy, relay])
    log = "\n".join(r1["trade_log"])
    check("  relay listed before its supply: both settle",
          "FAILED" not in log and len(r1["trades_executed"]) == 2, f"log:\n{log}")
    check("  same outcome in either order",
          all(abs(first[c][g] - second[c][g]) < 1e-9
              for c in first for g in first[c]), f"{first}\n{second}")

    # A three-step chain listed backwards: each leg waits for the one before.
    chain = [
        ("Pecos", "Brazos", "cloth", 30, "wine", 25),   # cloth Pecos got from Llano
        ("Llano", "Pecos", "cloth", 50, "wine", 60),    # cloth Llano got from Bosque
        ("Bosque", "Llano", "cloth", 100, "wine", 80),
    ]
    r3, backwards = play(chain)
    _, forwards = play(chain[::-1])
    log3 = "\n".join(r3["trade_log"])
    check("  a chain listed backwards settles every leg",
          "FAILED" not in log3 and len(r3["trades_executed"]) == 3, f"log:\n{log3}")
    check("  ...with the same outcome as listed forwards",
          all(abs(backwards[c][g] - forwards[c][g]) < 1e-9
              for c in backwards for g in backwards[c]))

    # Can never be covered: a 50% tariff leaves Bosque 40 of the 80 wine,
    # so passing on 60 fails -- in either order -- and says what it had.
    taxed = {c: dict(d) for c, d in dec.items()}
    taxed["Bosque"]["tariffs"] = {"Llano": {"wine": 0.5}}
    too_much = ("Bosque", "Sabine", "wine", 60, "cloth", 40)
    for order in ([too_much, buy], [buy, too_much]):
        r, _ = play(order, taxed)
        log = "\n".join(r["trade_log"])
        check(f"  uncoverable relay fails ({'relay first' if order[0] is too_much else 'supply first'})",
              len(r["trades_executed"]) == 1
              and "FAILED: Bosque cannot export 60.0 wine (has 40.0)" in log,
              f"log:\n{log}")


# ────────────────────────────────────────────────────────────────────
# 6c. Goods paid as a side payment can be passed on, and the reverse
# ────────────────────────────────────────────────────────────────────
def test_pass_on_side_payment():
    print("\n[6c] passing on a side payment: trades and payments wait for each other")
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 60, "wine": 0}},   # 240 cloth, no wine
        "Llano":   {"production": {"cloth": 0,  "wine": 100}},  # 300 wine
        "Trinity": {"production": {"cloth": 60, "wine": 60}},
        "Pecos":   {"production": {"cloth": 0,  "wine": 50}},
        "Sabine":  {"production": {"cloth": 100, "wine": 0}},   # no wine
    }
    gift = ("Llano", "Bosque", "wine", 80)                  # Llano pays Bosque 80 wine
    relay = ("Bosque", "Sabine", "wine", 30, "cloth", 40)   # ...which Bosque trades on

    def play(trades, payments):
        r = fresh_phase1().run_round(dec, trades, side_payments=payments)
        return r, "\n".join(r["trade_log"] + r.get("side_payment_log", []))

    r, log = play([relay], [gift])
    check("  a trade settles on goods that came as a side payment",
          "FAILED" not in log and len(r["trades_executed"]) == 1, f"log:\n{log}")
    wine = r["results"]["Bosque"]["consumption"]["wine"]
    check("  ...and Bosque keeps the 50 wine it didn't pass on",
          abs(wine - 50) < 1e-6, f"wine {wine:.2f}")

    buy = ("Bosque", "Llano", "cloth", 100, "wine", 80)
    r, log = play([buy], [("Bosque", "Sabine", "wine", 30)])
    check("  a side payment can hand on an import",
          "FAILED" not in log and abs(r["results"]["Sabine"]["consumption"]["wine"] - 30) < 1e-6,
          f"log:\n{log}")

    r, log = play([], [("Bosque", "Sabine", "wine", 30), gift])
    check("  side payments listed backwards both land",
          "FAILED" not in log and len(r["side_payment_log"]) == 2, f"log:\n{log}")

    r, log = play([], [("Bosque", "Sabine", "wine", 30)])
    check("  one that can never be covered fails and says what it had",
          "FAILED: Bosque cannot pay 30 wine (has 0.0)" in log, f"log:\n{log}")
    check("  ...and buys the recipient no approval",
          r["results"]["Sabine"]["approval"]["net_side_payments"] == 0.0,
          f"net {r['results']['Sabine']['approval']['net_side_payments']}")


# ────────────────────────────────────────────────────────────────────
# 6d. Side payments both ways between two countries settle as a trade
# ────────────────────────────────────────────────────────────────────
def test_swap_is_a_trade():
    print("\n[6d] side payments both ways are a trade: border costs and all")
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 60, "wine": 0}},
        "Llano":   {"production": {"cloth": 0,  "wine": 100}},
        "Trinity": {"production": {"cloth": 60, "wine": 60}},
        "Pecos":   {"production": {"cloth": 0,  "wine": 50}},
        "Sabine":  {"production": {"cloth": 100, "wine": 0}},
    }
    dec["Bosque"]["tariffs"] = {"Llano": {"wine": 0.25}}
    swap = [("Bosque", "Llano", "cloth", 100), ("Llano", "Bosque", "wine", 80)]
    r = fresh_phase1().run_round(dec, [], side_payments=swap)
    t = fresh_phase1().run_round(dec, [("Bosque", "Llano", "cloth", 100, "wine", 80)])
    cons = lambda res: {c: res["results"][c]["consumption"] for c in PHASE1_COUNTRIES}
    check("  a swap settles exactly like the same trade",
          len(r["trades_executed"]) == 1
          and all(abs(cons(r)[c][g] - cons(t)[c][g]) < 1e-9
                  for c in PHASE1_COUNTRIES for g in PHASE1_GOODS),
          f"{cons(r)}\n{cons(t)}")
    wine = r["results"]["Bosque"]["consumption"]["wine"]
    check("  ...pays the tariff (Bosque gets 60 of the 80 wine)",
          abs(wine - 60) < 1e-6, f"wine {wine:.2f}")
    a, b = r["results"]["Bosque"]["approval"], t["results"]["Bosque"]["approval"]
    check("  ...counts as imports for approval, not as compensation",
          a["exposure"] > 0 and a["net_side_payments"] == 0.0
          and abs(a["approval"] - b["approval"]) < 1e-9, f"{a}\n{b}")
    check("  ...and the log says why",
          any("Bosque and Llano paid each other, so it is a trade: "
              "100 cloth for 80 wine" in l for l in r["side_payment_log"]),
          f"{r['side_payment_log']}")

    plain = fresh_phase1().run_round(dec, [])
    r = fresh_phase1().run_round(dec, [], side_payments=[("Bosque", "Sabine", "cloth", 30),
                                                         ("Sabine", "Bosque", "cloth", 10)])
    moved = (r["results"]["Sabine"]["consumption"]["cloth"]
             - plain["results"]["Sabine"]["consumption"]["cloth"])
    check("  the same good both ways nets out: only the difference moves",
          not r["trades_executed"] and abs(moved - 20) < 1e-9
          and abs(r["results"]["Sabine"]["approval"]["net_side_payments"] - 20) < 1e-9,
          f"moved {moved:.2f}, log {r['side_payment_log']}")

    # Several goods one way: one trade per pair of goods, totals kept.
    dec2 = {n: {"production": {
        "labor":   {g: PHASE2_COUNTRIES[n]["labor"] / 3 for g in PHASE2_GOODS},
        "capital": {g: PHASE2_COUNTRIES[n]["capital"] / 3 for g in PHASE2_GOODS},
    }} for n in PHASE2_COUNTRIES}
    plain = fresh_phase2().run_round(dec2, [])
    r = fresh_phase2().run_round(dec2, [], side_payments=[
        ("Brazos", "Llano", "cloth", 10), ("Brazos", "Llano", "wine", 6),
        ("Llano", "Brazos", "machinery", 4)])
    delta = {c: {g: r["results"][c]["consumption"][g] - plain["results"][c]["consumption"][g]
                 for g in PHASE2_GOODS} for c in ("Brazos", "Llano")}
    want = {"Brazos": {"cloth": -10, "wine": -6, "machinery": 4},
            "Llano":  {"cloth": 10, "wine": 6, "machinery": -4}}
    check("  two goods for one: two trades that move exactly what was sent",
          len(r["trades_executed"]) == 2
          and all(abs(delta[c][g] - want[c][g]) < 1e-9 for c in want for g in PHASE2_GOODS),
          f"{delta}")


# ────────────────────────────────────────────────────────────────────
# 7. Insane tariffs (100% destruction)
# ────────────────────────────────────────────────────────────────────
def test_side_payment_ring():
    print("\n[6e] side payments around a ring are trades too; a chain is not")
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 60, "wine": 0}},
        "Llano":   {"production": {"cloth": 0,  "wine": 100}, "tariffs": {"Bosque": {"cloth": 0.25}}},
        "Trinity": {"production": {"cloth": 60, "wine": 60}},
        "Pecos":   {"production": {"cloth": 0,  "wine": 50}},
        "Sabine":  {"production": {"cloth": 100, "wine": 0}},
    }
    ring = [("Bosque", "Llano", "cloth", 20), ("Llano", "Sabine", "wine", 20),
            ("Sabine", "Bosque", "cloth", 20)]
    r = fresh_phase1().run_round(dec, [], side_payments=ring)
    llano = r["results"]["Llano"]
    check("  each payment in a ring settles as a one-way trade",
          len(r["trades_executed"]) == 3, str(r["trades_executed"]))
    check("  ...pays the tariff (Llano gets 15 of the 20 cloth)",
          abs(llano["consumption"]["cloth"] - 15) < 1e-6, str(llano["consumption"]))
    check("  ...counts as imports for approval, not as compensation",
          llano["approval"]["exposure"] > 0 and llano["approval"]["net_side_payments"] == 0.0)
    check("  ...and the log says why, each line a one-way shipment",
          any("in a ring" in l for l in r["side_payment_log"])
          and any(l.strip().startswith("Bosque -> Llano: 20 cloth") and " for " not in l
                  for l in r["trade_log"]), f"{r['side_payment_log']} {r['trade_log']}")
    chain = [("Bosque", "Llano", "cloth", 20), ("Llano", "Sabine", "wine", 20)]
    r = fresh_phase1().run_round(dec, [], side_payments=chain)
    check("  a chain that doesn't come back stays side payments, border-free",
          not r["trades_executed"] and r["results"]["Llano"]["consumption"]["cloth"] == 20,
          str(r["trades_executed"]))


def test_bad_amounts_refused():
    print("\n[6f] negative amounts and unknown names are refused before anything moves")
    good = {n: {"production": {
        "labor":   {g: PHASE2_COUNTRIES[n]["labor"] / 3 for g in PHASE2_GOODS},
        "capital": {g: PHASE2_COUNTRIES[n]["capital"] / 3 for g in PHASE2_GOODS},
    }} for n in PHASE2_COUNTRIES}

    def refused(dec=good, trades=(), side_payments=None):
        sim = fresh_phase2()
        try:
            sim.run_round(dec, list(trades), side_payments=side_payments)
        except ValueError as e:
            return str(e) if sim.round_num == 0 and not sim.history else None
        return None

    dec = {n: dict(d) for n, d in good.items()}
    dec["Trinity"] = {"production": {"labor": {"cloth": -100, "wine": 100, "machinery": 120},
                                     "capital": good["Trinity"]["production"]["capital"]}}
    check("  negative workers in Phase 2 (the total still adds up)",
          "negative labor" in (refused(dec) or ""))
    dec["Trinity"] = {"production": {"labor": good["Trinity"]["production"]["labor"],
                                     "capital": {"cloth": -100, "wine": 100, "machinery": 200}}}
    check("  negative capital", "negative capital" in (refused(dec) or ""))
    check("  a trade with negative amounts, which would make goods from nothing",
          "0 or more" in (refused(trades=[("Bosque", "Trinity", "cloth", -30, "machinery", -5)]) or ""))
    check("  a side payment with a negative amount",
          "0 or more" in (refused(side_payments=[("Bosque", "Trinity", "cloth", -30)]) or ""))
    check("  a trade with an unknown country",
          "Atlantis" in (refused(trades=[("Atlantis", "Bosque", "cloth", 1, "wine", 1)]) or ""))
    check("  a trade with an unknown good",
          "oil" in (refused(trades=[("Trinity", "Bosque", "oil", 1, "wine", 1)]) or ""))
    check("  a trade that isn't six fields",
          "needs" in (refused(trades=[("Trinity", "Bosque", "wine")]) or ""))


def test_full_tariff():
    print("\n[7] 100% tariff destroys all imports")
    sim = fresh_phase1()
    dec = {n: {"production": {"cloth": 30 if n != "Brazos" else 75,
                              "wine":  30 if n != "Brazos" else 75}}
           for n in PHASE1_COUNTRIES}
    # Match endowments
    dec["Brazos"]["production"]  = {"cloth": 75,  "wine": 75}
    dec["Bosque"]["production"]  = {"cloth": 50,  "wine": 10}
    dec["Llano"]["production"]  = {"cloth": 0,   "wine": 100}
    dec["Trinity"]["production"]  = {"cloth": 60,  "wine": 60}
    dec["Pecos"]["production"]  = {"cloth": 25,  "wine": 25}
    dec["Sabine"]["production"] = {"cloth": 50,  "wine": 50}
    dec["Llano"]["tariffs"] = {"Bosque": {"cloth": 1.0}}  # 100%
    trades = [("Bosque", "Llano", "cloth", 100, "wine", 40)]
    r = sim.run_round(dec, trades)
    cal_cloth = r["results"]["Llano"]["consumption"]["cloth"]
    # Llano produced 0 cloth, received 100 but all destroyed -> still 0
    check("  100% tariff: Llano receives 0 cloth", cal_cloth == 0.0,
          f"got {cal_cloth}")
    losses = r["results"]["Llano"]["tariff_losses"]["cloth"]
    check("  tariff_losses = 100 cloth", losses == 100.0, f"got {losses}")


# ────────────────────────────────────────────────────────────────────
# 8. Trade quantity exceeding inventory
# ────────────────────────────────────────────────────────────────────
def test_trade_exceeds_inventory():
    print("\n[8] trade quantity > production -> rejected")
    sim = fresh_phase1()
    dec = {n: {"production": {"cloth": 0, "wine": 0}} for n in PHASE1_COUNTRIES}
    dec["Brazos"]["production"]  = {"cloth": 75,  "wine": 75}
    dec["Bosque"]["production"]  = {"cloth": 60,  "wine": 0}  # 240 cloth
    dec["Llano"]["production"]  = {"cloth": 0,   "wine": 100}  # 300 wine
    dec["Trinity"]["production"]  = {"cloth": 60,  "wine": 60}
    dec["Pecos"]["production"]  = {"cloth": 25,  "wine": 25}
    dec["Sabine"]["production"] = {"cloth": 50,  "wine": 50}
    trades = [("Bosque", "Llano", "cloth", 10000, "wine", 50)]
    r = sim.run_round(dec, trades)
    check("  oversize trade logged FAILED",
          any("FAILED" in line for line in r["trade_log"]),
          f"log:\n{r['trade_log']}")


# ────────────────────────────────────────────────────────────────────
# 9. Phase 2: labor with no capital partner -> zero output
# ────────────────────────────────────────────────────────────────────
def test_phase2_stranded_labor():
    print("\n[9] phase 2: labor with no capital -> q=0")
    sim = fresh_phase2()
    dec = {n: {"production": {
        "labor":   {"cloth": 0, "wine": 0, "machinery": 0},
        "capital": {"cloth": 0, "wine": 0, "machinery": 0},
    }} for n in PHASE2_COUNTRIES}
    # Bosque: all labor in cloth, all capital in machinery
    dec["Bosque"]["production"]["labor"]   = {"cloth": 60, "wine": 0,  "machinery": 0}
    dec["Bosque"]["production"]["capital"] = {"cloth": 0,  "wine": 0,  "machinery": 25}
    # Others: balanced enough to not crash
    for n in ("Brazos", "Llano", "Trinity", "Pecos", "Sabine"):
        L = PHASE2_COUNTRIES[n]["labor"]
        K = PHASE2_COUNTRIES[n]["capital"]
        dec[n]["production"]["labor"]   = {"cloth": L/3, "wine": L/3, "machinery": L - 2*(L/3)}
        dec[n]["production"]["capital"] = {"cloth": K/3, "wine": K/3, "machinery": K - 2*(K/3)}
    r = sim.run_round(dec, [])
    prod = r["results"]["Bosque"]["production"]
    check("  Bosque cloth=0 (no K)", prod["cloth"] == 0.0, f"got {prod['cloth']}")
    check("  Bosque machinery=0 (no L)", prod["machinery"] == 0.0, f"got {prod['machinery']}")
    # Avg wage should still be a number (not NaN)
    avg_wage = r["results"]["Bosque"]["factor_prices"]["avg_wage"]
    check("  Bosque avg_wage is finite", math.isfinite(avg_wage), f"got {avg_wage}")


# ────────────────────────────────────────────────────────────────────
# 10. Shock injection (1-level and 2-level)
# ────────────────────────────────────────────────────────────────────
def test_shocks():
    print("\n[10] inject_shock")
    sim = fresh_phase1()
    sim.inject_shock("test", {"Llano": {"productivity": {"wine": 1.5}}})
    check("  phase 1 shock applied",
          sim.countries["Llano"]["productivity"]["wine"] == 1.5,
          f"got {sim.countries['Llano']['productivity']['wine']}")
    sim.inject_shock("test", {"Brazos": {"labor": 200}})
    check("  phase 1 scalar shock applied",
          sim.countries["Brazos"]["labor"] == 200)

    sim2 = fresh_phase2()
    sim2.inject_shock("tfp shock", {
        "Bosque": {"tech": {"machinery": {"tfp": 1.5, "labor_share": 0.25, "capital_share": 0.75}}}
    })
    check("  phase 2 nested shock applied",
          sim2.countries["Bosque"]["tech"]["machinery"]["tfp"] == 1.5)


# ────────────────────────────────────────────────────────────────────
# 11. Save/restore round-trip
# ────────────────────────────────────────────────────────────────────
def test_state_roundtrip():
    print("\n[11] save/restore")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 30, "wine": 30}},
        "Llano":  {"production": {"cloth": 50, "wine": 50}},
        "Trinity":  {"production": {"cloth": 60, "wine": 60}},
        "Pecos":  {"production": {"cloth": 25, "wine": 25}},
        "Sabine": {"production": {"cloth": 50, "wine": 50}},
    }
    sim.run_round(dec, [])
    state = sim.get_state()
    sim2 = IPESimulation.from_state(state)
    check("  round_num preserved", sim2.round_num == 1)
    check("  history preserved", len(sim2.history) == 1)
    check("  phase preserved", sim2.phase == 1)
    # Can continue running
    sim2.run_round(dec, [])
    check("  can continue after restore", sim2.round_num == 2)


# ────────────────────────────────────────────────────────────────────
# 12. Phase upgrade mid-simulation; plots don't crash
# ────────────────────────────────────────────────────────────────────
def test_phase_upgrade_and_plots():
    print("\n[12] phase upgrade, then plots")
    sim = fresh_phase1()
    dec1 = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 30, "wine": 30}},
        "Llano":  {"production": {"cloth": 50, "wine": 50}},
        "Trinity":  {"production": {"cloth": 60, "wine": 60}},
        "Pecos":  {"production": {"cloth": 25, "wine": 25}},
        "Sabine": {"production": {"cloth": 50, "wine": 50}},
    }
    sim.run_round(dec1, [])
    sim.upgrade_to_phase2(PHASE2_COUNTRIES, PHASE2_GOODS)
    dec2 = {n: {"production": {
        "labor":   {"cloth": PHASE2_COUNTRIES[n]["labor"]/3,
                    "wine":  PHASE2_COUNTRIES[n]["labor"]/3,
                    "machinery": PHASE2_COUNTRIES[n]["labor"] - 2*(PHASE2_COUNTRIES[n]["labor"]/3)},
        "capital": {"cloth": PHASE2_COUNTRIES[n]["capital"]/3,
                    "wine":  PHASE2_COUNTRIES[n]["capital"]/3,
                    "machinery": PHASE2_COUNTRIES[n]["capital"] - 2*(PHASE2_COUNTRIES[n]["capital"]/3)},
    }} for n in PHASE2_COUNTRIES}
    sim.run_round(dec2, [])
    try:
        sim.plot_welfare()  # should now produce 2 subplots
        check("  plot_welfare with two phases", True)
    except Exception as e:
        check("  plot_welfare with two phases", False, str(e))
    try:
        sim.plot_production()
        check("  plot_production after upgrade", True)
    except Exception as e:
        check("  plot_production after upgrade", False, str(e))
    try:
        sim.plot_gains_from_trade()
        check("  plot_gains_from_trade", True)
    except Exception as e:
        check("  plot_gains_from_trade", False, str(e))


# ────────────────────────────────────────────────────────────────────
# 13. Crazy tariffs on both sides
# ────────────────────────────────────────────────────────────────────
def test_both_sides_tariff():
    print("\n[13] both sides apply tariffs (50% / 50%)")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 60, "wine": 0},
                    "tariffs": {"Llano": {"wine": 0.5}}},
        "Llano":  {"production": {"cloth": 0,  "wine": 100},
                    "tariffs": {"Bosque": {"cloth": 0.5}}},
        "Trinity":  {"production": {"cloth": 60, "wine": 60}},
        "Pecos":  {"production": {"cloth": 25, "wine": 25}},
        "Sabine": {"production": {"cloth": 50, "wine": 50}},
    }
    trades = [("Bosque", "Llano", "cloth", 100, "wine", 80)]
    r = sim.run_round(dec, trades)
    # Bosque: keeps 240-100=140 cloth, gets 80*(1-0.5)=40 wine
    # Llano: keeps 300-80=220 wine, gets 100*(1-0.5)=50 cloth
    bosque_c = r["results"]["Bosque"]["consumption"]
    llano_c = r["results"]["Llano"]["consumption"]
    check("  Bosque cloth=140", abs(bosque_c["cloth"] - 140) < 0.01, f"got {bosque_c['cloth']}")
    check("  Bosque wine=40 (50% tariff on imports)",
          abs(bosque_c["wine"] - 40) < 0.01, f"got {bosque_c['wine']}")
    check("  Llano cloth=50 (50% tariff on imports)",
          abs(llano_c["cloth"] - 50) < 0.01, f"got {llano_c['cloth']}")
    check("  Llano wine=220", abs(llano_c["wine"] - 220) < 0.01, f"got {llano_c['wine']}")


# ────────────────────────────────────────────────────────────────────
# 14. Self-trade (country trading with itself) — engine allows it
# ────────────────────────────────────────────────────────────────────
def test_self_trade():
    print("\n[14] self-trade rejected by guard")
    sim = fresh_phase1()
    dec = {n: {"production": {"cloth": PHASE1_COUNTRIES[n]["labor"]//2,
                              "wine":  PHASE1_COUNTRIES[n]["labor"] - PHASE1_COUNTRIES[n]["labor"]//2}}
           for n in PHASE1_COUNTRIES}
    trades = [("Bosque", "Bosque", "cloth", 50, "wine", 20)]
    r = sim.run_round(dec, trades)
    log = "\n".join(r["trade_log"])
    check("  self-trade logged as FAILED", "FAILED" in log and "self-trade" in log,
          f"log: {log!r}")
    # Consumption unchanged
    c = r["results"]["Bosque"]["consumption"]
    check("  Bosque cloth unchanged", abs(c["cloth"] - 120) < 0.01, f"got {c['cloth']}")
    check("  Bosque wine unchanged",  abs(c["wine"]  - 30)  < 0.01, f"got {c['wine']}")


# ────────────────────────────────────────────────────────────────────
# 15. Terms-of-trade and tariff log strings
# ────────────────────────────────────────────────────────────────────
def test_trade_log_format():
    print("\n[15] trade log contains ToT and tariff annotations")
    sim = fresh_phase1()
    dec = {n: {"production": {"cloth": PHASE1_COUNTRIES[n]["labor"]//2,
                              "wine":  PHASE1_COUNTRIES[n]["labor"] - PHASE1_COUNTRIES[n]["labor"]//2}}
           for n in PHASE1_COUNTRIES}
    dec["Llano"]["tariffs"] = {"Bosque": {"cloth": 0.15}}
    trades = [("Bosque", "Llano", "cloth", 40, "wine", 20)]
    r = sim.run_round(dec, trades)
    log = "\n".join(r["trade_log"])
    check("  log contains ToT", "ToT:" in log, f"log:\n{log}")
    check("  log contains tariff", "tariffs:" in log, f"log:\n{log}")
    check("  ToT shows ratio (0.50 wine/cloth)", "0.50 wine" in log, f"log:\n{log}")


# ────────────────────────────────────────────────────────────────────
# 16. Empty trades, empty tariffs
# ────────────────────────────────────────────────────────────────────
def test_empty_inputs():
    print("\n[16] empty trades list")
    sim = fresh_phase1()
    dec = {
        "Brazos":  {"production": {"cloth": 75, "wine": 75}},
        "Bosque":  {"production": {"cloth": 30, "wine": 30}},
        "Llano":  {"production": {"cloth": 50, "wine": 50}},
        "Trinity":  {"production": {"cloth": 60, "wine": 60}},
        "Pecos":  {"production": {"cloth": 25, "wine": 25}},
        "Sabine": {"production": {"cloth": 50, "wine": 50}},
    }
    r = sim.run_round(dec, [])
    check("  empty trades list works", r["trade_log"] == [])


# ────────────────────────────────────────────────────────────────────
# 17. All-or-nothing crazy values
# ────────────────────────────────────────────────────────────────────
def test_extreme_specialization():
    print("\n[17] extreme specialization with profitable trade")
    sim = fresh_phase1()
    # Everyone goes 100% to their CA good
    dec = {
        "Brazos":  {"production": {"cloth": 150, "wine": 0}},
        "Bosque":  {"production": {"cloth": 60,  "wine": 0}},   # 240 cloth
        "Llano":  {"production": {"cloth": 0,   "wine": 100}}, # 300 wine
        "Trinity":  {"production": {"cloth": 120, "wine": 0}},   # 360 cloth
        "Pecos":  {"production": {"cloth": 25,  "wine": 25}},  # split (only producer of both)
        "Sabine": {"production": {"cloth": 0,   "wine": 100}}, # 150 wine
    }
    trades = [
        ("Bosque", "Llano", "cloth", 100, "wine", 80),
        ("Trinity", "Sabine", "cloth", 80, "wine", 60),
        ("Brazos", "Llano", "cloth", 60, "wine", 50),
    ]
    r = sim.run_round(dec, trades)
    for n in PHASE1_COUNTRIES:
        w = r["results"][n]["welfare"]
        check(f"  {n} welfare > 0 (got some of both goods)", w > 0,
              f"got {w}, cons={r['results'][n]['consumption']}")


# ────────────────────────────────────────────────────────────────────
# Stolper-Samuelson: trade must move factor returns
# ────────────────────────────────────────────────────────────────────
SS_COUNTRIES = ["Bosque", "Llano", "Sabine", "Trinity"]
SS_ALLOC = {   # each country tilts toward its natural export good; held FIXED
    "Bosque":  ({"cloth": 40, "wine": 12, "machinery": 8},
                {"cloth": 10, "wine": 8, "machinery": 7}),
    "Llano":   ({"cloth": 20, "wine": 60, "machinery": 20},
                {"cloth": 15, "wine": 40, "machinery": 25}),
    "Sabine":  ({"cloth": 60, "wine": 30, "machinery": 10},
                {"cloth": 15, "wine": 12, "machinery": 8}),
    "Trinity": ({"cloth": 30, "wine": 25, "machinery": 65},
                {"cloth": 30, "wine": 30, "machinery": 140}),
}
# labor-abundant countries ship cloth; capital-abundant Trinity ships machinery
SS_TRADE = [("Bosque", "Trinity", "cloth", 12, "machinery", 3),
            ("Sabine", "Trinity", "cloth", 15, "machinery", 4),
            ("Trinity", "Llano", "machinery", 4, "wine", 10)]


def _ss_round(trades):
    sim = IPESimulation({c: PHASE2_COUNTRIES[c] for c in SS_COUNTRIES},
                        PHASE2_GOODS, phase=2)
    dec = {c: {"production": {"labor": SS_ALLOC[c][0],
                              "capital": SS_ALLOC[c][1]}}
           for c in SS_COUNTRIES}
    sim.run_round(dec, trades)
    return sim.history[-1]["results"]


def test_stolper_samuelson():
    print("\n[SS] opening trade moves REAL factor returns the way S-S predicts")
    aut = _ss_round([])
    trd = _ss_round(SS_TRADE)

    def fp(res, c):
        f = res[c]["factor_prices"]
        return f["avg_wage"], f["avg_capital_return"]

    for c in ("Bosque", "Sabine"):              # labor-abundant
        (w0, r0), (w1, r1) = fp(aut, c), fp(trd, c)
        check(f"  {c}: wage rises with trade", w1 > w0, f"{w0:.3f}->{w1:.3f}")
        check(f"  {c}: return to capital falls", r1 < r0, f"{r0:.3f}->{r1:.3f}")
    (w0, r0), (w1, r1) = fp(aut, "Trinity"), fp(trd, "Trinity")  # capital-abundant
    check("  Trinity: return to capital rises", r1 > r0, f"{r0:.3f}->{r1:.3f}")
    check("  Trinity: wage falls", w1 < w0, f"{w0:.3f}->{w1:.3f}")

    # the old bug: identical allocation => identical factor prices, trade or not
    check("  trade changes factor prices even with the allocation fixed",
          fp(aut, "Trinity") != fp(trd, "Trinity"))

    # prices are real: the Cobb-Douglas price index is 1 when no cap binds
    p = trd["Bosque"]["factor_prices"]["home_prices"]
    index = math.prod(p.values()) ** (1 / len(p))
    check("  home prices normalised to a price index of 1",
          abs(index - 1.0) < 1e-9, f"index={index:.6f}")

    # autarky: consumption equals production, so prices are domestic scarcity
    c0, y0 = aut["Trinity"]["consumption"], aut["Trinity"]["production"]
    check("  autarky prices come from own production",
          all(abs(c0[g] - y0[g]) < 1e-9 for g in PHASE2_GOODS))


def test_factor_prices_fully_exported_good():
    print("\n[SS] a good exported in full yields finite, capped prices")
    sim = IPESimulation({c: PHASE2_COUNTRIES[c] for c in SS_COUNTRIES},
                        PHASE2_GOODS, phase=2)
    dec = {c: {"production": {"labor": SS_ALLOC[c][0],
                              "capital": SS_ALLOC[c][1]}}
           for c in SS_COUNTRIES}
    sim.run_round(dec, [])
    wine = sim.history[-1]["results"]["Bosque"]["production"]["wine"]
    # Bosque ships every unit of wine it makes
    sim.run_round(dec, [("Bosque", "Trinity", "wine", wine, "machinery", 1)])
    f = sim.history[-1]["results"]["Bosque"]["factor_prices"]
    check("  wage finite", math.isfinite(f["avg_wage"]), str(f["avg_wage"]))
    check("  return to capital finite",
          math.isfinite(f["avg_capital_return"]), str(f["avg_capital_return"]))
    check("  every home price within the cap",
          all(0 < v <= 10.0 for v in f["home_prices"].values()),
          str(f["home_prices"]))


def test_indexed_welfare_plot():
    print("\n[SS] indexed welfare plot")
    import matplotlib.pyplot as plt
    shown = []
    real_show = plt.show
    plt.show = lambda *a, **k: shown.append(plt.gcf())
    try:
        sim = fresh_phase2()
        dec = {c: {"production": {
            "labor": {g: cfg["labor"] / 3 for g in PHASE2_GOODS},
            "capital": {g: cfg["capital"] / 3 for g in PHASE2_GOODS}}}
            for c, cfg in PHASE2_COUNTRIES.items()}
        sim.run_round(dec, [])
        sim.run_round(dec, [])
        sim.plot_welfare(indexed=True)
        check("  renders", len(shown) == 1)
        if shown:
            ax = shown[0].axes[0]
            first = [ln.get_ydata()[0] for ln in ax.get_lines()
                     if len(ln.get_ydata()) > 1]
            check("  every country starts at 100",
                  all(abs(v - 100.0) < 1e-9 for v in first), str(first))
            check("  axis labelled as an index",
                  "index" in ax.get_ylabel().lower(), ax.get_ylabel())
        sim.plot_welfare()                      # default is untouched
        check("  default plot still renders", len(shown) == 2)
    finally:
        plt.show = real_show
        plt.close("all")


def test_trajectory():
    print("\n[ARC] the whole game on one chart")
    import matplotlib.pyplot as plt
    shown = []
    real_show = plt.show
    plt.show = lambda *a, **k: shown.append(plt.gcf())
    try:
        sim = fresh_phase1()
        even = {n: {"production": {"cloth": c["labor"] / 2, "wine": c["labor"] / 2}}
                for n, c in PHASE1_COUNTRIES.items()}
        r1 = sim.run_round(even, [])
        lopsided = {**even, "Bosque": {"production": {"cloth": PHASE1_COUNTRIES["Bosque"]["labor"],
                                                      "wine": 0}}}
        sim.run_round(lopsided, [])                         # Bosque eats only cloth: welfare 0
        r3 = sim.run_round(even, [])
        sim.upgrade_to_phase2(PHASE2_COUNTRIES, PHASE2_GOODS)
        thirds = {n: {"production": {
            "labor": {g: c["labor"] / 3 for g in PHASE2_GOODS},
            "capital": {g: c["capital"] / 3 for g in PHASE2_GOODS}}}
            for n, c in PHASE2_COUNTRIES.items()}
        r4 = sim.run_round(thirds, [])
        sim.inject_shock("Productivity surge: test", {})
        r5 = sim.run_round(thirds, [])
        s = dict(sim._trajectory_series()["Bosque"])
        w = lambda r: r["results"]["Bosque"]["welfare"]
        check("  Round 1 is 100; a zero round plots at 0 and the chain resumes from before it",
              s[1] == 100.0 and s[2] == 0.0 and abs(s[3] - 100.0 * w(r3) / w(r1)) < 1e-9, str(s))
        check("  a phase change is joined flat, then the index follows welfare",
              abs(s[4] - s[3]) < 1e-9 and abs(s[5] - s[4] * w(r5) / w(r4)) < 1e-9, str(s))
        sim.plot_trajectory()
        fig = shown[-1]
        top, bottom = fig.axes[:2]
        texts = [t.get_text() for t in top.texts]
        check("  two panels, a line per country, phases named, the shock marked",
              len(top.get_lines()) >= len(PHASE1_COUNTRIES)
              and "1 Ricardo" in texts and "2 Factors" in texts
              and "productivity surge" in texts
              and bottom.get_ylim() == (0.0, 100.0), str(texts))
        sim.plot_trajectory(measure="gains")
        check("  the board's gains figure works as the top panel too",
              len(shown) == 2 and "autarky" in shown[-1].axes[0].get_ylabel())
        try:
            sim.plot_trajectory(measure="happiness")
            check("  an unknown measure is refused", False, "no error")
        except ValueError:
            check("  an unknown measure is refused", True)
    finally:
        plt.show = real_show
        plt.close("all")


def test_trade_network_lanes():
    print("\n[NET] trade network: several goods one way run side by side")
    import matplotlib.pyplot as plt
    from matplotlib.text import Annotation
    shown = []
    real_show = plt.show
    plt.show = lambda *a, **k: shown.append(plt.gcf())
    try:
        sim = fresh_phase2()
        dec = {c: {"production": {
            "labor": {g: cfg["labor"] / 3 for g in PHASE2_GOODS},
            "capital": {g: cfg["capital"] / 3 for g in PHASE2_GOODS}}}
            for c, cfg in PHASE2_COUNTRIES.items()}
        r = sim.run_round(dec, [("Llano", "Trinity", "cloth", 5, "machinery", 4),
                                ("Llano", "Trinity", "wine", 6, "machinery", 5)])
        pos = sim._country_layout()
        flows = sim._trade_flows(r["trades_executed"], pos)
        check("  one flow per good per direction; the same good twice adds up",
              set(flows) == {("Llano", "Trinity", "cloth"), ("Llano", "Trinity", "wine"),
                             ("Trinity", "Llano", "machinery")}
              and abs(flows["Trinity", "Llano", "machinery"] - 9) < 1e-9, str(flows))
        check("  two goods the same way take lanes 0 and 1",
              [sim._flow_lane(flows, "Llano", "Trinity", g) for g in ("cloth", "wine")] == [0, 1]
              and sim._flow_lane(flows, "Trinity", "Llano", "machinery") == 0)
        sim.plot_trade_network()
        arrows = [a for a in shown[-1].axes[0].texts
                  if isinstance(a, Annotation) and a.arrow_patch is not None]
        ends = {(tuple(a.xyann), tuple(a.xy)) for a in arrows}
        check("  one arrow per flow, no two on the same path",
              len(arrows) == 3 and len(ends) == 3, str(ends))
        out = sorted((a for a in arrows if a.get_zorder() == 2
                      and abs(a.xy[0] - pos["Trinity"][0]) < 0.2
                      and abs(a.xy[1] - pos["Trinity"][1]) < 0.2),
                     key=lambda a: a.xyann[0])
        gap = (math.dist(out[0].xyann, out[1].xyann) if len(out) == 2 else 0.0)
        check("  ...the second runs parallel to the first, a lane apart",
              len(out) == 2 and 0.05 < gap < 0.2, f"{len(out)} arrows, gap {gap:.3f}")
    finally:
        plt.show = real_show
        plt.close("all")


def main():
    tests = [
        test_phase1_balanced_autarky,
        test_phase1_full_specialization_autarky,
        test_phase1_specialization_with_trade,
        test_validation_failures,
        test_allocation_tolerance,
        test_trade_order_dependence,
        test_pass_through_any_order,
        test_pass_on_side_payment,
        test_swap_is_a_trade,
        test_side_payment_ring,
        test_bad_amounts_refused,
        test_full_tariff,
        test_trade_exceeds_inventory,
        test_phase2_stranded_labor,
        test_shocks,
        test_state_roundtrip,
        test_phase_upgrade_and_plots,
        test_both_sides_tariff,
        test_self_trade,
        test_trade_log_format,
        test_empty_inputs,
        test_extreme_specialization,
        test_stolper_samuelson,
        test_factor_prices_fully_exported_good,
        test_indexed_welfare_plot,
        test_trade_network_lanes,
        test_trajectory,
    ]
    for t in tests:
        try:
            t()
        except Exception:
            print(f"  EXCEPTION in {t.__name__}:")
            traceback.print_exc()
            FAIL.append((t.__name__, "exception"))

    print(f"\n\n{'='*60}")
    print(f"  PASSED: {len(PASS)}")
    print(f"  FAILED: {len(FAIL)}")
    if FAIL:
        for name, detail in FAIL:
            print(f"   - {name}: {detail}")
        sys.exit(1)
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
