# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Dario Romaniello
"""The search plans: reading one, the built-in ones, and searches that run in another order."""

import copy
import io
import os
import tempfile
import unittest

import fakes
import test_co_service as svc
from fakes import MachineReset
from gratwanderung_tune import cli, co, loads, plan, search
from gratwanderung_tune.state import TuneError

FIELD = svc.FIELD
ALLCORE = [-25, -27, -18, -24, -33, -30]         # what the cores hold with all of them loaded
JUMP_FIRST = """
short minutes=3 loads=storm

jump minutes-per-core=1 mixes=all       # a quick one first
together minutes=10 load=full-fma seconds=20
end minutes = 6  loads = storm, switch  hot-storms = 2      # another load than in the short test
jump minutes-per-core=5 mixes=heavy
transition minutes-per-core=10 mixes=all
#join minutes-per-core=7 mixes=all
final rounds=1 hours=0.5
freeze minutes=5 others-lift=2
"""
OK = """short minutes=2 loads=storm
end minutes=5 loads=storm hot-storms=1
final rounds=1 hours=1
freeze minutes=5 others-lift=1
"""


def names(p):
    return [t["name"] for t in p["tests"]]


class Read(unittest.TestCase):
    def test_the_built_in_plans(self):
        """What a search did before there were plans. No Zen 4 CPU has been measured, so its plan is the same."""
        p = copy.deepcopy(plan.load("zen5"))
        self.assertEqual([(t.pop("name"), t.pop("type")) for t in p["tests"]],
                         [(x, x) for x in ("short", "long", "end", "join", "jump", "together", "final")])
        two = ["storm", "storm-full"]
        self.assertEqual(p["tests"], [{"loads": two, "minutes": 2}, {"loads": two, "minutes": 30, "hot_storms": 4},
                                      {"loads": two, "minutes": 20, "hot_storms": 8},
                                      {"minutes_per_core": 10, "mixes": ["fft", "all"]},
                                      {"minutes_per_core": 10, "mixes": ["all"]},
                                      {"load": "full-bigmul", "seconds": 10, "minutes": 75}, {"rounds": 3, "hours": 1}])
        self.assertEqual((p["freeze"]["minutes"], p["freeze"]["others_lift"]), (15, 1))
        self.assertTrue(plan.same(plan.load("zen5"), plan.load("zen4")))
        self.assertEqual([plan.FAMILIES[p.family] for p in (svc.RAPHAEL, svc.GRANITE_RIDGE)], ["zen4", "zen5"])
        for name in plan.BUILT_IN:                      # the test that is only a comment there is a right line too
            p = plan.read(plan.source(name).replace("#transition", "transition"), name)
            self.assertEqual(names(p)[5], "transition")

    def test_a_plan_of_ones_own(self):
        p = plan.read(JUMP_FIRST, "mine")
        self.assertEqual(names(p), ["short", "jump", "together", "end", "jump 2", "transition", "final"])
        self.assertEqual(plan.test(p, "jump 2"), {"name": "jump 2", "type": "jump", "minutes_per_core": 5, "mixes": ["heavy"]})
        self.assertEqual(plan.test(p, "end")["loads"], ["storm", "switch"])
        self.assertEqual((p["freeze"]["minutes"], p["freeze"]["others_lift"]), (5, 2))
        self.assertIsNone(plan.test(p, "join"))
        self.assertEqual(plan.title(plan.test(p, "jump 2")), "jump test 2")
        self.assertEqual(plan.lines(p)[1:4], ["jump minutes-per-core=1 mixes=all", "together minutes=10 load=full-fma seconds=20",
                                              "end minutes=6 loads=storm,switch hot-storms=2"])
        self.assertTrue(plan.same(plan.read("\n".join(plan.lines(p)), "again"), p))             # its lines are the plan

    def test_bad_plans(self):
        """Each error names the plan, the line and what is wrong in it; nothing is guessed."""
        plan.read(OK, "x")
        order = "the first test is short, the last one final, and end is between them"
        for text, want in (
                ("", order), (OK.replace("freeze", "#freeze"), order), (OK.replace("end", "#end"), order),
                (OK.replace("final", "#final"), order), ("jump minutes-per-core=1 mixes=all\n" + OK, order),
                (OK + "short minutes=2 loads=storm", "short is there twice; only join, jump, transition, together can be"),
                (OK.replace("final", "long minutes=5 loads=storm hot-storms=0\nfinal"), "long comes right after short"),
                (OK + "[jump]", r"line 5: there is no test \[jump\]; the tests are: short, long, "),
                (OK + "jump mixes=all", "line 5: jump takes exactly these, each once: minutes-per-core=... mixes=...$"),
                (OK + "jump minutes=3 mixes=all", "jump takes exactly these"),
                (OK + "jump minutes-per-core=3 mixes=all mixes=fft", "jump takes exactly these"),
                (OK + "jump minutes-per-core 3 mixes=all", "jump takes exactly these"),
                (OK + "jump minutes-per-core=3 mixes=heavy,haevy", "mixes must be one or more of: all, heavy"),
                (OK + "together minutes=5 load=full-gem seconds=9", "load must be one of: full-heavy"),
                (OK.replace("loads=storm", "loads=strom", 1), r"line 1: unknown load\(s\) strom"),
                (OK.replace("loads=storm", "loads=,", 1), r"line 1: unknown load"),
                (OK.replace("minutes=2", "minutes="), "line 1: short takes exactly these"),
                (OK.replace("loads=storm", "loads=jump-all", 1), r"run\(s\) on all cores"),
                (OK.replace("hot-storms=1", "hot-storms=1.5"), "hot-storms must be 0 or more, a whole number"),
                (OK.replace("hours=1", "hours=0"), "line 3: hours must be 0.1 or more"),
                (OK.replace("hours=1", "hours=1e300"), "line 3: hours must be 100000 or less"),
                (OK.replace("minutes=2", "minutes=99999999999"), "line 1: minutes must be 100000 or less"),
                (OK.replace("others-lift=1", "others-lift=0"), "line 4: others-lift must be 1 or more"),
                *((OK.replace("minutes=2", f"minutes={x}"), "line 1: minutes must be 1 or more")
                  for x in ("0.5", "nan", "inf", "two", "-3"))):
            with self.assertRaisesRegex(TuneError, "^plan x.*" + want, msg=text):
                plan.read(text, "x")

    def test_where_a_plan_comes_from(self):
        """A built-in one by its name, else a file."""
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            self.addCleanup(os.chdir, here)
            os.chdir(d)
            for name in ("mine", "./zen5"):
                with self.assertRaisesRegex(TuneError, f"there is no plan {name}: give zen4 or zen5, or a file"):
                    plan.load(name)
                with open(name, "w") as f:
                    f.write(JUMP_FIRST)
                self.assertEqual(names(plan.load(name))[1], "jump")
            self.assertEqual(names(plan.load("zen5"))[1], "long")               # a file of that name does not replace it
            with open("marked", "w", encoding="utf-8-sig") as f:                # as some editors on Windows save it
                f.write(JUMP_FIRST)
            self.assertEqual(names(plan.load("marked"))[1], "jump")
            with open("bytes", "wb") as f:
                f.write(b"\xff\xfe")
            for name in ("bytes", d):
                with self.assertRaisesRegex(TuneError, "cannot read the plan"):
                    plan.load(name)
            os.chdir(here)

    def test_the_guide(self):
        """The plans printed in docs/SEARCHES.md: the default one, and an example in another order. Its table has every test with
        its keys."""
        with open(os.path.join(os.path.dirname(__file__), "..", "docs", "SEARCHES.md"), encoding="utf-8") as f:
            guide = f.read()
        text = guide.split("## Search plans")[1]
        default, example = (plan.read(x, "guide") for x in text.split("```\n") if x.startswith("short"))
        self.assertTrue(plan.same(default, plan.built_in("zen5")))
        self.assertEqual(names(example), ["short", "jump", "jump 2", "together", "join", "end", "final"])
        for kind, keys in plan.KEYS.items():
            row = next(x for x in text.splitlines() if x.startswith(f"| `{kind}`"))
            self.assertEqual([k for k in keys if f"`{k}`" not in row.rsplit("|", 2)[1]], [], kind)

    def test_loads(self):
        p = plan.with_loads(plan.load("zen5"), ["switch"])
        self.assertEqual([plan.test(p, x)["loads"] for x in plan.ONE_CORE], [["switch"]] * 3)
        self.assertEqual(plan.test(plan.load("zen5"), "end")["loads"], ["storm", "storm-full"])     # the built-in one stays


class Search(unittest.TestCase):
    """Whole searches against the fake machine, with a plan of the user's."""

    def harness(self, text=JUMP_FIRST, limits=FIELD, **kw):
        h = svc.Harness(limits, crash_depth=100, **kw)
        st = h.new_search()
        st["params"]["plan"] = plan.read(text, "mine")
        h.ctx.store.save("co", st)
        return h

    def log(self, h):
        return "\n".join(h.ctx.log("co").tail(2000))

    def test_the_order_and_the_lengths_are_those_of_the_plan(self):
        h = self.harness()
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", FIELD))
        log = self.log(h)
        at = [log.index(x) for x in ("the tests at the end go on from there", "JUMP TEST at", "LONG TEST OF ALL",
                                     "END TEST core 0", "JUMP TEST 2 at", "TRANSITION TEST at", "FINAL check")]
        self.assertEqual(at, sorted(at))
        self.assertNotIn("CONFIRM", log)                                                    # no long test
        self.assertNotIn("JOIN", log)
        aside = [(r["tag"], round(r["seconds"]), r["phases"], r["mix"]) for r in h.engine.aside if r["tag"] != "final"]
        self.assertEqual([x for x in aside if x[0] in ("final-jump", "final-transition")],
                         [("final-jump", 360, ("jump",), None), ("final-jump", 1800, ("jump",), "heavy"),
                          ("final-transition", 3600, ("transition",), None)])
        together = [x for x in aside if x[0] == "final-together"]
        self.assertEqual((set(together), len(together)),
                         ({("final-together", 20, ("full",), "fma")}, loads.together_runs(10, 20)))
        self.assertEqual(sum(x[0] == "final-full-heavy" for x in aside), 1)                 # one round of every kind of work
        self.assertEqual(h.engine.runs[-1]["seconds"], 1800)
        end = [(r["tag"], round(r["seconds"] / 60)) for r in h.engine.runs if r["tag"].startswith("final-core0-")]
        self.assertEqual(end, [("final-core0-storm-full-gemm", 2), ("final-core0-storm-full", 2), ("final-core0-storm", 5),
                               ("final-core0-switch", 5), ("final-core0-alone", 1)])

    def test_failures_in_the_first_of_two_jump_tests(self):
        """They count under its name, and what passed at a lower value is not repeated at a higher one."""
        h = self.harness(allcore_limits=ALLCORE)
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", ALLCORE))
        self.assertEqual({x["kind"] for c in st["cores"] for x in c["history"]}, {"step", "jump", "end"})
        self.assertEqual(st["cores"][5]["jump_tries"], 8)                             # more than with a long test allowed
        self.assertEqual(self.log(h).count("LONG TEST OF ALL CORES at"), 1)
        text = "\n".join(co.status_lines(st, h.ctx.system.boot))
        self.assertIn("X(jump)", text)
        self.assertIn("settings: plan mine: short minutes=3 loads=storm; jump minutes-per-core=1 mixes=all; together ", text)
        self.assertIn(" jump: ", co.history_text(st["cores"][5]))

    def test_a_crash_and_the_tests_one_by_one(self):
        """After a freeze in a test of all cores each core has its turn with that test's load, as long as `freeze` says."""
        h = self.harness()
        h.engine.by_tag["final-transition"] = [MachineReset()]
        h.engine.by_tag["final-core2-transition"] = [MachineReset()]
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [-25, -29, -17, -25, -35, -38]))
        turns = [r for r in h.engine.aside if r["tag"].startswith("final-core") and r["tag"].endswith("-transition")]
        self.assertEqual([(r["tag"], r["seconds"]) for r in turns], [(f"final-core{k}-transition", 300) for k in range(6)])
        self.assertEqual(turns[0]["values"], [-25, -27, -16, -23, -33, -36])
        log = self.log(h)
        self.assertIn("CRASH during the transition test with", log)
        self.assertIn("for 5 min with changes between idle, light and heavy work, the others at +2: core(s) 0, 1, 2, 3, 4, 5",
                      log)
        self.assertIn("CRASH during the test of core 2 at its result with changes between idle", log)

    def test_a_core_at_0_has_its_end_test_first(self):
        """Without a long test in the plan a core that fails at 0 still has one at each step, and its end test before the tests
        of all cores, which cannot move it."""
        h = self.harness(limits=[*FIELD[:5], 2])
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [*FIELD[:5], 2]))
        long = [(x["value"], x["ok"]) for x in st["cores"][5]["history"] if x["kind"] == "confirm"]
        self.assertEqual(long, [(1, False), (2, True)])
        self.assertFalse([x for c in st["cores"][:5] for x in c["history"] if x["kind"] == "confirm"])
        log = self.log(h)
        at = [log.index(x) for x in ("END TEST core 5", "JUMP TEST at", "END TEST core 0")]
        self.assertEqual(at, sorted(at))

    def test_the_room_of_the_others_without_a_long_test(self):
        """A value that only short tests passed may sit at the edge, so its core stays 5 steps above it while another is tested,
        and 3 steps only after a long test."""
        st = self.harness().ctx.store.load("co")
        for c, v in zip(st["cores"], FIELD, strict=True):
            c["search"] = svc.located(v)
            search.record(c["search"], v, search.LOCATED, True)
        self.assertTrue(all(co.done(c) for c in st["cores"]))
        self.assertEqual(co.target_values(st, 0, -26), [-26, *(v + 5 for v in FIELD[1:])])
        st["cores"][1]["search"] = svc.finished(FIELD[1])
        self.assertEqual(co.target_values(st, 0, -26)[1], FIELD[1] + 3)

    def test_a_plan_without_a_test_of_all_cores(self):
        """Then the final check finds one core after the other, and its failures count for each core: more than 8 in all do not
        stop the search."""
        h = self.harness(OK, allcore_limits=[v + 2 for v in FIELD])
        st = h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", [v + 2 for v in FIELD]))
        self.assertEqual([c["final_tries"] for c in st["cores"]], [2] * 6)

    def test_next_at_end(self):
        st = co.new_state(fakes.co_params(plan.read(JUMP_FIRST, "mine")), fakes.CORES_9600X, fakes.SLOTS_9600X, "test", "now")
        for c, v in zip(st["cores"], FIELD, strict=True):
            c["search"] = svc.finished(v)

        def then():
            t, k = co.next_at_end(st)
            return t if t == "one" else t["name"], k
        for name in ("jump", "together"):
            self.assertEqual(then(), (name, None))
            st[f"{name}_passed"] = list(FIELD)
        for k, c in enumerate(st["cores"]):
            self.assertEqual(then(), ("end", k))
            c["end_passed"] = FIELD[k]
        self.assertEqual(then(), ("jump 2", None))
        st["one_by_one"] = {"values": co.final_values(st, 0), "cores": [2, 4], "failed": [], "test": "jump 2"}
        self.assertEqual(then(), ("one", 2))
        st["cores"][3]["backoff"] = 1                               # other values: that record holds no more, what passed does
        self.assertEqual(then(), ("jump 2", None))
        st["jump 2_passed"] = st["transition_passed"] = list(FIELD)
        self.assertEqual(then(), ("final", None))
        self.assertGreater(co.least_hours(plan.load("zen5"), 6), co.least_hours(plan_of(st), 6))


def plan_of(st):
    return st["params"]["plan"]


class Start(svc.StartCase):
    """The start commands with --plan."""

    def write(self, text=JUMP_FIRST):
        path = f"{self.sysfs}-mine.plan"
        with open(path, "w") as f:
            f.write(text)
        return path

    def state(self):
        return self.h.ctx.store.load("co")

    def test_a_new_search(self):
        path = self.write()
        self.start(plan=path)
        self.assertEqual(plan_of(self.state()), plan.load(path))
        self.assertIn(f"new CO search, plan {path}: short minutes=3 loads=storm; jump minutes-per-core=1 mixes=all; ",
                      self.h.log(5))
        self.assertEqual(self.h.run()["result"], FIELD)

    def test_the_loads_of_the_command_replace_those_of_the_plan(self):
        self.start(plan=self.write(), loads="switch")
        self.assertEqual([t["loads"] for t in plan_of(self.state())["tests"] if "loads" in t], [["switch"]] * 2)

    def test_a_bad_plan_stops_before_anything_is_written(self):
        for name, want in ((self.write("short minutes=2 loads=storm"), "last one final"), ("other", "there is no plan other")):
            with self.assertRaisesRegex(TuneError, want):
                self.start(plan=name)
        self.assertEqual((self.state(), self.launched), (None, []))

    def test_a_search_keeps_its_plan(self):
        """Also when the file changes or goes: it has its own copy."""
        path = self.write()
        self.start(plan=path)
        before = self.state()
        os.remove(path)
        self.start()
        self.assertEqual(self.state(), before)

    def test_another_plan_for_a_search_under_way(self):
        """What passed at the end counts where the line of the test is the same; the limits found stay."""
        self.start(plan=self.write())
        st = self.state()
        for c, v in zip(st["cores"], FIELD, strict=True):
            c.update(search=svc.finished(v), end_passed=v)
        st.update({"phase": "final", "jump_passed": FIELD, "together_passed": FIELD,
                   "one_by_one": {"values": FIELD, "cores": [1], "failed": [], "test": "jump 2"}})
        self.h.ctx.store.save("co", st)
        longer = JUMP_FIRST.replace("minutes=10 load", "minutes=20 load")
        self.start(plan=self.write(longer))
        st = self.state()
        self.assertEqual(plan.test(plan_of(st), "together")["minutes"], 20)
        self.assertEqual((st.get("jump_passed"), st.get("together_passed"), st["one_by_one"]["test"]), (FIELD, None, "jump 2"))
        self.assertEqual([c["end_passed"] for c in st["cores"]], FIELD)
        self.assertIn("the search goes on with another plan", self.h.log(5))
        self.assertIn("stop", self.h.ctx.systemd.calls)                         # the service was stopped before the edit
        self.start(plan=self.write(longer.replace("mixes=heavy", "mixes=fft").replace("minutes = 6", "minutes = 7")))
        st = self.state()
        self.assertNotIn("one_by_one", st)
        self.assertFalse([c for c in st["cores"] if "end_passed" in c])
        self.assertEqual([co.value(c) for c in st["cores"]], FIELD)
        st["testing"] = {"kind": "jump 2", "values": FIELD, "boot": self.h.ctx.system.boot_id(), "t": 0, "written": True}
        self.h.ctx.store.save("co", st)                                         # as after a service that was killed
        self.start(plan=self.write("\n".join(x for x in longer.splitlines() if "minutes-per-core=5" not in x)))
        self.assertIsNone(self.state()["testing"])
        co.status_lines(self.state(), self.h.ctx.system.boot_id())
        self.assertEqual(self.h.run()["result"], FIELD)

    def test_a_plan_that_a_search_under_way_does_not_take(self):
        self.start(plan=self.write())
        before = self.state()
        long = JUMP_FIRST.replace("\n\n", "\nlong minutes=9 loads=storm hot-storms=0\n")
        for text in (JUMP_FIRST.replace("minutes=3 loads=storm", "minutes=3 loads=switch"), long):
            with self.assertRaisesRegex(TuneError, r"keeps the loads of its short and long tests \(short storm\)"):
                self.start(plan=self.write(text))
        with self.assertRaisesRegex(TuneError, "keeps the loads"):
            self.start(loads="switch")
        self.assertEqual(self.state(), before)
        before["testing"] = {"kind": "jump 2", "values": FIELD, "boot": "an-earlier-boot", "t": 0}
        self.h.ctx.store.save("co", before)
        path = self.write(JUMP_FIRST.replace("minutes-per-core=5", "minutes-per-core=6"))
        with self.assertRaisesRegex(TuneError, "the last crash is not counted yet"):
            self.start(plan=path)
        self.start(plan=self.write())                                           # the same plan is no other one

    def test_final_only_with_another_plan(self):
        """Over a finished search the tests of all cores run as the new plan says."""
        self.start()
        self.h.run()
        self.h.engine.aside.clear()
        self.start(final_only=True, plan=self.write())
        self.assertIn("the jump test (6 min), the long test of all cores (10 min), the jump test 2 (30 min), the transition test "
                      "(60 min), then the final check", self.h.log(5))
        st = self.h.run()
        self.assertEqual((st["phase"], st["result"]), ("done", FIELD))
        self.assertNotIn("final-join", [r["tag"] for r in self.h.engine.aside])


class Command(unittest.TestCase):
    def run_cli(self, *argv, cpu=fakes.CPUINFO_9600X):
        ctx = fakes.make_ctx()
        ctx.system.cpuinfo = lambda: cpu
        out = io.StringIO()
        app = cli.App(ctx, out=lambda x="": print(x, file=out), probe_kw={"sysfs": fakes.fake_sysfs_cpus(tempfile.mkdtemp())})
        self.assertEqual(app.run(cli.build_parser().parse_args(["plan", *argv])), 0)
        return out.getvalue()

    def test_plan(self):
        """`plan` prints a plan that can be read again, so `plan > my.plan` is a copy to change."""
        text = self.run_cli()
        self.assertTrue(plan.same(plan.read(text, "x"), plan.load("zen5")))
        self.assertIn("The search plan for a Ryzen 9000", text)
        self.assertTrue(text.endswith("# About 19.4 h on 6 cores when nothing fails at the end; every failure adds to it.\n"))
        self.assertIn("The search plan for a Ryzen 7000", self.run_cli("zen4"))
        self.assertIn("The search plan for a Ryzen 7000", self.run_cli(cpu=fakes.cpuinfo("Ryzen 9 7950X", 25, 97)))
        self.assertIn("The search plan for a Ryzen 9000", self.run_cli(cpu=fakes.cpuinfo("Ryzen 9 5950X", 25, 33)))
        with self.assertRaisesRegex(TuneError, "there is no plan nothing"):
            self.run_cli("nothing")


if __name__ == "__main__":
    unittest.main()
