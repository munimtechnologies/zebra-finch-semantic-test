# SPDX-License-Identifier: Apache-2.0
# MV2, Munim, Inc. Made with AI agents working in MV2's name.
"""Stdlib-only checks that READING-ZF.md says what results/ says.

Opens: results/results.json, results/grade.json, READING-ZF.md (paths relative to this
file). Recomputes the registered headline and the Brier score and checks every number the
reading quotes against the raw job outputs.
"""
import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(rel):
    with open(os.path.join(HERE, rel), encoding="utf-8") as fh:
        return json.load(fh)


def _text(rel):
    with open(os.path.join(HERE, rel), encoding="utf-8") as fh:
        return fh.read()


def headline(reproduced, p_fixed, p_partial):
    if not reproduced:
        return "NOT_REPRODUCED"
    q_ok = p_fixed >= 0.95
    e_ok = p_partial <= 0.05
    if q_ok and e_ok:
        return "SURVIVES_BOTH"
    if (not q_ok) and e_ok:
        return "TYPO_DEPENDENT_SEMANTIC_HOLDS"
    if (not q_ok) and (not e_ok):
        return "TYPO_DEPENDENT_NOT_SUPPORTED"
    return "Q_SURVIVES_PARTIAL_FAILS"


class ReadingZF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = _load("results/results.json")
        cls.grade = _load("results/grade.json")
        cls.md = _text("READING-ZF.md")
        cls.arms = cls.res["arms"]
        cls.sf = cls.res["scale_free"]

    def assertIn_md(self, s):
        self.assertIn(s, self.md, "READING-ZF.md lacks %r" % s)

    def test_headline(self):
        pub = self.res["published"]
        sg = self.arms["asis"]["song"]
        rep = (abs(sg["beh_q_mean"] - pub["beh_q"]) / pub["beh_q"] <= 0.10
               and abs(sg["ac_q_mean"] - pub["ac_q"]) / pub["ac_q"] <= 0.10
               and sg["count_beh_gt_ac"] >= 950)
        self.assertTrue(rep)
        self.assertEqual(rep, self.res["reproduced"])
        h = headline(rep, self.arms["fixed"]["song"]["p_beh_gt_ac"],
                     self.sf["with_song"]["partial_p"])
        self.assertEqual(h, "SURVIVES_BOTH")
        self.assertEqual(h, self.res["headline"])
        self.assertEqual(h, self.grade["headline"])
        self.assertIn_md("## Headline: " + h)
        self.assertIn_md("= %.3f (>= 0.95)" % self.arms["fixed"]["song"]["p_beh_gt_ac"])
        self.assertIn_md("= %.4f (<= 0.05)" % self.sf["with_song"]["partial_p"])

    def test_reproduction_table(self):
        pub = self.res["published"]
        a = self.arms["asis"]
        self.assertEqual(a["cells"], 36)
        self.assertEqual(a["cells_error"], [])
        self.assertEqual(a["stubs"], [])
        self.assertTrue(self.res["load"]["md5_ok"])
        for key, bq, aq, cnt in (("song", "beh_q", "ac_q", "count"),
                                 ("nosong", "beh_q_noso", "ac_q_noso", "count_noso")):
            self.assertEqual("%.2f" % a[key]["beh_q_mean"], "%.2f" % pub[bq])
            self.assertEqual("%.2f" % a[key]["ac_q_mean"], "%.2f" % pub[aq])
            self.assertEqual(a[key]["count_beh_gt_ac"], pub[cnt])
            row = "| %.2f | %.2f | %d/1000 |" % (a[key]["beh_q_mean"], a[key]["ac_q_mean"],
                                                 a[key]["count_beh_gt_ac"])
            self.assertIn_md(row)

    def test_typo_arm(self):
        fx = self.arms["fixed"]
        self.assertEqual(fx["patch_counts"]["confMatdist = confMatDist - minval"], 2)
        self.assertIn_md("occurs exactly twice")
        for key, label in (("song", "with song"), ("nosong", "without song")):
            b0 = self.arms["asis"][key]["beh_q_mean"]
            b1 = fx[key]["beh_q_mean"]
            ch = 100.0 * (b1 - b0) / b0
            row = "| %s | %.2f | %.2f | %.1f%% | %d/1000 |" % (
                label, b0, b1, ch, fx[key]["count_beh_gt_ac"])
            self.assertIn_md(row)
            self.assertEqual("%.2f" % fx[key]["ac_q_mean"],
                             "%.2f" % self.arms["asis"][key]["ac_q_mean"])
        self.assertIn_md("from 99.2% to\n97.0%")
        self.assertIn_md("falls to 94.0%")
        for s in ("Q = 32.196", "Q = 12.408"):
            self.assertIn(s, " ".join(self.arms["asis"]["printed"]))
        for s in ("Q = 28.362", "Q = 12.369"):
            self.assertIn(s, " ".join(fx["printed"]))
        self.assertIn_md("from 32.196 to 28.362 with song and from 12.408 to 12.369")
        ns = self.arms["noshift"]
        self.assertIn_md("acoustic Q %.2f (with song) and %.2f (without)" % (
            ns["song"]["ac_q_mean"], ns["nosong"]["ac_q_mean"]))
        self.assertIn_md("%d/1000 and %d/1000 draws" % (
            ns["song"]["count_beh_gt_ac"], ns["nosong"]["count_beh_gt_ac"]))

    def test_scale_free_table(self):
        w, wo = self.sf["with_song"], self.sf["without_song"]
        self.assertEqual((w["n_partitions"], wo["n_partitions"]), (69300, 12600))
        self.assertEqual((w["n_pairs"], wo["n_pairs"]), (55, 45))

        def cnt(p, n):
            k = p * n
            self.assertAlmostEqual(k, round(k), places=6)
            return int(round(k))

        self.assertIn_md("| %.2f | %.2f |" % (w["partial_T"], wo["partial_T"]))
        self.assertIn_md("| %s/69,300 = %.4f | %s/12,600 = %.4f |" % (
            "{:,}".format(cnt(w["partial_p"], 69300)), w["partial_p"],
            "{:,}".format(cnt(wo["partial_p"], 12600)), wo["partial_p"]))
        self.assertIn_md("| %.3f (p = %s/69,300) | %.3f (p = %s/12,600) |" % (
            w["auc_beh"], "{:,}".format(cnt(w["auc_beh_p"], 69300)),
            wo["auc_beh"], "{:,}".format(cnt(wo["auc_beh_p"], 12600))))
        self.assertIn_md("| %.3f (p = %s/69,300) | %.3f (p = %s/12,600) |" % (
            w["auc_ac"], "{:,}".format(cnt(w["auc_ac_p"], 69300)),
            wo["auc_ac"], "{:,}".format(cnt(wo["auc_ac_p"], 12600))))
        bw, bo = w["boot"], wo["boot"]
        self.assertIn_md("| %d/1000 | %d/1000 (%d ties) |" % (
            round(1000 * bw["p_auc_beh_gt_ac"]), round(1000 * bo["p_auc_beh_gt_ac"]),
            round(1000 * bo["p_auc_tie"])))
        self.assertIn_md("| %d/1000 | %d/1000 |" % (
            round(1000 * bw["p_partial_T_gt0"]), round(1000 * bo["p_partial_T_gt0"])))
        self.assertIn_md("| %.3f | %.3f |" % (w["spearman_beh_ac"], wo["spearman_beh_ac"]))
        self.assertIn_md("| %.3f | %.3f |" % (w["calibration"]["null_fpr_05"],
                                              wo["calibration"]["null_fpr_05"]))
        self.assertIn_md("| %.2f | %.2f |" % (w["calibration"]["power_05_delta_sigma"],
                                              wo["calibration"]["power_05_delta_sigma"]))
        self.assertIn_md("only %d of the 69,300 possible groupings" % cnt(w["partial_p"], 69300))

    def test_mechanism(self):
        q = self.sf["q_demo_acoustic"]
        self.assertIn_md("base\n%.3f, +1 SD %.3f, +2 SD %.3f, +4 SD %.3f" % (
            q["base"], q["plus_1sd"], q["plus_2sd"], q["plus_4sd"]))
        self.assertIn_md("(square\n%.3f, cube %.3f, exp %.3f)" % (q["square"], q["cube"], q["exp"]))
        ob = self.sf["our_q_behaviour"]
        self.assertIn_md("from %.2f (unshifted)\nto %.2f (shifted as intended; the shift adds %.2f" % (
            ob["asis_unshifted"], ob["shifted_as_intended"], ob["shift_added"]))
        self.assertGreater(q["plus_2sd"], 0.75 * q["base"])  # P14 failed

    def test_forecasts_and_brier(self):
        preds = self.grade["predictions"]
        self.assertEqual(len(preds), 15)
        b = sum((p["prior"] - (1.0 if p["outcome"] else 0.0)) ** 2 for p in preds) / len(preds)
        self.assertAlmostEqual(b, self.grade["brier"], places=12)
        self.assertIn_md("Brier %.4f over 15" % b)
        for p in preds:
            row_start = "| %s |" % p["id"]
            line = [ln for ln in self.md.split("\n") if ln.startswith(row_start)]
            self.assertEqual(len(line), 1, p["id"])
            self.assertTrue(line[0].endswith("| %.2f | %s |" % (
                p["prior"], "yes" if p["outcome"] else "no")), line[0])


if __name__ == "__main__":
    unittest.main()
