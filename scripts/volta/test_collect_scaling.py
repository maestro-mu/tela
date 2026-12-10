import copy
import unittest

from collect_scaling import complete_paired, complete_qk, nine


class ScalingEvidence(unittest.TestCase):
    def test_partial_smoke_or_duplicate_heads_cannot_publish_as_full_qk(self):
        report = dict(exact_partial_tile_cases=40, results=[dict(step=s, block=49,
            heads=[dict(head=h) for h in range(56)]) for s in (0, 3, 7)])
        complete_qk(report)
        for count in (0, 1, 2):
            bad = copy.deepcopy(report)
            bad["results"] = bad["results"][:count]
            with self.assertRaises(ValueError):
                complete_qk(bad)
        report["results"][0]["heads"][1]["head"] = 0
        with self.assertRaises(ValueError):
            complete_qk(report)

    def test_nine_capture_count_cannot_hide_a_duplicate(self):
        report = dict(results=[dict(step=s, block=b) for s in (0, 3, 7) for b in (0, 24, 49)])
        nine(report)
        report["results"][0] = report["results"][1]
        with self.assertRaises(ValueError):
            nine(report)

    def test_empty_or_partial_paired_evidence_cannot_publish(self):
        report = dict(results=[dict(length=n, same_input_output_lse_scratch=True,
            results={name: dict(bit_exact=True, timing=[{}]*4) for name in ("old", "new")}) for n in (30801, 75626)])
        complete_paired(report)
        for names in ((), ("old",), ("new",)):
            bad = copy.deepcopy(report)
            bad["results"][0]["results"] = {name: bad["results"][0]["results"][name] for name in names}
            with self.assertRaises(ValueError):
                complete_paired(bad)
        report["results"][1]["results"]["new"]["timing"].pop()
        with self.assertRaises(ValueError):
            complete_paired(report)


if __name__ == "__main__":
    unittest.main()
