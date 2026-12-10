import copy
import hashlib
import json
from pathlib import Path
import unittest

import phase2b_rework_model as model


class ReworkBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads(Path("scripts/volta/phase-2b-rework-input.json").read_text())
        cls.data={name:json.loads(Path(cls.config[name]).read_text()) for name in ["gemm","attention","previous","base","comparison"]}

    def test_capacity_frontier_and_fastest_feasible(self):
        result=model.calculate(self.config,**self.data)
        self.assertEqual(len(result["recommended_by_margin"])+len(result["infeasible"]),45)
        self.assertTrue(any(r["scenario"]=="pessimistic" and r["margin_gib"]==2 for r in result["infeasible"]))
        for row in result["results"]:
            self.assertLessEqual(row["peak_gib"]+row["margin_gib"],self.config["capacity_gib"]+1e-10)
            self.assertAlmostEqual(row["total_s"],sum(row["stages"].values()))
            self.assertEqual(row["stages"]["conversion_s"],0)
            self.assertFalse(row["fallback_implemented"])
            self.assertFalse(row["integrated_allocator_measured"])
            self.assertEqual(row["gemm_future_gain"],1)
        for best in result["recommended_by_margin"]:
            same=[r for r in result["results"] if (r["workload"],r["scenario"],r["margin_gib"])==
                (best["workload"],best["scenario"],best["margin_gib"])]
            self.assertEqual(best["total_s"],min(r["total_s"] for r in same))
            self.assertTrue(best["pareto"])
        for best in result["recommended_excluding_load"]:
            same=[r for r in result["results"] if (r["workload"],r["scenario"],r["margin_gib"])==
                (best["workload"],best["scenario"],best["margin_gib"])]
            self.assertEqual(best["total_excluding_load_s"],min(r["total_excluding_load_s"] for r in same))
        self.assertTrue(any(r["resident_blocks"]==0 for r in result["results"]))

    def test_no_fit_reports_required_and_available_without_changing_workload(self):
        config=copy.deepcopy(self.config);config["capacity_gib"]=1
        result=model.calculate(config,**self.data)
        self.assertFalse(result["results"])
        self.assertEqual(len(result["infeasible"]),45)
        for row in result["infeasible"]:self.assertGreater(row["required_gib"],row["available_gib"])

    def test_rejects_unqualified_or_double_counted_measurements(self):
        for key in ["gemm_future_gain","attention_future_gain"]:
            config=copy.deepcopy(self.config);config[key]=1.2
            with self.assertRaises(ValueError):model.calculate(config,**self.data)
        for field,value in [("qualified",False),("status",2),("status",False),("finite_all",False),("output_dtype","BF16")]:
            data=copy.deepcopy(self.data)
            for row in data["gemm"]["results"]:
                if row["m"]==30801:row[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):model.calculate(self.config,**data)
        config=copy.deepcopy(self.config);config["capacity_gib"]=float("nan")
        with self.assertRaises(ValueError):model.calculate(config,**self.data)

    def test_old_reports_immutable_and_repeatable(self):
        path=Path(self.config["previous"])
        before=hashlib.sha256(path.read_bytes()).hexdigest()
        one=model.calculate(self.config,**self.data)
        two=model.calculate(self.config,**self.data)
        self.assertEqual(one,two)
        self.assertEqual(before,hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(len(self.data["previous"]["results"]),30)

    def test_fit_full_residency_releases_ring_and_failure_is_explicit(self):
        self.assertEqual(model.fit(1,1,8,2,10,.0,50),(50,10))
        with self.assertRaises(ValueError):model.fit(1,1,8,2,1,.5,50)
        self.assertTrue(model.dominates(dict(peak_gib=8,total_s=10),dict(peak_gib=9,total_s=11)))
        self.assertFalse(model.dominates(dict(peak_gib=8,total_s=12),dict(peak_gib=9,total_s=11)))


if __name__=="__main__":unittest.main()
