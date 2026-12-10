"""Regression gates for measured boundaries, lifecycle capacity and unverified-quality budgets."""
import copy
import json
from pathlib import Path
import unittest
import tempfile

import performance_model as pm
import phase2b5_model as candidate
import collect_phase2b5 as collector


class Phase2B5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[2]
        cls.config=json.loads((root/"scripts/volta/phase-2b.5-input.json").read_text())
        cls.base=json.loads((root/cls.config["base_input"]).read_text())
        cls.comparison=json.loads((root/cls.config["comparison"]).read_text())

    def test_invalid_duration_and_unqualified_or_duplicate_measurement(self):
        for value in [True,0,-1,float("nan"),float("inf")]:
            with self.assertRaises(ValueError):candidate.seconds({"event_ms":{"median":value}})
        row=self.comparison["gemm"]["results"][0]
        with self.assertRaises(ValueError):candidate.checked_index([row,row],["m","n","k","input_dtype"])
        broken=copy.deepcopy(self.comparison)
        broken["gemm"]["results"][0]["passed"]=False
        with self.assertRaises(ValueError):candidate.calculate(self.config,broken,self.base)

    def test_attention_scope_duplicates_and_invalid_configuration(self):
        for field,value in [("k",30799),("heads",55),("kv_heads",28),("dim",64),("causal",True)]:
            broken=copy.deepcopy(self.comparison)
            broken["attention"]["results"][0][field]=value
            with self.assertRaises(ValueError):candidate.calculate(self.config,broken,self.base)
        broken=copy.deepcopy(self.comparison)
        broken["attention"]["results"].append(copy.deepcopy(broken["attention"]["results"][0]))
        with self.assertRaises(ValueError):candidate.calculate(self.config,broken,self.base)
        mutations=[("schema_version",2),("schema_version",True)]
        for field,value in mutations:
            config=copy.deepcopy(self.config);config[field]=value
            with self.assertRaises(ValueError):candidate.validate_config(config)
        for group,name,field,value in [("variants","initial","gemm_gain",0),
                ("variants","initial","attention_gain",float("nan")),
                ("uncertainty","standard","integration_reserve_s",-1),
                ("candidates","w8a16_fp32_state","state_bytes",2),
                ("candidates","w8a16_fp32_state","qkv_lifetime","unknown")]:
            config=copy.deepcopy(self.config);config[group][name][field]=value
            with self.assertRaises(ValueError):candidate.validate_config(config)

    def test_collector_rejects_duplicate_and_nonfinite_exclusion(self):
        model=pm.validate(self.base)["model"]
        loaded={key:copy.deepcopy(self.comparison[key]) for key in ["gemm","storage","norm","attention","output_conversion"]}
        collector.validate_measurements(loaded,model)
        for group in ["gemm","storage","attention"]:
            broken=copy.deepcopy(loaded)
            broken[group]["results"][-1]=copy.deepcopy(broken[group]["results"][0])
            with self.assertRaises(ValueError):collector.validate_measurements(broken,model)
        broken=copy.deepcopy(loaded)
        row=next(r for r in broken["gemm"]["adversarial"] if r.get("kind")=="subnormal")
        row["error"]["nan"]=1
        with self.assertRaises(ValueError):collector.validate_measurements(broken,model)

    def test_prior_log_cannot_fabricate_success_from_file_presence(self):
        names=[row["name"] for row in self.comparison["prior_tests"]["tests"]]
        text="".join(f"Test: {name}\nTest time = 1 sec\nTest Passed.\n" for name in names)
        text+="real projections=200 sample_cells=12800\n"
        summary="".join(f"Test #{i}: {name} ........ Passed 1.00 sec\n" for i,name in enumerate(names,1))
        with tempfile.TemporaryDirectory() as directory:
            log=Path(directory)/"prior-LastTest.log";log.write_text(text)
            status=Path(directory)/"prior-tests.log";status.write_text(summary)
            self.assertEqual(collector.prior_summary(log)["passed"],11)
            log.write_text(text.replace("Test Passed.","Test Failed.",1))
            with self.assertRaises(ValueError):collector.prior_summary(log)
            log.write_text(text)
            status.write_text(summary.replace("Passed","***Skipped",1))
            with self.assertRaises(ValueError):collector.prior_summary(log)
            status.write_text(summary.splitlines()[0])
            with self.assertRaises(ValueError):collector.prior_summary(log)

    def test_gate_collection_rejects_failed_evidence(self):
        gates=self.comparison["gates"]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            files={"validation.log":json.dumps(gates["validation"]),
                "profile-mem.json":json.dumps(gates["memory_profile"]),
                "cpu-tests.log":"100% tests passed, 0 tests failed out of 54"}
            for name,row in gates["sanitizers"].items():files[name+".log"]=row["summary"]+'\n{"status": "passed"}'
            for name,row in gates["spills"].items():files["spills-"+name+".json"]=json.dumps(row)
            for name,text in files.items():(root/name).write_text(text)
            self.assertEqual(collector.collect_gates(root)["cpu"]["passed"],54)
            mutations={"cpu-tests.log":files["cpu-tests.log"]+"\n***Skipped",
                "synccheck.log":'ERROR SUMMARY: 1 errors\n{"status": "passed"}'}
            broken=copy.deepcopy(gates["validation"]);broken["delta_free"]=-4096
            mutations["validation.log"]=json.dumps(broken)
            broken=copy.deepcopy(gates["memory_profile"]);broken["runs"][0]["vram_leak_mb"]=1
            mutations["profile-mem.json"]=json.dumps(broken)
            broken=copy.deepcopy(gates["spills"]["candidate"]);broken["hot_spill_count"]=1
            mutations["spills-candidate.json"]=json.dumps(broken)
            for name,text in mutations.items():
                (root/name).write_text(text)
                with self.assertRaises(ValueError):collector.collect_gates(root)
                (root/name).write_text(files[name])

    def test_stage_totals_memory_fit_and_quality_are_explicit(self):
        before=copy.deepcopy(self.base)
        report=candidate.calculate(self.config,self.comparison,self.base)
        self.assertEqual(before,self.base)
        for row in report["results"]:
            self.assertAlmostEqual(row["total_s"],sum(row["stages"].values()),places=9)
            self.assertLessEqual(row["memory"]["peak_gib"],32)
            self.assertIsNone(row["measured_model_speedup"])
            self.assertEqual(row["quality"],"unverified")
            self.assertAlmostEqual(row["memory"]["resident_fraction"]*50,row["memory"]["resident_blocks"])
            self.assertAlmostEqual(row["memory"]["retired_int64_sum_reserve_gib"],.4375)
        legacy=next(r for r in pm.calculate(self.base)["results"] if
                    (r["workload"],r["scenario"],r["backend"])==("practical-141","standard","initial"))
        self.assertAlmostEqual(legacy["total_s"],784.650,places=3)

    def test_cold_total_replaces_conversion_without_stage_double_count(self):
        def selected(report):
            return next(r for r in report["results"] if (r["workload"],r["scenario"],r["variant"],r["candidate"])
                        ==("practical-141","standard","initial","w8a16_fp32_state"))
        original=selected(candidate.calculate(self.config,self.comparison,self.base))
        broken=copy.deepcopy(self.comparison)
        point=next(r for r in broken["gemm"]["results"] if (r["m"],r["n"],r["k"],r["input_dtype"])
                   ==(30801,21504,5376,"torch.float32"))
        delta=candidate.seconds(point["timings"]["cold"])
        point["timings"]["cold"]["event_ms"]["median"]*=2
        changed=selected(candidate.calculate(self.config,broken,self.base))
        expected=400*(1-self.config["uncertainty"]["standard"]["main_fp32_fraction"])*delta
        self.assertAlmostEqual(changed["total_s"]-original["total_s"],expected,places=7)
        self.assertEqual(changed["stages"]["gemm_s"],original["stages"]["gemm_s"])

    def test_fallback_sensitivity_and_impossible_capacity(self):
        low=copy.deepcopy(self.config)
        high=copy.deepcopy(self.config)
        low["uncertainty"]["standard"]["main_fp32_fraction"]=0
        high["uncertainty"]["standard"]["main_fp32_fraction"]=1
        left=candidate.calculate(low,self.comparison,self.base)["results"]
        right=candidate.calculate(high,self.comparison,self.base)["results"]
        for a,b in zip(left,right):
            if a["scenario"]=="standard":self.assertGreater(b["stages"]["gemm_s"],a["stages"]["gemm_s"])
        high["uncertainty"]["standard"]["main_fp32_fraction"]=1.01
        with self.assertRaises(ValueError):candidate.calculate(high,self.comparison,self.base)
        data=pm.validate(self.base)
        old=pm.calculate(self.base)["results"][0]
        hardware=dict(data["hardware"],vram_gib=1)
        with self.assertRaises(ValueError):candidate.memory_plan(old,data["model"],hardware,data["scenarios"][old["scenario"]],
            old["shapes"][0]["q"],4,"full_fp32")

    def test_cutlass_intermediate_and_bf16_bridge_are_budgeted(self):
        data=pm.validate(self.base)
        old=pm.calculate(self.base)["results"][0]
        args=[old,data["model"],data["hardware"],data["scenarios"][old["scenario"]],old["shapes"][0]["q"]]
        direct=candidate.memory_plan(*args,4,"full_fp32")
        cutlass=candidate.memory_plan(*args,4,"full_fp32",4,"pytorch_cutlass_fp32_output","BLHD")
        bf16=candidate.memory_plan(*args,2,"full_fp32")
        self.assertEqual(direct["attention_output_temp_gib"],0)
        self.assertGreater(cutlass["attention_output_temp_gib"],0)
        self.assertGreater(bf16["attention_output_temp_gib"],0)
        rows=candidate.calculate(self.config,self.comparison,self.base)["results"]
        bf16=next(r for r in rows if r["candidate"]=="w8a16_bf16_storage")
        self.assertGreater(bf16["stages"]["attention_output_conversion_s"],0)


if __name__=="__main__":unittest.main()
