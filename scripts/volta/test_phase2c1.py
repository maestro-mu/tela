import copy
import json
from pathlib import Path
import unittest

import phase2c1_model as model
import collect_phase2c1 as collector


class ComponentBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads(Path("scripts/volta/phase-2c.1-input.json").read_text())
        cls.data={key:json.loads(Path(cls.config[key]).read_text())
            for key in ["measurements","previous_model","comparison","base_input"]}

    def calculate(self,config=None,report=None):
        return model.calculate(config or self.config,report or self.data["measurements"],self.data["previous_model"],
            self.data["comparison"],self.data["base_input"])

    def test_rejects_failed_incomplete_or_wrong_scope(self):
        row=self.data["measurements"]["raw"][0]
        for field,bad in [("passed",False),("finite_all",False),("admission",16),("admission",False),
                ("heads",8),("dim",64),("causal",True),("full_k",False),("family","qwen-lm-shape"),
                ("head_errors",[]),("sampled_rows",[0]),("minimum_live_bytes",1),("workspace_bytes",False)]:
            mutated=copy.deepcopy(row)
            mutated[field]=bad
            with self.subTest(field=field,bad=bad),self.assertRaises(ValueError):model.duration(mutated)
        for field,bad in [("status","failed"),("raw",self.data["measurements"]["raw"][:-1])]:
            report=copy.deepcopy(self.data["measurements"])
            report[field]=bad
            with self.assertRaises(ValueError):self.calculate(report=report)
        report=copy.deepcopy(self.data["measurements"])
        report["raw"].append(copy.deepcopy(report["raw"][0]))
        with self.assertRaises(ValueError):self.calculate(report=report)

    def test_rejects_corrupted_timings_and_lifetime(self):
        for bad in [0.,-1.,True,float("nan"),float("inf")]:
            row=copy.deepcopy(self.data["measurements"]["raw"][0])
            row["timing"][0]["samples"][0]["total_ms"]=bad
            with self.assertRaises(ValueError):model.duration(row)
        row=copy.deepcopy(self.data["measurements"]["raw"][0])
        row["timing"][0]["samples"][0]["transform_ms"]*=2
        with self.assertRaises(ValueError):model.duration(row)
        row=copy.deepcopy(self.data["measurements"]["raw"][0])
        row["workspace_bytes"]//=2
        row["minimum_live_bytes"]=row["workspace_bytes"]+row["raw_qkv_bytes"]+row["external_output_bytes"]
        with self.assertRaises(ValueError):model.duration(row)

    def test_budget_counts_each_phase_and_output_once(self):
        report=self.calculate()
        self.assertEqual(len(report["results"]),30)
        measurements={row["length"]:row for row in self.data["measurements"]["raw"]}
        lengths={"practical-141":30801,"practical-158":34457,"daily-141":31222,"daily-158":34878,"high":75626}
        pairs={}
        for row in report["results"]:
            self.assertAlmostEqual(row["total_s"],sum(row["stages"].values()))
            self.assertLessEqual(row["memory"]["peak_gib"],self.config["usable_vram_gib"])
            self.assertIsNone(row["measured_model_speedup"])
            self.assertIsNone(row["attention_fp32_fraction_assumed"])
            self.assertIsNone(row["remaining_prepare"])
            length=lengths[row["workload"]]
            active=(measurements[length]["minimum_live_bytes"]-4*length*56*128)/(1024**3)
            self.assertAlmostEqual(row["memory"]["phase_working_gib_by_phase"]["attention"],active)
            pairs.setdefault((row["workload"],row["scenario"]),[]).append(row)
        for rows in pairs.values():
            for stage in ["attention_s","attention_prepare_s","attention_output_conversion_s","normalization_s"]:
                self.assertEqual(rows[0]["stages"][stage],rows[1]["stages"][stage])
        config=copy.deepcopy(self.config)
        config["attention_future_gain"]=1.3
        with self.assertRaises(ValueError):self.calculate(config=config)
        config=copy.deepcopy(self.config)
        config["usable_vram_gib"]=1
        with self.assertRaises(ValueError):self.calculate(config=config)


class Evidence(unittest.TestCase):
    def test_source_provenance_accepts_absolute_and_relative_paths(self):
        root=Path.cwd()
        relative="native/src/kernels/attn/compat.h"
        self.assertEqual(collector.repository_path(relative,root),relative)
        self.assertEqual(collector.repository_path(root/relative,root),relative)
        self.assertEqual(collector.repository_path("native/../"+relative,root),relative)
        with self.assertRaises(ValueError):collector.repository_path(root.parent/"outside",root)

    def test_late_sanitizer_failure_cannot_hide_behind_success(self):
        mem="volta_component ok\nERROR SUMMARY: 0 errors\n"
        race="ERROR SUMMARY: 0 errors\nRACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\nracecheck summary: 4 passed, 0 skipped, 0 failed\n"
        collector.sanitizers(mem,race)
        with self.assertRaises(ValueError):collector.sanitizers(mem+"ERROR SUMMARY: 1 errors\n",race)
        with self.assertRaises(ValueError):collector.sanitizers(mem,race+"RACECHECK SUMMARY: 0 hazards displayed (0 errors, 1 warnings)\n")

    def test_mutation_evidence_requires_every_case_and_no_late_failure(self):
        expected=collector.cases()
        rows=[dict(kind=name,detected=True,returncode=1) for name in expected]
        text="\n".join(json.dumps(row) for row in rows)
        self.assertEqual(len(collector.mutations(text,expected)),14)
        for bad in [text+"\nTraceback", "\n".join(text.splitlines()[:-1]),text+"\n"+text.splitlines()[0]]:
            with self.assertRaises(ValueError):collector.mutations(bad,expected)
        rows[0]["detected"]=False
        with self.assertRaises(ValueError):collector.mutations("\n".join(json.dumps(row) for row in rows),expected)
        paired=json.loads(Path("docs/volta/benchmarks/phase-2c.1-paired-leaf.json").read_text())
        collector.paired_evidence(paired)
        for field,bad in [("bit_exact",False),("rounds",2),("same_input_scratch_output_lse_bindings",False),("new_over_old",1.1)]:
            changed=copy.deepcopy(paired); changed[field]=bad
            with self.assertRaises(ValueError):collector.paired_evidence(changed)


if __name__=="__main__":unittest.main()
