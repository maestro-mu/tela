import copy
import json
from pathlib import Path
import tempfile
import unittest

import collect_phase2c as collector
import phase2c_model as model


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads(Path("scripts/volta/phase-2c-input.json").read_text())
        cls.old=json.loads(Path(cls.config["previous_input"]).read_text())
        cls.comparison=json.loads(Path(cls.config["comparison"]).read_text())
        cls.base=json.loads(Path(cls.config["base_input"]).read_text())

    def fixture(self):
        result=[]
        for length in [30801,34457,31222,34878,75626]:
            rows=[]
            for name in ["wmma_fp32","cat_fp32_lse_prepare","production_full128"]:
                timing=dict(event_ms=dict(min=1.,median=2.,max=3.,count=3),warmup=1)
                rows.append(dict(backend=name,input_layout="QKV-strided",passed=True,lse_passed=True,
                    output_dtype="torch.float32",output_layout="BLHD",timing=[timing,copy.deepcopy(timing)],native_fp32_output=True,finite_all=True))
            result.append(dict(q=length,k=length,heads=56,kv_heads=56,dim=128,causal=False,full_k=True,results=rows))
        return dict(status="passed",results=result)

    def test_rejects_unqualified_and_missing_measurements(self):
        for key,value in [("passed",False),("lse_passed",None),("output_dtype","torch.float16"),
                          ("output_layout","BHLD view as BLHD"),("timing",[]),("native_fp32_output",False),("finite_all",False),
                          ("backend","fa2_cast_fp32")]:
            row=self.fixture()["results"][0]["results"][0]
            row[key]=value
            with self.assertRaises(ValueError):model.duration(row)
        report=self.fixture()
        report["results"].pop()
        with self.assertRaises(ValueError):model.calculate(self.config,report,self.old,self.comparison,self.base)

    def test_rejects_invalid_times_and_scope(self):
        for bad in [0,-1,float("nan"),float("inf"),True]:
            row=self.fixture()["results"][0]["results"][0]
            row["timing"][0]["event_ms"]["median"]=bad
            with self.assertRaises(ValueError):model.duration(row)
        for field,bad in [("heads",8),("dim",64),("causal",True),("full_k",False)]:
            report=self.fixture()
            report["results"][0][field]=bad
            with self.assertRaises(ValueError):model.index(report,"wmma_fp32","QKV-strided")
        report=self.fixture()
        report["results"].append(copy.deepcopy(report["results"][0]))
        with self.assertRaises(ValueError):model.index(report,"wmma_fp32","QKV-strided")

    def test_balanced_stages_and_retired_attention_gain(self):
        report=model.calculate(self.config,self.fixture(),self.old,self.comparison,self.base)
        pairs={}
        for row in report["results"]:
            self.assertAlmostEqual(row["total_s"],sum(row["stages"].values()))
            self.assertLessEqual(row["memory"]["peak_gib"],self.config["usable_vram_gib"])
            self.assertIsNone(row["measured_model_speedup"])
            if row["workload"]=="practical-141" and row["scenario"]=="standard":
                self.assertAlmostEqual(row["stages"]["attention_s"],13.1271953125)
            if row["candidate"]=="cat_fp32_lse_copy":
                length={"practical-141":30801,"practical-158":34457,"daily-141":31222,"daily-158":34878,"high":75626}[row["workload"]]
                self.assertEqual(row["memory"]["extra_attention_layout_gib"],6*length*56*128/(1024**3))
            pairs.setdefault((row["workload"],row["scenario"],row["candidate"]),[]).append(row)
        for rows in pairs.values():
            self.assertEqual(rows[0]["stages"]["attention_s"],rows[1]["stages"]["attention_s"])
        config=copy.deepcopy(self.config)
        config["attention_future_gain"]=1.3
        with self.assertRaises(ValueError):model.calculate(config,self.fixture(),self.old,self.comparison,self.base)

    def test_capacity_and_fallback_admission(self):
        config=copy.deepcopy(self.config)
        config["usable_vram_gib"]=24
        with self.assertRaises(ValueError):model.calculate(config,self.fixture(),self.old,self.comparison,self.base)
        for bad in [float("nan"),True,-.1,1.1]:
            config=copy.deepcopy(self.config)
            config["attention_fp32_fraction"]["standard"]=bad
            with self.assertRaises(ValueError):model.calculate(config,self.fixture(),self.old,self.comparison,self.base)


class Collection(unittest.TestCase):
    def fixture(self):
        cases=[]
        for length in [128,512,1024,4096,16384,30801,34457,31222,34878,75626]:
            rows=[]
            for backend in ["wmma_fp32","fa2_cast_fp32","cutlass_cast_fp32","cat_fp32_lse_prepare","production_full128"]:
                for layout in ["BHLD","BLHD","QKV-strided"]:
                    rows.append(dict(backend=backend,input_layout=layout,output_layout="BLHD",output_dtype="torch.float32",
                        passed=True,finite_all=True,lse_passed=True,lse_max_abs=0.,native_fp32_output=True,
                        error=dict(max_abs=0.,relative_l2=0.),timing=[dict(event_ms=dict(min=1.,median=2.,max=3.,count=3),warmup=1) for _ in range(2)],
                        graphs=dict(cold_l2_graph=dict(unique_binding_bytes=64*1024**2+1))))
            cases.append(dict(q=length,k=length,heads=56,kv_heads=56,dim=128,causal=False,full_k=True,results=rows))
        oracle=[dict(zip(["q","k","heads","kv_heads","dim","causal"],v),results=[dict(passed=True)]) for v in [
            (17,31,4,2,128,False),(129,129,2,2,64,True),(17,31,2,2,72,False),(128,128,2,1,128,True),
            (17,31,2,2,128,False),(63,65,2,2,128,False),(65,129,2,2,128,False)]]
        return dict(status="passed",results=cases,oracle=oracle)

    def test_numeric_and_timing_corruption(self):
        collector.measurements(self.fixture())
        for backend in range(5):
            for bad in [-1.,float("nan"),float("inf")]:
                report=self.fixture()
                report["results"][0]["results"][backend*3]["error"]["max_abs"]=bad
                with self.assertRaises(ValueError):collector.measurements(report)
                report=self.fixture()
                report["results"][0]["results"][backend*3]["timing"][0]["event_ms"]["median"]=bad
                with self.assertRaises(ValueError):collector.measurements(report)
        report=self.fixture()
        report["results"].append(copy.deepcopy(report["results"][0]))
        with self.assertRaises(ValueError):collector.measurements(report)
        report=self.fixture()
        report["oracle"][0]["results"]=[]
        with self.assertRaises(ValueError):collector.measurements(report)
        report=self.fixture()
        report["results"][0]["results"][0]["lse_max_abs"]=.01
        with self.assertRaises(ValueError):collector.measurements(report)

    def gate_files(self,root):
        (root/"cpu-tests.log").write_text("\n".join(f"Test #{i}: cpu-{i} ........ Passed" for i in range(54)))
        (root/"python-tests.log").write_text("Ran 38 tests\nOK\n")
        (root/"numeric-policy-tests.log").write_text("Ran 6 tests\nOK\n")
        (root/"native-tests.log").write_text("100% tests passed, 0 tests failed out of 3\n")
        (root/"native-LastTest.log").write_text("".join("Test: "+name+"\nTest time =0\nTest Passed.\n" for name in ["volta_contract","volta_leaf","volta_dense"])+
            "dense q=64 graph_diff=0\n"*12)
        (root/"mutation.log").write_text("\n".join(json.dumps(dict(kind=k,detected=True)) for k in ["scale","lse","graph"]))
        (root/"native-memcheck.log").write_text("volta_dense ok\nERROR SUMMARY: 0 errors\n")
        (root/"native-racecheck-suite.log").write_text("ERROR SUMMARY: 0 errors\nRACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\nracecheck summary: 2 passed, 0 skipped, 0 failed\n")
        (root/"spills-production.json").write_text(json.dumps(dict(arches=["sm_70"],hot_spill_count=0,cold_spill_count=0)))
        (root/"profile-mem.json").write_text(json.dumps(dict(passed=True,runs=[dict(exit_code=0,vram_leak_mb=0,orphan_count=0)]*2)))

    def test_late_sanitizer_failure_cannot_hide_behind_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            self.gate_files(root)
            collector.gates(root)
            for name,extra in [("native-memcheck.log","ERROR SUMMARY: 1 errors\n"),
                               ("native-racecheck-suite.log","RACECHECK SUMMARY: 0 hazards displayed (0 errors, 1 warnings)\n")]:
                path=root/name
                pristine=path.read_text()
                path.write_text(pristine+extra)
                with self.assertRaises(ValueError):collector.gates(root)
                path.write_text(pristine)


if __name__=="__main__":unittest.main()
