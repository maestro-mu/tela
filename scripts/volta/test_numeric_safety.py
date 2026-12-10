import json
import unittest

from numeric_safety import A16_CASES,a16_mutations,a16_policy_cases,ctest_result,sanitizer_result


class SafetyEvidence(unittest.TestCase):
    def test_ctest_requires_complete_suite_without_late_failure(self):
        passed="100% tests passed, 0 tests failed out of 5\n"
        self.assertEqual(ctest_result(passed)["passed"],5)
        for text in [passed+"LeakSanitizer: detected memory leaks",passed+"runtime error: signed overflow",
                passed.replace("5","4"),passed+"Skipped",passed+passed]:
            with self.assertRaises(ValueError):ctest_result(text)

    def test_late_cuda_failure_warning_or_skip_is_rejected(self):
        mem="volta_component ok\nERROR SUMMARY: 0 errors\n"
        a16="volta_a16 ok\nERROR SUMMARY: 0 errors\n"
        race="ERROR SUMMARY: 0 errors\nRACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n"
        race+="racecheck summary: 6 passed, 0 skipped, 0 failed\n"
        self.assertEqual(sanitizer_result(mem,a16,race)["racecheck_runs"],3)
        for bad in [race+"ERROR SUMMARY: 1 errors",race.replace("0 warnings","1 warnings"),
                race.replace("6 passed, 0 skipped","5 passed, 1 skipped"),race+race]:
            with self.assertRaises(ValueError):sanitizer_result(mem,a16,bad)
        with self.assertRaises(ValueError):sanitizer_result(mem,a16+"ERROR SUMMARY: 1 errors",race)

    def test_a16_mutations_require_all_legacy_and_policy_cases(self):
        rows=[dict(mutation=name,killed=True,exit_code=1) for name in A16_CASES|a16_policy_cases()]
        text="\n".join(json.dumps(row) for row in rows)
        self.assertEqual(len(a16_mutations(text)),13)
        for bad in [text+"\nTraceback",text+"\n"+text.splitlines()[0],"\n".join(text.splitlines()[:-1]),
                text.replace('"killed": true','"killed": false',1)]:
            with self.assertRaises(ValueError):a16_mutations(bad)


if __name__=="__main__":unittest.main()
