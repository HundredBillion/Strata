"""The tune plan offers only the values the engine's --help lists.

    python -m pytest tests/terminal/test_tuning_flag_choices.py
"""
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from strata_control import tuning

HELP = "  --serve --native PATH [--kv auto|fp16|fp8|k8v8|k8v4] [--max-context N]\n"


class FlagChoices(unittest.TestCase):
    def choices(self):
        done = subprocess.CompletedProcess([], 0, stdout=HELP, stderr="")
        with mock.patch.object(tuning.subprocess, "run", return_value=done):
            return tuning.engine_flag_choices(Path("strata-inkling"))

    def test_only_flags_with_a_choice_list_are_read(self):
        self.assertEqual(self.choices(), {"--kv": ["auto", "fp16", "fp8", "k8v8", "k8v4"]})

    def test_values_the_engine_does_not_list_are_dropped_and_reported(self):
        kv = tuning.Dimension("kv", ("--kv",), ("fp16", "int8", "q4_0", "k8v4"), "", "")
        kept, notes = tuning.fit_values_to_engine([kv], self.choices())
        self.assertEqual(kept[0].values, ("fp16", "k8v4", "fp8", "k8v8"))
        self.assertEqual([n["id"] for n in notes], ["kv=int8,q4_0"])


if __name__ == "__main__":
    unittest.main()
