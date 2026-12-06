import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from inertia.perception.learned import CHECKPOINT
from inertia.training import modal_learned_perception as job


class ModalLearnedPerceptionTest(unittest.TestCase):
    def test_default_run_ids_are_unique(self):
        with patch.object(job, "fit") as fit, patch("builtins.print"):
            job.main()
            job.main()
        first, second = [call.args[1] for call in fit.remote.call_args_list]
        self.assertNotEqual(first, second)

    def test_existing_run_is_not_overwritten(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "existing-run"
            output.mkdir()
            checkpoint = output / CHECKPOINT
            checkpoint.write_bytes(b"original")
            with (
                patch.object(job, "Path", return_value=root),
                patch("inertia.training.learned_perception.train") as train,
                self.assertWarnsRegex(UserWarning, "executing locally"),
                self.assertRaises(FileExistsError),
            ):
                job.fit.local(1, output.name)
            train.assert_not_called()
            self.assertEqual(checkpoint.read_bytes(), b"original")
