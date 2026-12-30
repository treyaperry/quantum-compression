import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qsvd.upstream import Partition
from testing.generate import main
from testing.populations import generate


class TestCLI(unittest.TestCase):
    def test_capture_and_replay(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            for kind in ("constructed", "random"):
                with self.subTest(kind=kind):
                    output = Path(directory) / "runs" / f"{kind}.npz"
                    args = [
                        kind,
                        "--a",
                        "2",
                        "--b",
                        "1",
                        "--seed",
                        "33",
                        "--out",
                        str(output),
                    ]
                    if kind == "constructed":
                        args.extend(["--weights", ".2", ".8", "--phases", "-.7", "0"])
                    main(args)
                    with np.load(output, allow_pickle=False) as result:
                        meta = json.loads(result["metadata"].item())
                        p = Partition(meta["n_a"], meta["n_b"])
                        replay = generate(
                            meta["population"],
                            p,
                            seed=meta["seed"],
                            weights=meta["weights"],
                            phases=meta["phases"],
                            basis=meta["basis"],
                        )
                        np.testing.assert_array_equal(
                            replay.amplitudes, result["amplitudes"]
                        )
                        if kind == "constructed":
                            np.testing.assert_allclose(
                                result["schmidt_weights"], [0.8, 0.2]
                            )
                    original = output.read_bytes()
                    with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                        main(args)
                    self.assertEqual(output.read_bytes(), original)

    def test_application_is_reserved(self):
        with (
            self.assertRaises(SystemExit) as error,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            main(["application", "--a", "1", "--b", "1"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("reserved", stderr.getvalue())
