"""Run with python -m testing.generate from the repository root."""

import argparse
import json
from pathlib import Path

import numpy as np
import qiskit

from qsvd.upstream import Partition
from testing.populations import POPULATIONS, generate
from testing.reference import schmidt_weights


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a bipartite pure state.")
    parser.add_argument(
        "population", choices=POPULATIONS, help="application is reserved"
    )
    parser.add_argument("--a", type=int, required=True, help="qubits in A")
    parser.add_argument("--b", type=int, required=True, help="qubits in B")
    parser.add_argument(
        "--seed", type=int, default=0, help="basis or random-state seed"
    )
    parser.add_argument(
        "--weights", nargs="+", type=float, help="Schmidt probabilities"
    )
    parser.add_argument("--phases", nargs="+", type=float, help="phases in radians")
    parser.add_argument("--basis", choices=("rotated", "computational"))
    parser.add_argument("--out", type=Path, help="save a new .npz file")
    args = parser.parse_args(argv)
    try:
        partition = Partition(args.a, args.b)
        state = generate(
            args.population,
            partition,
            seed=args.seed,
            weights=args.weights,
            phases=args.phases,
            basis=args.basis,
        )
        weights = schmidt_weights(state)
        rank = int(np.count_nonzero(np.sqrt(weights) > 1e-12))
        if args.out:
            if args.out.suffix != ".npz":
                parser.error("--out must have the .npz extension")
            metadata = {
                "population": args.population,
                "n_a": args.a,
                "n_b": args.b,
                "seed": args.seed,
                "weights": args.weights,
                "phases": args.phases,
                "basis": (args.basis or "rotated")
                if args.population == "constructed"
                else None,
                "order": "A high, B low",
                "numpy": np.__version__,
                "qiskit": qiskit.__version__,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("xb") as output:
                np.savez_compressed(
                    output,
                    amplitudes=state.amplitudes,
                    schmidt_weights=weights,
                    metadata=json.dumps(metadata),
                )
    except (ValueError, NotImplementedError, OSError) as exc:
        parser.error(str(exc))
    print(f"{args.population} | A={args.a}, B={args.b} | seed={args.seed}")
    print(f"Amplitudes: {state.amplitudes.size} | numerical Schmidt rank: {rank}")
    print("Schmidt weights (largest 8 at most):", weights[:8])
    if partition.total <= 3:
        print("Amplitudes in |A>|B> order:", state.amplitudes)
    if args.out:
        print("Saved", args.out)


if __name__ == "__main__":
    main()
