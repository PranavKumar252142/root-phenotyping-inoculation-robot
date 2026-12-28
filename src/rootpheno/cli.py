"""Command line: rootpheno data | train | measure | inoculate | demo (run with `uv run rootpheno ...`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA, MODEL, RESULTS, DOCS = Path("data/synthetic"), Path("models/root_unet.pt"), Path("results"), Path("docs")


def cmd_data(a):
    from .synthetic import make_dataset, write_split
    if a.test_only:
        write_split(a.out / "test", a.test, 200_000)
    else:
        make_dataset(a.out, a.train, a.val, a.test)
    print(f"synthetic plates written to {a.out}")


def cmd_train(a):
    from .figures import training_curve
    from .train import train
    train(a.data, a.model, epochs=a.epochs)
    DOCS.mkdir(exist_ok=True)
    training_curve(Path(a.model).with_suffix(".csv"), DOCS / "training_curve.png")


def cmd_measure(a, keep=None):
    from .figures import length_scatter, pipeline_example
    from .pipeline import evaluate, run
    keep = {} if keep is None else keep
    run(a.images, a.model, a.out, keep=keep)
    print(f"measurements -> {a.out}")
    truth = Path(a.images).parent / "truth.csv"
    if truth.exists():
        scores = evaluate(a.out, truth)
        print(json.dumps(scores, indent=2))
        DOCS.mkdir(exist_ok=True)
        length_scatter(Path(a.out), truth, DOCS / "lengths.png")
        Path(a.out).with_name("scores.json").write_text(json.dumps(scores, indent=2))
    if keep:
        pipeline_example(keep[sorted(keep)[0]], DOCS / "pipeline_example.png")
    return keep


def cmd_inoculate(a, keep=None):
    from .dish import find_dish
    from .figures import robot_path
    from .robot.inoculate import inoculate
    import cv2
    tips = pd.read_csv(a.lengths)
    tips = tips[tips["length_px"] > 0]
    boxes = {}
    for name in sorted({p.rsplit("_plant_", 1)[0] for p in tips["plant_id"]}):
        boxes[name] = keep[name]["box"] if keep and name in keep else find_dish(
            cv2.imread(str(Path(a.images) / f"{name}.png"), cv2.IMREAD_GRAYSCALE))
    results, path = inoculate(tips, boxes)
    results.to_csv(a.out, index=False)
    e = results["drop_error_mm"]
    print(f"{len(results)} root tips: mean drop error {e.mean():.3f} mm, 90th percentile {np.percentile(e, 90):.3f} mm, "
          f"mean time per tip {results['time_s'].mean():.2f} s, settled {results['settled'].sum()}/{len(results)}")
    DOCS.mkdir(exist_ok=True)
    robot_path(results, path, DOCS / "robot_path.png")


def cmd_demo(a):
    """Test plates -> measurements -> scores -> inoculation, with the model in models/ (no training)."""
    if not (a.data / "test" / "images").exists():
        cmd_data(argparse.Namespace(out=a.data, test_only=True, train=0, val=0, test=12))
    RESULTS.mkdir(exist_ok=True)
    images = a.data / "test" / "images"
    keep = cmd_measure(argparse.Namespace(images=images, model=a.model, out=RESULTS / "lengths.csv"))
    cmd_inoculate(argparse.Namespace(lengths=RESULTS / "lengths.csv", images=images, out=RESULTS / "inoculation.csv"), keep)


def main():
    p = argparse.ArgumentParser(prog="rootpheno", description=__doc__)
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("data", help="generate synthetic plates")
    d.add_argument("--out", type=Path, default=DATA)
    d.add_argument("--train", type=int, default=160)
    d.add_argument("--val", type=int, default=24)
    d.add_argument("--test", type=int, default=12)
    d.add_argument("--test-only", action="store_true")
    d.set_defaults(fn=cmd_data)
    t = sub.add_parser("train", help="train the U-Net on the synthetic plates")
    t.add_argument("--data", type=Path, default=DATA)
    t.add_argument("--model", type=Path, default=MODEL)
    t.add_argument("--epochs", type=int, default=30)
    t.set_defaults(fn=cmd_train)
    m = sub.add_parser("measure", help="measure the primary roots in a folder of photos")
    m.add_argument("--images", type=Path, default=DATA / "test" / "images")
    m.add_argument("--model", type=Path, default=MODEL)
    m.add_argument("--out", type=Path, default=RESULTS / "lengths.csv")
    m.set_defaults(fn=cmd_measure)
    i = sub.add_parser("inoculate", help="drive the simulated pipette to the measured root tips")
    i.add_argument("--lengths", type=Path, default=RESULTS / "lengths.csv")
    i.add_argument("--images", type=Path, default=DATA / "test" / "images")
    i.add_argument("--out", type=Path, default=RESULTS / "inoculation.csv")
    i.set_defaults(fn=cmd_inoculate)
    e = sub.add_parser("demo", help="test plates -> measurements -> inoculation, with the trained model")
    e.add_argument("--data", type=Path, default=DATA)
    e.add_argument("--model", type=Path, default=MODEL)
    e.set_defaults(fn=cmd_demo)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
