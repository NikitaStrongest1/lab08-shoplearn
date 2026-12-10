"""Command line: python -m shoplearn train | evaluate | compare."""

import argparse
import json
import math
import sys

from shoplearn import checkpoint, training


def _int_at_least(low):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}")
        if value < low:
            raise argparse.ArgumentTypeError(f"must be >= {low}, got {value}")
        return value
    return parse


def _float_in(name, ok):
    def parse(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}")
        if math.isnan(value) or not ok(value):
            raise argparse.ArgumentTypeError(f"{name} out of range: {text}")
        return value
    return parse


def build_parser():
    p = argparse.ArgumentParser(prog="python -m shoplearn")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train (or resume) and save a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True)
    t.add_argument("--days", type=_int_at_least(1), required=True)
    t.add_argument("--seed", type=_int_at_least(0), required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume")
    t.add_argument("--alpha", type=_float_in("alpha", lambda a: 0 < a <= 1))
    t.add_argument("--half-life", type=_float_in("half-life", lambda h: h > 0))
    t.add_argument("--epsilon", type=_float_in("epsilon", lambda e: 0 <= e <= 1))

    e = sub.add_parser("evaluate", help="report how good a saved policy is")
    e.add_argument("file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07")
    c.add_argument("--fee", type=_int_at_least(0), required=True)
    c.add_argument("--days", type=_int_at_least(1), required=True)
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True)
    return p


DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


def cmd_train(args):
    given = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume:
        st = checkpoint.load(args.resume)
        for key, value in [("fee", args.fee), ("seed", args.seed), *given.items()]:
            if value is not None and value != st[key]:
                raise checkpoint.CheckpointError(
                    f"--{key.replace('_', '-')} {value} does not match the checkpoint ({st[key]})")
    else:
        settings = {k: (DEFAULTS[k] if v is None else v) for k, v in given.items()}
        st = training.new_state(args.fee, args.seed, **settings)
    st = training.train(st, args.days)
    checkpoint.save(args.out, training.to_json(st))


def main(argv=None):
    args = build_parser().parse_args(argv)  # argparse exits with code 2 on bad arguments
    try:
        if args.command == "train":
            cmd_train(args)
        elif args.command == "evaluate":
            print(json.dumps(training.evaluate(checkpoint.load(args.file))))
        else:
            print(json.dumps(training.compare(args.fee, args.days, args.n_seeds)))
    except (checkpoint.CheckpointError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        # valid JSON whose contents are not a usable checkpoint
        print(f"error: checkpoint is damaged ({exc})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())