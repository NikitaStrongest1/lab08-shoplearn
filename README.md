# shoplearn

The Lab 07 Q-learning inventory learner as a command-line program that saves its
state and resumes later with exactly the same results.

## Install (Python 3.12)

```
git clone https://github.com/NikitaStrongest1/lab08-shoplearn.git
cd lab08-shoplearn
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train, resume, evaluate

```
python -m shoplearn train --fee 200 --days 2000 --seed 1 --out run.ckpt
python -m shoplearn train --fee 200 --days 1000 --seed 1 --resume run.ckpt --out run.ckpt
python -m shoplearn evaluate run.ckpt
```

`evaluate` prints one JSON object: `days_trained`, `fee`, `seed`, `score`,
`optimum`, `regret`, `policy` (order for stock 0..10) and `q_sha256`.
Training 2000 + 1000 days gives the same `q_sha256` as 3000 days in one run.

Optional training settings: `--alpha` (default 0.5), `--half-life` (default 50,
`inf` allowed), `--epsilon` (default 0.2). On resume they are read from the
checkpoint; if given, they must match it.

## Compare the three routes of Lab 07

```
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Tests

```
python -m pytest -q
```

The same tests run on every push in GitHub Actions (`.github/workflows/tests.yml`).

## Errors

A missing, damaged or wrong-version checkpoint, a bad argument, or a resume whose
settings do not match the checkpoint gives a one-line message on stderr and a
non-zero exit code. No output file is written.

## Layout

- `shoplearn/learners.py`: my three Lab 07 functions
- `shoplearn/training.py`: resumable training loop, evaluate, compare
- `shoplearn/checkpoint.py`: versioned JSON checkpoint
- `shoplearn/__main__.py`: command line
- `lab08_core.py`: supplied by the course, unchanged
- `tests/`: pytest tests