# Design notes


## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
|---|---|---|
| Q-table (11×11, `-inf` on illegal orders) | Saved | It is what was learned; the result of `evaluate` |
| Visit counts per (state, action) | Saved | The step size `alpha / (1 + n / half_life)` depends on them |
| Current stock (state) | Saved | The next day starts from it |
| Shop state (`env.get_state()`: stock, day in episode, demand RNG) | Saved | Next demand draws and the 100-day episode cut must continue exactly |
| Agent RNG state (exploration) | Saved | Next epsilon-greedy draws must be the same as in one long run |
| fee, seed, alpha, half-life, epsilon | Saved | Needed to continue and to check a resume matches |
| days_trained | Saved | Reported by `evaluate`, summed over sessions |
| format_version | Saved | Lets the program reject files it cannot read |
| Legal-action mask, shop parameters | Recomputed | Fully determined by the fee |
| Greedy policy, score, optimum, regret, q_sha256 | Recomputed in `evaluate` | Derived from the Q-table and fee; cheap |

Why not save only fee, seed and days and replay? Replaying would make every resume
cost as much as all earlier sessions together, so training time grows with the total
history instead of with the new days. It also breaks if anything in the replay changes:
a new numpy version with a different random stream, an edited learner function or
different settings would silently give a different table. A saved state does not
depend on being able to redo the past. My check: 2000 days + resume 1000 days gave
`q_sha256` 7ba4d3f1… , the same as 3000 days in one run.

## 2. Tools and storage

- **Checkpoint format: JSON.** Alternative: `np.savez`/pickle. JSON is readable, and
  `get_state()` already returns JSON-friendly values. Python's `json` writes floats with
  `repr`, so they round-trip bit for bit; `-inf` is written as `-Infinity`. Pickle can
  run code when loaded and is tied to Python versions. The file is written to a
  temporary name and then renamed, so a crash cannot leave a half-written checkpoint.
- **Command line library: argparse.** Alternative: click/typer. argparse is in the
  standard library (no extra dependency), supports subcommands and custom type checks,
  and exits with code 2 and a short message on bad arguments.
- **Test tool: pytest.** Alternative: unittest. Less boilerplate, `tmp_path` and
  `capsys` fixtures, and `parametrize` to test many resume split points and bad
  arguments with one test.
- **Dependency pinning: `requirements.txt` with `==` versions from `pip freeze`.**
  Alternative: uv with `uv.lock`. pip and venv come with Python, so a stranger needs
  nothing extra.
- **CI: GitHub Actions** on every push and pull request, Python 3.12, runs pytest.
  Alternative: GitLab CI. The repository is on GitHub, so Actions needs no extra account.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | stderr message, exit 1 | `test_missing_checkpoint` |
| Checkpoint truncated (not valid JSON) | stderr message, exit 1 | `test_truncated_checkpoint` |
| Unknown format version | stderr message, exit 1 | `test_wrong_version` |
| Valid JSON with broken contents | stderr message, exit 1 | `test_damaged_contents` |
| Resume with different fee/seed/alpha/epsilon/half-life | stderr message, exit 1, `--out` not written | `test_resume_mismatch_writes_nothing` |
| Argument missing or out of range | argparse usage message, exit 2, `--out` not written | `test_bad_arguments`, `test_compare_needs_two_seeds` |

Not handled: a checkpoint that is valid JSON with all keys and right types, but whose
numbers were edited by hand (for example one Q value changed). The program would
continue from it silently. Handling it would need a checksum of the content stored in
the file and checked on load.

## 4. AI-use declaration

I used Claude (Anthropic) to create the first versions of
`shoplearn/checkpoint.py`, `shoplearn/training.py`, `shoplearn/__main__.py`, the tests
in `tests/`, `pytest.ini`, the CI workflow, this README and a draft of this DESIGN.md.
It also helped me write the table.

`shoplearn/learners.py` contains my own three functions from Lab 07. I ran every
command and test myself, checked that the resumed table matches the one-run table,
and read all the code so I can explain it.ы
