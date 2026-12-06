# PennyLane QHack 2026: Hobbyist Practice Solutions

My own attempts at the PennyLane QHack 2026 coding challenges. I did them as a
hobbyist, for practice. Please read the notice below before you use any of it.

## Please read first

1. **I was not an official entrant.** I worked these problems on my own time,
   as a hobby.
2. **This is a reference only.** I share it as an example for other people who
   want to learn about quantum computing. It is not an official answer key.
3. **There may be errors.** I do not guarantee that the code or the notes are
   correct. Check the work yourself before you rely on it.
4. **No one judged these solutions.** No QHack judge or grader reviewed or
   scored them. "Passes" in this repo means only that the public test cases in
   each file pass on my computer. Hidden test cases may fail. When a file says
   "grade", "grader", "Silver", or "Gold", it means the local check script that
   came with the starter code. It is not an official score.

I made this repo public after QHack 2026 ended on 2026-12-02.

This repo is not affiliated with, or endorsed by, Xanadu, PennyLane, or the
QHack organizers.

I used an AI coding assistant (Claude, by Anthropic) to help write and check
the code and notes. Commits it helped with carry a "Co-Authored-By: Claude"
line. I reviewed the work, but the AI may also have made errors.

The challenge statements, starter code, and images in this repo come from the
QHack 2026 coding challenges. They belong to their original authors. My work is
the solution code and the notes.

## Known gaps

- `challenges/personal_best_gold.py` (Group 3, Problem 8) is **not solved**. It
  reaches the Silver grade, not Gold. The file explains why.
- `challenges/personal_best_gold_60pct_failing.py` is a study file, not a
  solution. It fails the grader on purpose. It records the methods I tried for
  Gold and why each one fell short.
- Six problem files have no status note at the top: `diffuse_and_conquer.py`,
  `fermionic_vqe.py`, `ghz_parity_checks.py`, `grovers_little_helper.py`,
  `hidden_subgroup_stage.py`, and `qft_four_qubits.py`. On 2026-12-05, all of
  their public test cases passed on my computer. `grovers_little_helper.py` is
  slow and can take more than 10 minutes to run.

## What is here

- `challenges/`: one Python file for each problem. Most files start with a
  status note, the challenge statement, and my notes on the method.
- `challenges/images/`: figures from the challenge statements.

## How to run a solution

You need Python 3.12 or newer. This project uses [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python challenges/qft_four_qubits.py
```

Each problem file runs its own public test cases and prints `Correct!` or an
error for each case. `diffuse_and_conquer_angles.py` is a helper script, not a
problem file. It makes the numbers that `diffuse_and_conquer.py` uses.

## License

- My code, including the comments and notes in the `.py` files, uses the
  [MIT License](LICENSE).
- My written docs, such as this README, use
  [CC BY 4.0](LICENSE-CC-BY-4.0).
- The QHack 2026 challenge statements, starter code, test code, and images are
  not mine. Neither license covers them. They belong to their original authors.
