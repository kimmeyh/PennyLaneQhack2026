# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 6: The Salary Cap (200 pts).

STATUS: SOLVED. Both public test cases pass locally.

Challenge statement
===================

Resource estimation is sometimes presented in the following (simplified)
flow: pick a quantum algorithm (represented by a circuit of a certain size),
compile it, count the T gates, multiply by a per-T-gate time (based on some
assumptions), and read off a runtime:

    T_wall = N_T * t_T.

It is often helpful to think of resource estimation in the following
alternative direction: given certain characteristics of a quantum computer
(e.g., a fixed logical T-gate time, fixed by the code distance and the cycle
time, a given number of logical qubits available, and a timeline for the
project or for allocated compute time), how large of a problem, represented
by a given algorithm, fits within those constraints?

Quantum phase estimation is a good place to ask at a high level, because the
trade-off is fairly clean. With m estimation wires the phase resolution is

    eps = 2^-m,

so every extra wire gets you exactly one more bit of the phase. It also costs
you roughly a doubling of the work, because QPE applies the controlled base
unitary sum_{k=0}^{m-1} 2^k = 2^m - 1 times. One more bit for twice the
runtime is part of the bargain of phase estimation, and it is a far better
bargain than sampling, where one more decimal digit costs a factor of one
hundred extra samples/shots.

With (textbook) quantum phase estimation, two characteristics decide the
answer to the earlier question of how large of a problem we might be able to
run given certain hardware constraints.

The first is the base unitary. The T-count of QPE depends directly on what
you are estimating the phase of. If you use a single-qubit rotation, the
powers U^(2^k) collapse, for example RZ(theta)^(2^k) = RZ(2^k theta), so the
controlled-powers block does not grow at all, and the cost you measure is in
larger part the cost of the inverse QFT. A generic multi-qubit unitary on the
other hand has no such structure, its powers genuinely accumulate, and the
controlled-powers block dominates.

The second is the rotation synthesis precision. There is no exact Clifford+T
circuit for an arbitrary rotation, so every rotation must be approximated, at
a cost that grows roughly like log(1/eps_rot) T gates apiece.

A key characteristic of resource estimation is that it is a symbolic
calculation. It never builds a state vector, so it will easily cost a routine
on hundreds of qubits that could not be simulated on any classical computer.

Challenge code
--------------
In the code below you must complete this function:

affordable_precision: returns the largest QPE size that fits a wall-clock
budget. Its arguments are:

- t_gate_seconds (float): the time to execute one logical T gate, in
  seconds.
- budget_seconds (float): the total wall-clock budget, in seconds.
- max_estimation_wires (int): a safety bound on the search. A correct model
  never reaches it.

Take the base unitary to be a generic two-qubit unitary,
qre.QubitUnitary(num_wires=2), and build phase estimation on it with qre.QPE.
Cost it in the gate set GATE_SET provided in the code, with the single-qubit
rotation precision set to ROTATION_PRECISION through a qre.ResourceConfig.

The runtime of a size is its T-count times t_gate_seconds, and a size is
affordable when that runtime is no greater than budget_seconds. You want the
largest affordable m. Because the T-count grows monotonically in m, you may
stop at the first size that overruns.

There are two rules on how the answer is reached, both enforced by tests:

1. The T-count you return must match what qre.estimate reports at the size
   you return. Reading it out of the result object is the point of the
   exercise, rather than reproducing it from a formula worked out
   beforehand.
2. Your search must cost more than one size. Finding the largest size that
   fits means comparing sizes, so qre.estimate has to be called at least
   twice. How you search is up to you. For example, a scan upwards from
   m = 1 and a binary search both pass.

Input
-----
A Python list of two floats, [t_gate_seconds, budget_seconds]:

- t_gate_seconds (float): the time to execute one logical T gate, in
  seconds.
- budget_seconds (float): the total wall-clock budget, in seconds.

Output
------
A Python tuple of three values, (num_estimation_wires, precision, t_count):

- num_estimation_wires (int): the largest affordable m.
- precision (float): the phase resolution 2 ** -m that size buys.
- t_count (int): the T-count at that size, as reported by qre.estimate.

The wire count and the T-count are compared exactly, so cast them with
int(...); the resolution is compared to a relative tolerance of 1e-12, which
any of 2.0 ** -m, 0.5 ** m or 1 / 2 ** m will satisfy. Return plain Python
numbers rather than NumPy scalars, a NumPy integer or boolean cannot be
serialised by the grader.

Test cases
----------
Two test cases are shown to you; the remaining cases are hidden and run when
you submit.

As an example, for input [1e-06, 1.0], your solution should output
(9, 0.001953125, 684108).

This means that a logical T gate takes one microsecond and you have one
second of machine time, so the budget is a million T gates. Walking up the
sizes, m = 9 costs 684,108 T gates, which is 0.684 seconds and fits, while
m = 10 costs 1,366,956 T gates, which is 1.367 seconds and does not. So nine
wires is the largest affordable size, and it gets you a phase resolution of
2^-9 = 0.001953125.

    test_input: [1e-06, 1.0]    expected_output: [9, 0.001953125, 684108]
    test_input: [0.001, 60.0]   expected_output: [5, 0.03125, 42252]

Notes
-----
- qp.estimator exists in the installed PennyLane 0.45.1. A quick check
  (not a solution) gave a T-count of 684108 for QPE with 9 estimation wires,
  which matches the example above. So the API in the template works here.
"""
import json
import pennylane as qp
import pennylane.numpy as np

qre = qp.estimator

GATE_SET = {"Hadamard", "S", "CNOT", "T"}
ROTATION_PRECISION = 1e-6


def affordable_precision(t_gate_seconds, budget_seconds, max_estimation_wires=40):
    """Finds the largest quantum phase estimation that fits a wall-clock budget.

    Args:
        t_gate_seconds (float): The time to execute one logical T gate, in seconds.
        budget_seconds (float): The total wall-clock budget, in seconds.
        max_estimation_wires (int): A safety bound on the search. A correct model never
            reaches it; a model that returns exactly this value has not found a limit,
            it has run out of loop.

    Returns:
        tuple[int, float, int]: The largest affordable number of estimation wires m,
            the phase resolution 2**-m that buys, and the T-count at that size.
    """


    # Step 1: build a qre.ResourceConfig and set the single-qubit rotation precision
    #
    # Step 2: estimate QPE on a generic 2-qubit base unitary
    # Step 3: the runtime is the T-count times t_gate_seconds.
    best = None
    # Put your code here #

    # Step 1: the settings for every estimate.
    # Every rotation must be built from T gates. The more precise we want
    # each rotation, the more T gates it takes. ResourceConfig is where we
    # tell the estimator how precise (here 1e-6).
    config = qre.ResourceConfig()
    config.set_single_qubit_rot_precision(ROTATION_PRECISION)

    # Steps 2 and 3: try m = 1, 2, 3, ... and stop at the first m that
    # does not fit. The T-count only grows as m grows, so once one size is
    # too slow, every bigger size is too slow too.
    for m in range(1, max_estimation_wires + 1):
        # Describe phase estimation with m estimation wires on a generic
        # 2-qubit unitary. Nothing is simulated: the estimator only counts
        # gates, which is why it is fast even for big circuits.
        qpe = qre.QPE(qre.QubitUnitary(num_wires=2), num_estimation_wires=m)

        # Count the gates after breaking everything down into GATE_SET.
        # We call qre.estimate here (not a formula), as the rules require.
        resources = qre.estimate(qpe, gate_set=GATE_SET, config=config)
        t_count = int(resources.gate_counts.get("T", 0))

        # Time = number of T gates x time per T gate.
        runtime = t_count * t_gate_seconds
        if runtime > budget_seconds:
            # Too slow. The last size that fit (saved in "best") is the
            # answer, so stop searching.
            break

        # This size fits. Save it, then try one more wire.
        # 2.0 ** -m is the phase resolution: each extra wire halves it.
        # int() and float() give plain Python numbers for the grader.
        best = (int(m), float(2.0 ** -m), int(t_count))

    return best


# These functions are responsible for testing the solution.
#
# Everything the grader needs is copied into local variables at the top of run(),
# before any of your code runs, and the verdict is decided there. Your solution
# body executes inside affordable_precision, in this same module namespace, so it
# could rebind any name defined at module level -- including check(). None of the
# names the grade depends on are read from that namespace after your code runs.
def run(test_case_input: str) -> str:
    loads, dumps, close = json.loads, json.dumps, np.isclose
    estimator = qre
    real_estimate = estimator.estimate
    make_qpe, make_base = estimator.QPE, estimator.QubitUnitary
    make_config = estimator.ResourceConfig
    gate_set, rot_precision = set(GATE_SET), ROTATION_PRECISION
    t_gate, budget = loads(test_case_input)
    calls = []

    def audited(*args, **kwargs):
        """Records the T-count of every size your search actually costs."""
        resources = real_estimate(*args, **kwargs)
        calls.append(int(resources.gate_counts.get("T", 0)))
        return resources

    def reference_t_count(wires):
        """Costs one QPE size exactly as the challenge specifies it."""
        config = make_config()
        config.set_single_qubit_rot_precision(rot_precision)
        resources = real_estimate(
            make_qpe(make_base(num_wires=2), num_estimation_wires=wires),
            gate_set=gate_set,
            config=config,
        )
        return int(resources.gate_counts.get("T", 0))

    estimator.estimate = audited
    try:
        best = affordable_precision(t_gate, budget)
    finally:
        estimator.estimate = real_estimate

    if best is None:
        raise AssertionError(
            "Your function returned None, so no size was ever recorded as "
            "affordable. Every test case here has an affordable size of at least "
            "m = 1, so check that your loop starts at m = 1 and that you record "
            "the current size as the best one before moving on to the next.")
    try:
        wires, precision, t_count = best
    except (TypeError, ValueError):
        raise AssertionError(
            "Return exactly three values: the number of estimation wires, the "
            "phase resolution, and the T-count.")
    wires = int(wires)
    if wires < 1:
        raise AssertionError(
            "You reported " + str(wires) + " estimation wires. The search starts "
            "at m = 1.")
    if wires > 40:
        raise AssertionError(
            "You reported " + str(wires) + " estimation wires, past the "
            "max_estimation_wires safety bound. A correct model never reaches it.")
    if not close(float(precision), 2.0 ** -wires, rtol=1e-12, atol=0.0):
        raise AssertionError(
            "You reported " + str(wires) + " wires with a resolution of "
            + str(float(precision)) + ", but the resolution that buys is 2**-m = "
            + str(2.0 ** -wires) + ".")
    if len(calls) < 2:
        raise AssertionError(
            "The estimator was called " + str(len(calls)) + " time(s). Finding the "
            "largest affordable size means comparing sizes, so call qre.estimate "
            "inside your search rather than obtaining the T-count another way.")
    here = reference_t_count(wires)
    if int(t_count) != here:
        raise AssertionError(
            "At m = " + str(wires) + " the T-count is " + str(here) + ", but you "
            "reported " + str(int(t_count)) + ". If you are within a fraction of a "
            "percent, the rotation precision is not set to ROTATION_PRECISION. If "
            "you are off by orders of magnitude, the base unitary is wrong -- it "
            "must be qre.QubitUnitary(num_wires=2).")
    if here * t_gate > budget:
        raise AssertionError(
            "m = " + str(wires) + " costs " + str(here) + " T gates, which run for "
            + str(here * t_gate) + " s against a budget of " + str(budget) + " s. "
            "That size does not fit -- keep the largest one that does.")
    if reference_t_count(wires + 1) * t_gate <= budget:
        raise AssertionError(
            "m = " + str(wires) + " fits, but so does m = " + str(wires + 1) + ". "
            "Return the largest affordable size, not the first one you find.")
    return dumps([wires, float(precision), int(t_count)])


def check(solution_output: str, expected_output: str) -> None:
    # run() has already decided the grade; this is a redundant second comparison
    # against the stored answer.
    got, exp = json.loads(solution_output), json.loads(expected_output)
    assert got[0] == exp[0], "Wrong number of estimation wires."
    assert np.isclose(got[1], exp[1], rtol=1e-12, atol=0.0), \
        "Wrong phase resolution -- it should be 2**-m."
    assert got[2] == exp[2], "T-count mismatch."


# These are the public test cases
test_cases = [
    ('[1e-06, 1.0]', '[9, 0.001953125, 684108]'),
    ('[0.001, 60.0]', '[5, 0.03125, 42252]')
]

# This will run the public test cases locally
for i, (input_, expected_output) in enumerate(test_cases):
    print(f"Running test case {i} with input '{input_}'...")

    try:
        output = run(input_)

    except Exception as exc:
        print(f"Runtime Error. {exc}")

    else:
        if message := check(output, expected_output):
            print(f"Wrong Answer. Have: '{output}'. Want: '{expected_output}'.")

        else:
            print("Correct!")
