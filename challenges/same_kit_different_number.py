# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 3: Same Kit, Different Number (100 pts).

STATUS: SOLVED. Both public test cases pass locally. 40 random cases (20 same
gate with a random phase, 20 different gates) also pass.

Challenge statement
===================

Two different matrices can be the same gate.

If V = e^{i alpha} U for some real alpha, then U and V act identically on
every state, and no measurement performed on that qubit can tell them apart.
The reason is that measurement probabilities are built from squared
magnitudes: for any state |psi> and any observable, the phase e^{i alpha}
appears once in the amplitude and once, conjugated, in its complex conjugate,
so it cancels:

    |<phi| V |psi>|^2 = |e^{i alpha}|^2 |<phi| U |psi>|^2 = |<phi| U |psi>|^2.

This is why -H and H are the same gate, and why qp.matrix returning a matrix
that differs from yours by a sign may not be an error.

Turning a global phase into a relative phase
--------------------------------------------
A global phase multiplies the whole state, so it drops out in the measurement
process. A relative phase between two branches of a superposition does not.
This is effectively what gives rise to interference effects in the
measurement process at the end of a quantum computation. Controlling a gate
converts the former into the latter.

Suppose M = e^{i alpha} I and put the control wire in |+> with the target in
|0>. The controlled operation acts on the |1> branch only:

    ctrl(M) (|0> + |1>)/sqrt(2) (x) |0>
        = (|0> + e^{i alpha} |1>)/sqrt(2) (x) |0>.

The target remains untouched, but the control now carries a relative phase
alpha. A second Hadamard turns that phase into an observable measure of
population,

    H (|0> + e^{i alpha} |1>)/sqrt(2)
        = cos(alpha/2) e^{i alpha/2} |0> - i sin(alpha/2) e^{i alpha/2} |1>,

so the probability of reading 1 on the control is

    P(1) = sin^2(alpha/2).

This is the mechanism behind phase kickback, and behind quantum algorithms
that read an eigenvalue out of a controlled unitary.

Challenge statement
-------------------
You are handed two 2x2 unitaries, U and V. You will need to construct the
quantity

    M = V U^dagger,

and answer the following three questions.

1. Is V the same gate as U up to a global phase?
2. If so, what is that phase alpha, folded into the range [0, 2 pi)? If not,
   report 0.0.
3. Implement the phase kickback circuit described above with the control and
   target wires initialised as |0>. What is the probability of measuring 1 on
   the control wire?

    control: |0> --H-----*-----H-- measure
                         |
    target:  |0> -------[M]-------

Challenge code
--------------
You must complete this function:

- same_gate_and_phase: returns the verdict, the phase, and the control
  probability. Its arguments are:
    u_matrix (np.ndarray): a 2x2 complex unitary.
    v_matrix (np.ndarray): a 2x2 complex unitary.

Input
-----
Each test case is a Python dict with two keys, "u" and "v". Each matrix is
written as a list of 2 rows, each row a list of 2 entries, and each entry a
[real, imaginary] pair of floats. The second public test case, U = X and
V = Z, looks like this:

    {
        "u": [[[0.0, 0.0], [1.0, 0.0]],
              [[1.0, 0.0], [0.0, 0.0]]],
        "v": [[[1.0, 0.0], [0.0, 0.0]],
              [[0.0, 0.0], [-1.0, 0.0]]],
    }

You never handle that pair format yourself. The grading code converts both
matrices into single complex np.ndarrays before calling your function, so
u_matrix and v_matrix arrive as ordinary 2x2 arrays of complex numbers.

The two public test cases are U = H with V = -H (the same gate, with
alpha = pi), and U = X with V = Z (not the same gate). The remaining cases are
hidden.

Output
------
Return a tuple of three plain Python values:

    (same_gate, alpha, p_one)

- same_gate (bool): whether V is U up to a global phase.
- alpha (float): the phase in [0, 2 pi), or 0.0 when same_gate is False.
- p_one (float): the probability of measuring 1 on the control wire.

The two floats are compared to within a tolerance of 1e-5.

Notes
-----
- When M is not a multiple of I, the kickback circuit still runs. Then P(1)
  depends on M itself, so it must come from simulating the circuit, not from
  sin^2(alpha/2).
- The grader checks the circuit itself. It wraps qp.device to record every
  circuit run, and it requires: exactly 1 circuit run, exactly 1 qp.probs on
  the single control wire (no qp.state), at least 1 controlled operation,
  each controlled on the measured wire with 1 target. It replays the circuit
  and checks that p_one matches. When same_gate is True, it also checks
  p_one = sin^2(alpha/2).

Solution summary
----------------
- M = V U^dagger. same_gate is True when M is (within 1e-6) a phase times I.
- alpha = np.angle(M[0,0]) folded into [0, 2 pi) with % (2 pi).
- Circuit: H on the control, controlled-M on the target, H on the control,
  then qp.probs on the control. p_one is the second probability.
"""
import json
import pennylane as qp
import pennylane.numpy as np

def same_gate_and_phase(u_matrix, v_matrix):
    """Decides whether two unitaries are the same gate, and exposes the phase.

    Args:
        u_matrix (np.ndarray): A 2x2 unitary matrix with complex entries.
        v_matrix (np.ndarray): A 2x2 unitary matrix with complex entries.

    Returns:
        tuple[bool, float, float]: Whether v_matrix equals u_matrix up to a
            global phase; the phase alpha in [0, 2*pi) if so and 0.0 if not;
            and the probability of measuring 1 on the control wire of the
            phase kickback circuit described in the problem statement.
    """
    dev = qp.device("default.qubit", wires=2)


    # Step 1: form M = V U^dagger.
    # Step 2: read alpha off the leading entry of M with np.angle, and fold it
    #         into [0, 2*pi). A bare np.angle returns (-pi, pi] and will fail the tests.
    # Step 3: build the phase kickback circuit.
    same_gate = False
    alpha = 0.0
    p_one = 0.0
    # Put your code here #

    # --- Step 1: M = V U^dagger -------------------------------------------
    # U^dagger "undoes" U. So if V is just U times a phase e^{i alpha},
    # then M = e^{i alpha} U U^dagger = e^{i alpha} I: a phase times the
    # identity. If V is a different gate, M is something else.
    # .conj().T is the "dagger": flip the matrix and take complex conjugates.
    m_matrix = v_matrix @ u_matrix.conj().T

    # --- Step 2: is M a phase times I? If so, read off alpha --------------
    # M = e^{i alpha} I means: both off-diagonal entries are 0, and both
    # diagonal entries are the same number e^{i alpha}. We compare with a
    # small tolerance (1e-6), because computer arithmetic and rounded inputs
    # add tiny errors.
    leading = m_matrix[0, 0]
    same_gate = bool(np.allclose(m_matrix, leading * np.eye(2), atol=1e-6))

    if same_gate:
        # np.angle gives the phase in (-pi, pi]. The task wants [0, 2*pi),
        # so we "fold" it: % (2*pi) adds 2*pi to negative angles and leaves
        # the others alone. Example: -pi/2 becomes 3*pi/2.
        alpha = float(np.angle(leading) % (2 * np.pi))
        # A tiny negative rounding error, like -1e-17, would fold to almost
        # 2*pi. That is the same phase as 0, so report it as 0.
        if np.isclose(alpha, 2 * np.pi, atol=1e-12):
            alpha = 0.0
    else:
        alpha = 0.0  # the task asks for 0.0 when the gates differ

    # --- Step 3: the phase kickback circuit -------------------------------
    # Wire 0 is the control, wire 1 is the target. Both start in |0>.
    # We must use the "dev" made above, because the grader watches it: it
    # wants exactly 1 run, with qp.probs on the control wire only.
    @qp.qnode(dev)
    def kickback():
        # H puts the control in |+> = (|0> + |1>)/sqrt(2).
        qp.Hadamard(wires=0)
        # Apply M to the target only in the |1> branch of the control.
        # If M = e^{i alpha} I, the target does not change, but the |1>
        # branch picks up the phase e^{i alpha}. That phase now belongs
        # to the control: it was "kicked back".
        qp.ctrl(qp.QubitUnitary(m_matrix, wires=1), control=0)
        # A second H turns the phase into a change in the odds:
        # P(1) = sin^2(alpha / 2) when M is a phase times I.
        qp.Hadamard(wires=0)
        # The chances of reading 0 and 1 on the control wire.
        return qp.probs(wires=0)

    # Run the circuit once. Index 1 is the chance of measuring 1.
    probabilities = kickback()
    p_one = float(probabilities[1])

    # Return plain Python values, as the task asks.
    return same_gate, alpha, p_one


# These functions are responsible for testing the solution.
def to_matrix(rows):
    """Turns a 2x2 nested list of [real, imaginary] pairs into a complex matrix."""
    return np.array([[complex(entry[0], entry[1]) for entry in row] for row in rows])


AUDIT = {"tapes": []}
_real_device = qp.device
STATE_READOUTS = ("StateMP", "DensityMatrixMP", "PurityMP", "VnEntropyMP", "MutualInfoMP")


def audited_device(*args, **kwargs):
    """Wraps a device so the grader can see which circuits were actually run."""
    dev = _real_device(*args, **kwargs)
    inner = dev.execute

    def execute(circuits, *args, **kwargs):
        batch = [circuits] if isinstance(circuits, qp.tape.QuantumScript) else circuits
        for tape in batch:
            AUDIT["tapes"].append(tape)
        return inner(circuits, *args, **kwargs)

    dev.execute = execute
    return dev


def violation(p_one):
    """Returns a message if the reported probability did not come from the circuit."""
    tapes = AUDIT["tapes"]
    if len(tapes) != 1:
        return ("Expected exactly one circuit execution, saw " + str(len(tapes))
                + ". Part 3 asks for the probability read off the phase kickback "
                "circuit, so that circuit has to be built and run.")
    tape = tapes[0]
    measurements = tape.measurements
    for m in measurements:
        if type(m).__name__ in STATE_READOUTS:
            return ("Disallowed measurement: " + type(m).__name__ + ". Read the "
                    "control wire with qp.probs, not the full state.")
    if len(measurements) != 1 or type(measurements[0]) is not qp.measurements.ProbabilityMP:
        return ("Return exactly one qp.probs measurement on the control wire. "
                "Saw: " + str([type(m).__name__ for m in measurements]) + ".")
    if len(measurements[0].wires) != 1:
        return ("Measure qp.probs on the single control wire, not on "
                + str(len(measurements[0].wires)) + " wires.")
    control = measurements[0].wires[0]
    controlled = [op for op in tape.operations if len(op.control_wires) > 0]
    if len(controlled) == 0:
        return ("Your circuit contains no controlled operation. A global phase is "
                "only visible once the gate carrying it is controlled.")
    for op in controlled:
        if control not in list(op.control_wires):
            return ("The controlled operation " + type(op).__name__ + " is not "
                    "controlled on the wire you measured (wire " + str(control)
                    + "). The phase is kicked back onto the control wire.")
        targets = [w for w in op.wires if w not in list(op.control_wires)]
        if len(targets) != 1:
            return ("The controlled operation " + type(op).__name__ + " acts on "
                    + str(len(targets)) + " target wires. M is a single-qubit "
                    "unitary, so it has exactly one target.")
    replay = qp.tape.QuantumScript(tape.operations, tape.measurements)
    device = _real_device("default.qubit", wires=list(tape.wires))
    probs = np.array(qp.execute([replay], device)[0]).flatten()
    if not np.isclose(float(probs[1]), float(p_one), atol=1e-5):
        return ("The probability you returned is not the one your circuit produced. "
                "Your circuit gives " + str(round(float(probs[1]), 6)) + " for index 1.")
    return None


def inconsistent(same_gate, alpha, p_one):
    """Applies the free self-check from the problem statement: P(1) = sin^2(alpha/2)."""
    if not bool(same_gate):
        return None
    predicted = float(np.sin(float(alpha) / 2.0) ** 2)
    if np.isclose(predicted, float(p_one), atol=1e-5):
        return None
    return ("You reported the same gate with alpha = " + str(round(float(alpha), 6))
            + " and P(1) = " + str(round(float(p_one), 6)) + ", but when the two "
            "matrices are the same gate P(1) must equal sin^2(alpha/2) = "
            + str(round(predicted, 6)) + ". One of the two is wrong: check the fold "
            "of alpha into [0, 2*pi) and the order of the Hadamards in the circuit.")


def run(test_case_input: str) -> str:
    case = json.loads(test_case_input)
    u_matrix = to_matrix(case["u"])
    v_matrix = to_matrix(case["v"])
    AUDIT["tapes"] = []
    qp.device = audited_device
    try:
        same_gate, alpha, p_one = same_gate_and_phase(u_matrix, v_matrix)
    finally:
        qp.device = _real_device
    # Raised here rather than deferred to check(), so that a solution which rebinds
    # check() in the module namespace cannot swallow the verdict.
    message = violation(p_one) or inconsistent(same_gate, alpha, p_one)
    if message is not None:
        raise AssertionError(message)
    return json.dumps([bool(same_gate), float(alpha), float(p_one)])


def check(solution_output: str, expected_output: str) -> None:
    got = json.loads(solution_output)
    exp = json.loads(expected_output)
    assert bool(got[0]) == bool(exp[0]), \
        "Wrong verdict -- two matrices can be the same gate without being equal."
    assert np.isclose(got[1], exp[1], atol=1e-5), \
        "Wrong phase -- did you fold np.angle into [0, 2*pi)?"
    assert np.isclose(got[2], exp[2], atol=1e-5), \
        "Wrong control probability -- check the order of the Hadamards and that " \
        "you controlled M rather than V."


# These are the public test cases
test_cases = [
    ('{"u": [[[0.7071067811865475, 0.0], [0.7071067811865475, 0.0]], [[0.7071067811865475, 0.0], [-0.7071067811865475, 0.0]]], "v": [[[-0.7071067811865475, 0.0], [-0.7071067811865475, 0.0]], [[-0.7071067811865475, 0.0], [0.7071067811865475, 0.0]]]}', '[true, 3.14159265359, 1.0]'),
    ('{"u": [[[0.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]]], "v": [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [-1.0, 0.0]]]}', '[false, 0.0, 0.5]')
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
