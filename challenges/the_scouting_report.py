# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 2, Problem 3: The Scouting Report (100 pts).

STATUS: SOLVED. Both public test cases pass locally, plus extra checks
against qp.density_matrix on larger registers.

Challenge statement
===================

When we use PennyLane as a quantum circuit simulator, we can cheat and ask for
qp.state() and the full state vector comes back, amplitudes and all. On
hardware that function does not exist. All you ever get back are the
expectation values of observables you chose to measure, and if you did not
choose to measure something, that information is simply gone.

So how do you learn what a qubit is, using only expectation values?

Any single-qubit state is completely determined by three real numbers. This
can be represented in the Pauli basis as follows:

    rho = 1/2 (I + r_x X + r_y Y + r_z Z),    r_i = Tr(rho sigma_i) = <sigma_i>.

Where sigma_i = {I, X, Y, Z}. The coefficients (r_x, r_y, r_z) are the Bloch
vector. The second equality (where Tr(A) is the trace of matrix A) is the crux
of this coding challenge: each component of the Bloch vector is an expectation
value that we can estimate by measuring three observables. That is
single-qubit state tomography, the smallest instance of a ubiquitous technique
in quantum information experiments.

We can also define a quantity known as the purity, which gives a measure of
the length of the Bloch vector, as:

    Tr(rho^2) = 1/2 (1 + r_x^2 + r_y^2 + r_z^2),

such a unit-length Bloch vector means a pure state, and a vector of length
zero means the maximally mixed state I/2, with purity 1/2. Everything in
between is known as a partially mixed state.

Suppose the qubit you are characterising is one half of a two-qubit circuit,
and you ignore the other half. Then a purity below 1 is representative of
entanglement with the qubit you are not measuring. For a Bell state, the
reduced state of either qubit is exactly I/2: the Bloch vector is the zero
vector and the purity is 1/2, the minimum possible. The state of the pair is
perfectly pure and perfectly known, yet neither qubit individually has any
state at all. All of the information lies in the correlations, and looking at
one wire in isolation cannot see it.

Challenge code
--------------
In the code below you must complete this function:

bloch_and_purity: returns the Bloch vector and purity of one wire. Its
arguments are:

- prep (callable): a black-box state preparation acting on all wires. You may
  call it inside your circuits, but you may not inspect it.
- num_wires (int): the total number of wires in the device.
- target_wire (int): the wire to characterise.

You may use only qp.expval. Note that this is enforced: the grader records
every measurement your circuits send to the device and rejects a submission
that uses any measurement other than an expectation value. qp.state,
qp.density_matrix, qp.probs and qp.purity all read the simulator's state
directly, which no hardware can do, so all four are refused. Build your
circuits on the dev provided for you rather than a device of your own, or the
grader will see no measurements at all and reject that too.

Note that target_wire is genuinely an argument. It is not always wire 0, and
the register is not always two wires wide, so measure the wire you are given
rather than the wire the example happens to use.

Input
-----
A dict with two keys:

- "gates": a list of gate specifications describing the state preparation.
  Each entry is a [gate_name, parameters, wires] triple, in which gate_name is
  a str naming a PennyLane operation, parameters is a list of float and is
  empty for a gate that takes none, and wires is a list of int.
- "target_wire": an int, the wire to characterise.

For example:

    {"gates": [["Hadamard", [], [0]], ["CNOT", [], [0, 1]]], "target_wire": 1}

The test harness applies the gates in order to build the prep callable that
your function receives, infers num_wires from the largest wire index used, and
passes "target_wire" straight through as target_wire. You never handle this
dictionary yourself.

Output
------
A tuple of two objects: a list of three float, the Bloch components
[r_x, r_y, r_z], followed by a float, the purity. All four numbers must match
to within an absolute numerical tolerance of 1e-5.

Test cases
----------
(These come from the starter code below. The statement did not list them.)

    input: {"gates": [["RY", [0.6], [0]], ["RZ", [1.3], [0]]], "target_wire": 0}
    expected output: [[0.151041200225, 0.544065877074, 0.82533561491], 1.0]

    input: {"gates": [["RX", [0.8], [0]], ["CRX", [1.4], [0, 1]]], "target_wire": 1}
    expected output: [[0.0, -0.149440145691, 0.87412830171], 0.893216322497]
"""
import json
import pennylane as qp
import pennylane.numpy as np

def bloch_and_purity(prep, num_wires, target_wire):
    """Reconstructs the reduced state of one wire from expectation values only.

    Args:
        prep (callable): A black-box state preparation acting on `num_wires` wires.
            You may call it inside your circuits but you may not inspect it.
        num_wires (int): The total number of wires in the device.
        target_wire (int): The wire to characterise. This is not always wire 0.

    Returns:
        tuple[list[float], float]: The Bloch vector [r_x, r_y, r_z] of `target_wire`
            and its purity Tr(rho^2).
    """
    dev = qp.device("default.qubit", wires=num_wires)


    # Step 1: build one QNode per observable you need. How many do you need?
    # Put your code here #

    # We need 3 observables: X, Y and Z on the target wire. Each one gives one
    # part of the Bloch vector (r_x = <X>, r_y = <Y>, r_z = <Z>). Together,
    # these 3 numbers describe the qubit's state completely.
    #
    # The 3 circuits are the same except for the observable, so a small
    # helper builds them. Each call makes a new QNode that:
    #   1. runs the black-box preparation prep() on all wires, and
    #   2. measures the average value (expval) of ONE Pauli on target_wire.
    # Only qp.expval is used, as the rules require. Every QNode runs on the
    # `dev` made above, so the grader can see the measurements.
    def make_qnode(pauli):
        @qp.qnode(dev)
        def circuit():
            prep()
            # Measure only the wire we were asked about. The other wires
            # are simply not measured, which is how we "ignore" them.
            return qp.expval(pauli(wires=target_wire))

        return circuit

    measure_x = make_qnode(qp.PauliX)
    measure_y = make_qnode(qp.PauliY)
    measure_z = make_qnode(qp.PauliZ)

    # Step 2: execute them and collect the Bloch components r_x, r_y and r_z of
    #         `target_wire`, which is an argument and not a fixed wire.
    # Put your code here #

    # Run each circuit once. float(...) turns each result into a plain number.
    r_x = float(measure_x())
    r_y = float(measure_y())
    r_z = float(measure_z())

    # Step 3: turn the Bloch vector into a purity.
    # Put your code here #

    # Purity = (1 + r_x^2 + r_y^2 + r_z^2) / 2.
    # - Bloch vector of length 1 (a pure state): purity = 1.
    # - Bloch vector of length 0 (completely mixed, like half of a Bell
    #   pair): purity = 1/2.
    # A purity below 1 tells us the target wire is entangled with the
    # wires we did not measure.
    purity = (1 + r_x**2 + r_y**2 + r_z**2) / 2

    # Step 4: return the Bloch vector components and purity

    # The grader expects a list of 3 floats, then the purity as a float.
    return [r_x, r_y, r_z], float(purity)


# These functions are responsible for testing the solution.
def build_prep(gate_list):
    """Turns a list of [gate_name, parameters, wires] entries into a preparation."""
    def prep():
        for name, parameters, wires in gate_list:
            getattr(qp, name)(*parameters, wires=wires)

    return prep


AUDIT = {"measurements": []}
_real_device = qp.device


def audited_device(*args, **kwargs):
    """Wraps a device so that every measurement it executes is recorded."""
    dev = _real_device(*args, **kwargs)
    inner = dev.execute

    def execute(circuits, *args, **kwargs):
        batch = [circuits] if isinstance(circuits, qp.tape.QuantumScript) else circuits
        for tape in batch:
            AUDIT["measurements"].extend(tape.measurements)
        return inner(circuits, *args, **kwargs)

    dev.execute = execute
    return dev


def audit_violation(target_wire):
    """Returns a message if the state was read out rather than measured."""
    seen = AUDIT["measurements"]
    for m in seen:
        if type(m) is not qp.measurements.ExpectationMP:
            return (
                "Disallowed measurement: " + type(m).__name__ + ". This challenge is "
                "qp.expval only. qp.state, qp.density_matrix, qp.purity and qp.probs "
                "all read the simulator's state directly, which hardware cannot do."
            )
    on_target = [m for m in seen if target_wire in list(m.wires)]
    if len(on_target) < 3:
        return (
            "Only " + str(len(on_target)) + " expectation value(s) on wire "
            + str(target_wire) + " reached the device. Three independent observables "
            "are needed, and they must be executed on the `dev` provided for you."
        )
    return None


def run(test_case_input: str) -> str:
    case = json.loads(test_case_input)
    gate_list = case["gates"]
    target_wire = case["target_wire"]
    num_wires = 1 + max(max(wires) for _, _, wires in gate_list)
    AUDIT["measurements"] = []
    qp.device = audited_device
    try:
        r, purity = bloch_and_purity(build_prep(gate_list), num_wires, target_wire)
    finally:
        qp.device = _real_device
    violation = audit_violation(target_wire)
    if violation is not None:
        return json.dumps({"violation": violation})
    return json.dumps([r, purity])


def check(solution_output: str, expected_output: str) -> None:
    got = json.loads(solution_output)
    if isinstance(got, dict):
        raise AssertionError(got["violation"])
    exp = json.loads(expected_output)
    assert np.allclose(got[0], exp[0], atol=1e-5), \
        "Bloch vector is wrong -- you need X, Y and Z, all three on `target_wire`."
    assert np.isclose(got[1], exp[1], atol=1e-5), \
        "Purity is wrong -- it follows from the length of the Bloch vector."


# These are the public test cases
test_cases = [
    ('{"gates": [["RY", [0.6], [0]], ["RZ", [1.3], [0]]], "target_wire": 0}', '[[0.151041200225, 0.544065877074, 0.82533561491], 1.0]'),
    ('{"gates": [["RX", [0.8], [0]], ["CRX", [1.4], [0, 1]]], "target_wire": 1}', '[[0.0, -0.149440145691, 0.87412830171], 0.893216322497]')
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
