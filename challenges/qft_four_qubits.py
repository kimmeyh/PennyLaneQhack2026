# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

import json
import pennylane as qp
import pennylane.numpy as np

def qft_four_qubits():

    """
    Implements the four-qubit QFT circuit from elementary gates
    """


    # Put your code here #

    n = 4

    # Work on one qubit at a time, from wire 0 to wire 3.
    for target in range(n):
        # The Hadamard spreads this qubit evenly between 0 and 1.
        qp.Hadamard(wires=target)

        # Each later qubit adds a small turn (a phase) to this qubit.
        # The next qubit adds a turn of pi/2, the one after that adds pi/4,
        # then pi/8. Qubits farther away add smaller turns.
        for control in range(target + 1, n):
            angle = np.pi / 2 ** (control - target)
            qp.ControlledPhaseShift(angle, wires=[control, target])

    # The steps above leave the qubits in reverse order.
    # These swaps put them back in the right order: 0 with 3, and 1 with 2.
    for i in range(n // 2):
        qp.SWAP(wires=[i, n - 1 - i])

    # Do not return anything. The grader will assign a QNode.


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:

    return "No output"

def check(solution_output: str, expected_output: str) -> None:

    dev = qp.device("default.qubit", wires = 4)
    wires = 4
    @qp.qnode(dev)
    def user_qft():
        qft_four_qubits()
        return qp.state()

    @qp.qnode(dev)
    def circuit_qft():
        qp.QFT(wires=range(wires))
        return qp.state()

    user_matrix = qp.matrix(user_qft)()
    pl_matrix = qp.matrix(circuit_qft)()

    names = list(qp.specs(user_qft)()['resources'].gate_types.keys())

    assert names.count('QFT') == 0, "You are not allowed to use PennyLane's built in QFT template"

    assert np.allclose(user_matrix, pl_matrix, atol = 1e-3), "Your code does not yield the correct probabilities"


# These are the public test cases
test_cases = [
    ('No input', 'No output')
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
