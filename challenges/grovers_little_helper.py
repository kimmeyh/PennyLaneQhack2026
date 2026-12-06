# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

import json
import pennylane as qp
import pennylane.numpy as np

dev = qp.device("default.qubit", wires=3)
@qp.set_shots(1)
@qp.qnode(dev)
def circuit(generator,oracle,diffuser):
    """Creates the circuit that implements Grover's algorithm with only one auxiliary qubit.

    Args:
        generator (function): A function that initializes the quantum state to the uniform state.
        oracle (function): A function that applies the oracle and marks the desired states
        diffuser (function): A function containing the operator that amplifies the states marked by the oracle.

    Returns:
        dict: Dictionary with the counts on the two first wires.
    """


    # Put your code here #

    # The idea: with 2 qubits and 2 answers, half the list is marked, and
    # Grover gets stuck. Adding a helper qubit (wire 2) doubles the list to
    # 8 items. If we only mark items where the helper is 1, then just 2 of
    # the 8 items are marked. That is 1/4 of the list, and for 1/4 a single
    # Grover step lands on an answer every time.

    # This makes the even mix over all 3 qubits (the 2 search qubits plus
    # the helper).
    @qp.prod
    def full_generator():
        generator()
        qp.Hadamard(wires=2)

    # Start in the even mix of all 8 items.
    full_generator()

    # Mark the answers, but only when the helper qubit is 1.
    qp.ctrl(oracle, control=2)()

    # Reflect about the 3-qubit even mix, so the helper qubit is included.
    diffuser(full_generator)

    # Read the two search qubits. One shot gives one of the answers.
    return qp.counts(wires=[0, 1])


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:

    #useful functions
    @qp.prod
    def generator():
        # Creates the uniform initial quantum state
        qp.Hadamard(0)
        qp.Hadamard(1)
    def oracle():
        # Creates an oracle that marks two out of the four possible quantum states
        if random==0:
            qp.PauliZ(wires=0)
        elif random==1:
            qp.PauliX(wires=0)
            qp.PauliZ(wires=0)
            qp.PauliX(wires=0)
        elif random==2:
            qp.PauliZ(wires=1)
        else:
            qp.PauliX(wires=1)
            qp.PauliZ(wires=1)
            qp.PauliX(wires=1)
    def diffuser(generator):
        # Creates the diffuser that reflects the state over the initial quantum state |𝜓⟩.
        qp.Reflection(generator())

    # private tests
    for _ in range(1000):
        random=np.random.randint(0,3)
        result=circuit(generator,oracle,diffuser)
        if random==0 and ("01" in result or "00" in result):
            return "Incorrect state"
        if random==1 and ("10" in result or "11" in result):
            return "Incorrect state"
        if random==2 and ("10" in result or "00" in result):
            return "Incorrect state"
        if random>=3 and ("01" in result or "11" in result):
            return "Incorrect state"
    return "Correct state"

def check(solution_output: str, expected_output: str) -> None:

    assert solution_output == "Correct state", "Not the correct quantum state."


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
