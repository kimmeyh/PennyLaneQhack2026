# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

import json
import pennylane as qp
import pennylane.numpy as np

# Write any helper functions you need here

def class_probability(points, s):
    """Runs the circuit for one class and returns p_r(s).

    Args:
        points (np.array): The binary strings that belong to one class.
        s (np.array): The candidate symmetry.

    Returns:
        (float): The chance of measuring the ancilla in |0>.
    """
    n = len(s)
    ancilla = n

    # Build the state |X_r>: an equal mix of every string in this class.
    # Each string, read as a binary number, picks one slot in the state.
    state = np.zeros(2**n)
    for x in points:
        index = int("".join(str(int(bit)) for bit in x), 2)
        state[index] = 1
    state = state / np.sqrt(len(points))

    dev = qp.device("default.qubit", wires=n + 1)

    @qp.qnode(dev)
    def circuit():
        # Load the class strings onto the data qubits.
        qp.StatePrep(state, wires=range(n))

        # Put a Hadamard on every data qubit.
        for j in range(n):
            qp.Hadamard(wires=j)

        # For each position where s has a 1, copy that qubit onto the ancilla.
        # The ancilla then holds the parity y . s (0 if even, 1 if odd).
        for j in range(n):
            if s[j] == 1:
                qp.CNOT(wires=[j, ancilla])

        return qp.probs(wires=ancilla)

    # The first entry is the chance that the ancilla reads 0.
    return float(circuit()[0])


def symmetry_score(data, labels, s):
    """This function returns the data's symmetry score for a given symmetry s

    Args:
        data (np.array): An array containing binary arrays, which represent the data points
        labels (np.array(int)): The label for each data point. There may be more than two labels.
        s (np.array): A binary array representing the candidate symmetry.

    Returns:
        (float): The symmetry score, as described in the challenge statement.
    """


    # Put your code here #

    total = len(data)
    score = 0.0

    # Handle one class at a time.
    for r in np.unique(labels):
        # Collect the strings that have label r.
        points = data[labels == r]

        # Weight each class by its share of the data, |X_r| / N.
        score += len(points) / total * class_probability(points, s)

    # Return the symmetry score
    return float(score)


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    data, labels, s = json.loads(test_case_input)[0], json.loads(test_case_input)[1], json.loads(test_case_input)[2]
    data = np.array(data)
    labels = np.array(labels)
    s = np.array(s)
    out = symmetry_score(data, labels, s)
    return str(out)


def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)

    assert np.isclose(solution_output, expected_output, rtol=1e-3)


# These are the public test cases
test_cases = [
    ('[[[0, 0, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1], [1, 0, 1]], [0, 0, 1, 1, 2], [1,1,0]]', '0.9'),
    ('[[[0, 0, 0], [1, 1, 0], [0, 0, 1]], [0, 0, 0], [1,1,0]]', '0.833333333333333')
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
