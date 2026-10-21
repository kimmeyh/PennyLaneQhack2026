"""QHack 2026, Group 2, Problem 4: A Relay of Phases (200 pts).

STATUS: DRAFT. Not solved yet. The code below is the starter code as given.

Challenge statement
===================

Instantaneous Quantum Polynomial-time (IQP) circuits are a family of quantum
circuits built from mutually commuting gates. Despite their relatively simple
structure, IQP circuits are believed to be difficult to simulate classically in
general and provide an interesting setting for studying quantum optimization.

In this challenge, you will construct and optimize an IQP circuit from scratch.

An IQP circuit's operator representation can be written as

    U(theta) = prod_j exp( -i theta_j / 2 * X_{S_j} ),

where

    X_{S_j} = prod_{k in S_j} X_k

is a tensor product of Pauli-X operators acting on a subset S_j of the qubits.

For example, the pattern

    pattern = [
        [[0], [1]],
        [[1, 2]],
        [[0, 2], [1, 3]]
    ]

defines three parameters. The first parameter is shared by rotations generated
by X0 and X1, the second by X1 X2, and the third by X0 X2 and X1 X3. Thus,

    U(theta) = e^{-i theta_0 X0 / 2} e^{-i theta_0 X1 / 2}
               e^{-i theta_1 X1 X2 / 2}
               e^{-i theta_2 X0 X2 / 2} e^{-i theta_2 X1 X3 / 2}.

Because all of the generators contain only Pauli-X operators, these rotations
commute.

The measurement at the end of the circuit is specified by a collection of
Pauli-Z observables. Each observable is represented by a binary vector

    a = (a_0, ..., a_{n-1}),

corresponding to

    Z^a = prod_{k=0}^{n-1} Z_k^{a_k}.

For example,

    observable = [1, 0, 1, 0]

represents the observable Z0 Z2, and

    observable = [1, 1, 0, 1]

represents the observable Z0 Z1 Z3.

Your goal is to build a circuit given a pattern and observable and find the IQP
parameters theta that minimize the total expectation value

    C(theta) = sum_{a in A} <0| U^dagger(theta) Z^a U(theta) |0>.

Challenge Code
--------------
Construct the IQP circuit given a pattern of rotation gates, the respective
weights (i.e. parameters), and an observable. Your iqp_circuit must be a QNode
that takes in the following:

- weights (np.array(float)): The weights or parameters of the circuit, as
  described above.
- pattern (np.array): The pattern of the rotations as described above. The
  i-th element of weights is the rotation parameters for the gates encoded in
  the i-th element of pattern.
- observable (np.array(int)): The array describing the observable, as
  described above.

The QNode iqp_circuit should return the expectation value of the given
observable. The number of parameters is determined by the length of pattern,
while the number of qubits will be fixed to be equal to four (n_qubits = 4).

Construct the iqp_circuit using PennyLane operations. You should not use
qp.IQP. Additionally, remember that the challenge system does not allow the
import of any additional libraries than the ones given.

Having built the circuit, and starting from an initial set of parameters, use
your circuit as a cost function to build a function optimize_iqp, which finds
the weights that minimize C(theta), and return these optimized parameters.
This function takes in the pattern and observable and returns an np.array of
optimized weights.

For example,

    pattern = [
        [[0], [1]],
        [[1, 2]],
        [[0, 2], [1, 3]]
    ]

    observables = [0, 1, 0,1]

    params = optimize_iqp(pattern, observables)

should return parameters that prepare an IQP state that minimizes <Z0 Z2>.

(Note: this example looks inconsistent as given. [0, 1, 0, 1] means Z1 Z3,
and Z0 Z2 would be [1, 0, 1, 0].)

Input
-----
As input to this problem, you are given the pattern of rotations and the
observable, in the format described above.

Output
------
Your code will output a np.array(float) corresponding to the optimized
parameters. These will be processed by the grader as described below.

Test cases
----------
There are also hidden test cases.

For the grader, the test_input is an array [pattern, observable]. The
expected_output has two components:

1. An intermediate output to check your circuit. It is the expectation value
   of the circuit for some given set of weights.
2. The minimum of the cost function, which is expected to be -1 in most cases.
   Your computed optimized weights (i.e. your final output) will be put into
   the circuit to check that they minimize the cost function.

    test_input:
    pattern: [[[0], [1]], [[1, 2]], [[0, 2], [1, 3]], [[0, 1, 2, 3]]]
    observable: [1, 0, 1, 0]
    expected_output: [0.7306816499355087, -1]

    test_input:
    pattern: [[[0], [2]], [[1, 2, 3]], [[0, 1], [2, 3]], [[0, 1, 2]]]
    observable: [1, 1, 0, 1]
    expected_output: [0.9362933635841989, -1]

The check uses a 1e-3 absolute tolerance for the expectation value and a 2e-2
absolute tolerance for the minimum.
"""
import json
import pennylane as qp
import pennylane.numpy as np

# Write any helper functions you need here


n_qubits = 4

dev = qp.device('default.qubit', wires = n_qubits)

@qp.qnode(dev)
def iqp_circuit(weights, pattern, observable):

    """This quantum circuit implements the IQP circuit with the given weight, pattern, and observable
    Args:
        weights (np.array(float)): The parameters of the IQP circuit.
        pattern (float): The pattern of the rotation groups as per challenge description.
        observable (np.array(int)): The array describing the observable as per challenge description

    Returns:
        (numpy.array): The expectation value of the observable for the prepared IQP state.
    """



    # Put your code here #
    # Return the expectation value


def optimize_iqp(pattern, observable):

    """This function finds the weights that optimize the IQP circuit built above
    Args:
        pattern (float): The pattern of the rotation groups as per challenge description.
        observable (np.array(int)): The array describing the observable as per challenge description

    Returns:
        (numpy.array): The expectation value of the observable for the prepared IQP state.
    """


    # Initialize the weights

    # Build an optimizer

    # Return the optimizing weights


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:

    test_pattern = json.loads(test_case_input)[0]
    test_observable = json.loads(test_case_input)[1]
    params = optimize_iqp(test_pattern, test_observable)
    cost = iqp_circuit(params, test_pattern, test_observable)
    weights = [0.3, -0.7, 0.2, 1.1]
    expval = iqp_circuit(weights, test_pattern, test_observable)
    out = [float(expval), float(cost)]
    return str(out)


def check(solution_output: str, expected_output: str) -> None:
    solution_expval = json.loads(solution_output)[0]
    expected_expval= json.loads(expected_output)[0]
    solution_min = json.loads(solution_output)[1]
    expected_min= json.loads(expected_output)[1]

    params = [0.3, -0.7, 0.2, 1.1]
    test_pattern = [[[0], [1]], [[1, 2]], [[0, 2], [1, 3]], [[0, 1, 2, 3]]]
    test_observable = [1, 0, 1, 0]
    names = list(qp.specs(iqp_circuit)(params, test_pattern, test_observable)['resources'].gate_types.keys())
    assert names.count('IQP') == 0, "You are not allowed to use PennyLane's built in IQP template"

    assert np.allclose(
        solution_expval, expected_expval, atol=1e-3
    ), "Your circuit doesn't look quite right "

    assert np.allclose(
        solution_min, expected_min, atol=2e-2
    ), "Your parameters don't look quite right "


# These are the public test cases
test_cases = [
    ('[[[[0], [1]], [[1, 2]], [[0, 2], [1, 3]], [[0, 1, 2, 3]]], [1, 0, 1, 0]]', '[0.7306816499355087, -1]'),
    ('[[[[0], [2]], [[1, 2, 3]], [[0, 1], [2, 3]], [[0, 1, 2]]], [1, 1, 0 ,1]]', '[0.9362933635841989, -1]')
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
