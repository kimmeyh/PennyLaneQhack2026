# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 2, Problem 4: A Relay of Phases (200 pts).

STATUS: SOLVED. Both public test cases pass locally. On 25 random patterns,
optimize_iqp found the same minimum as a separate brute-force search.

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

def z_word(observable):
    """Turns a 0/1 list like [1, 0, 1, 0] into the operator Z0 Z2.

    Each 1 in the list means "put a Z on this wire". Each 0 means "leave this
    wire alone". The Z's are multiplied together into one observable.

    Args:
        observable (list[int]): one 0 or 1 per wire.

    Returns:
        Operator: the product of Z on every wire marked with a 1.
    """
    # Collect the wires that have a 1. Example: [1, 1, 0, 1] -> [0, 1, 3].
    wires = [wire for wire, bit in enumerate(observable) if bit == 1]

    # Special case: all zeros means "no Z anywhere", which is the identity.
    # The identity always has the value 1, whatever the state is.
    if not wires:
        return qp.Identity(wires=0)

    # Multiply the Z's together. Example: [0, 1, 3] -> Z0 Z1 Z3.
    return qp.prod(*[qp.PauliZ(wires=wire) for wire in wires])


def iqp_cost(weights, pattern, observable):
    """The cost to minimize: the circuit's expectation value C(theta).

    This is a thin wrapper so the optimizer sees a function of the weights
    only. It also makes the meaning clear: lower is better.
    """
    return iqp_circuit(weights, pattern, observable)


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

    # The qubits start in |0000>, so there is no state preparation step.
    #
    # The pattern is a list of groups. Group i uses the angle weights[i].
    # Each group is a list of wire sets, and each wire set S gets the gate
    #     exp(-i * weights[i] / 2 * X_S),
    # where X_S puts an X on every wire in S. Example with the test pattern:
    #     group 0: [[0], [1]]  -> X0 and X1, both turned by weights[0]
    #     group 1: [[1, 2]]    -> X1 X2, turned by weights[1]
    #
    # qp.PauliRot(angle, "XX", wires=[1, 2]) is exactly
    # exp(-i * angle / 2 * X1 X2), so it builds each gate in one line.
    # The Pauli string needs one "X" per wire in the set.
    #
    # All these gates use only X's, so they commute: their order does not
    # change the result. We still apply them in pattern order to keep the
    # circuit easy to read. We do NOT use qp.IQP, which the rules forbid.
    for group_index, group in enumerate(pattern):
        angle = weights[group_index]
        for wire_set in group:
            qp.PauliRot(angle, "X" * len(wire_set), wires=wire_set)

    # Return the expectation value

    # Measure the average value of the Z word, for example Z0 Z2 for
    # [1, 0, 1, 0]. The helper z_word (at the top of the file) builds it.
    # The result is a number between -1 and 1.
    return qp.expval(z_word(observable))


def optimize_iqp(pattern, observable):

    """This function finds the weights that optimize the IQP circuit built above
    Args:
        pattern (float): The pattern of the rotation groups as per challenge description.
        observable (np.array(int)): The array describing the observable as per challenge description

    Returns:
        (numpy.array): The expectation value of the observable for the prepared IQP state.
    """


    # Initialize the weights

    # There is one weight per group in the pattern.
    n_params = len(pattern)

    # A cost landscape can have flat spots and dips that are not the lowest
    # point. If we start in a bad place, gradient descent can get stuck.
    # To be safe, we try several random starting points ("restarts") and
    # keep the best result.
    #
    # A fixed seed makes the random starts the same on every run, so the
    # answer does not change from one run to the next.
    rng = np.random.default_rng(seed=0)
    n_restarts = 10
    n_steps = 200

    best_weights = None
    best_cost = np.inf

    # Build an optimizer

    # Adam is a version of gradient descent. It changes its step size for
    # each weight on its own, which helps it move fast at first and settle
    # down near the bottom.
    opt = qp.AdamOptimizer(stepsize=0.1)

    for _ in range(n_restarts):
        # Random starting angles between 0 and 2*pi. requires_grad=True tells
        # PennyLane that these are the numbers to train.
        weights = np.array(rng.uniform(0, 2 * np.pi, n_params), requires_grad=True)

        # Each step moves the weights a little "downhill" to lower the cost.
        # The lambda fixes pattern and observable, so the optimizer only
        # changes the weights.
        for _ in range(n_steps):
            weights = opt.step(lambda w: iqp_cost(w, pattern, observable), weights)

        # Keep these weights if they give the lowest cost so far.
        cost = iqp_cost(weights, pattern, observable)
        if cost < best_cost:
            best_cost = cost
            best_weights = weights

        # The smallest possible value of a Z word is -1. If we are already
        # there, more restarts cannot do better, so stop early.
        if best_cost < -1 + 1e-6:
            break

    # Return the optimizing weights

    return best_weights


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
