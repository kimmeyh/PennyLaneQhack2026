# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 1: My First Quantum Neural Network (100 pts).

STATUS: SOLVED. Both public test cases pass locally.

Challenge statement
===================

One of the primary focuses of PennyLane is quantum machine learning, in which
quantum neural networks play a key role. In this coding challenge, we will
construct the building blocks of a quantum neural network: the encoding block
S(x) and the trainable block A(theta_vec).

    [Figure: images/my_first_qnn/building_blocks.png]
    Top: A(theta) is 3 gates in a row on one wire: RZ(theta_1), then
    RY(theta_2), then RZ(theta_3).
    Bottom: S(x) is one gate: RX(x).

When applied sequentially, they will constitute one layer of the quantum
neural network. In this challenge, your task is to build the following
single-qubit, single-layer quantum model (and perform a measurement at the
end):

    [Figure: images/my_first_qnn/single_layer_model.png]
    One wire: first S(x), then A(theta), then a measurement of <Z>.

NOTE: After measurement, classical optimization is applied to update the
trainable parameters theta_vec and potentially enable the model to learn how
to solve classification or regression problems. However, this goes beyond the
scope of this particular challenge.

Challenge code
--------------
In the code template shown, you must complete the following quantum
functions:

- encoding_circuit: A quantum function that applies the S(x) operator and
  returns nothing. The arguments of this function are:
    x (float): variable that we want to encode in our quantum circuit.

- training_circuit: A quantum function that applies the A(theta_vec) operator
  and returns nothing. The arguments of this function are:
    theta_vec (np.ndarray(float)): An array [theta_1, theta_2, theta_3] of
    angle parameters for the RZ, RY and RZ gates, respectively.

Then, you must complete the main function quantum_neural_network that combines
both encoding_circuit and training_circuit:

- quantum_neural_network: A QNode that applies the functions encoding_circuit
  and the training_circuit and returns the expectation value <sigma_z>. The
  arguments of this function are:
    x (float): Variable that we want to encode in our quantum circuit.
    theta_vec (np.ndarray(float)): An array [theta_1, theta_2, theta_3] of
    angle parameters for the RZ, RY and RZ gates, respectively.

Input
-----
As an input to this problem, you are given the variable x as a float and the
array theta_vec as an np.ndarray(float).

Output
------
The code must output an np.tensor that corresponds to the expectation value of
the circuit quantum_neural_network.

Test cases
----------
The test cases are given as arrays of the form [x, theta_vec]. There are also
some hidden test cases. The check uses a 1e-4 relative error tolerance.

    test_input: [0.4859371, 1.32682562, -1.06015833, -4.41959946]
    expected_output: 0.827549

    test_input: [-0.72318627, -4.91395046, -5.0609724, 0.1125593]
    expected_output: 0.865457

Notes
-----
- The 2 figures were pasted into the chat. They are saved in
  challenges/images/my_first_qnn/.
- The starter line "dev = qp.device("default.qubit", wires=1)  # Define your device
# One qubit is all this model needs. "default.qubit" is PennyLane's exact
# simulator, so it gives the exact expectation value (no random sampling)." is not valid Python. Filling
  it in is part of the task, so the solution replaces only the placeholder
  comment with a device.

Solution summary
----------------
- dev: a 1-qubit default.qubit simulator.
- encoding_circuit: RX(x) on wire 0.
- training_circuit: RZ(theta_1), RY(theta_2), RZ(theta_3) on wire 0.
- quantum_neural_network: encoding, then training, then return <Z>.
"""
import json
import pennylane as qp
import pennylane.numpy as np

dev = qp.device("default.qubit", wires=1)  # Define your device
# One qubit is all this model needs. "default.qubit" is PennyLane's exact
# simulator, so it gives the exact expectation value (no random sampling).


def training_circuit(theta_vec):
    """
    A function implementing the circuit A([theta_1, theta_2, theta_3]) shown in the upper part of the image. It should not return anything.

    Args:
        theta_vec (np.ndarray(float)): An array [theta_1, theta_2, theta_3] of angle
        parameters for the RZ, RY and RZ gates, respectively

    """


    # Put your code here #

    # A(theta) is 3 rotations in a row on the one qubit (top of the figure):
    #   RZ(theta_1) turns the qubit around the Z axis,
    #   RY(theta_2) turns it around the Y axis,
    #   RZ(theta_3) turns it around the Z axis again.
    # Any single-qubit gate can be built from a Z-Y-Z turn like this, so these
    # 3 angles let the model learn any rotation it needs.
    # The order matters: the first gate listed is the first gate applied.
    qp.RZ(theta_vec[0], wires=0)
    qp.RY(theta_vec[1], wires=0)
    qp.RZ(theta_vec[2], wires=0)


def encoding_circuit(x):
    """
    A function implementing the circuit S(x) shown in the lower part of the image. It should not return anything.

    Args:
        x (float): A variable to be encoded as an angle parameter for the RX gate

    """


    # Put your code here #

    # S(x) "encodes" the data: it turns the number x into a quantum state.
    # It does this with one RX gate, using x as the turning angle around the
    # X axis (bottom of the figure).
    qp.RX(x, wires=0)


@qp.qnode(dev)
def quantum_neural_network(x, theta_vec):
    """
    A QNode implementing the circuits S(x) and A([theta_1, theta_2, theta_3]) subsequently and returning the
    expectation value of the Pauli Z observable

    Args:
        x (float): A variable to be encoded as an angle parameter for the RX gate
        theta_vec (np.ndarray(float)): A list [theta_1, theta_2, theta_3] of angle parameters for the RZ, RY and RZ gates, respectively

    Returns:
        (np.tensor): The expectation value of the Pauli Z observable
    """


    # Put your code here #

    # One layer of the model, in the order shown in the figure:
    # first load the data with S(x), then apply the trainable part A(theta).
    encoding_circuit(x)
    training_circuit(theta_vec)

    # Return the expectation value

    # <Z> is the average result of measuring Z: +1 for |0> and -1 for |1>.
    # So the answer is a number between -1 and 1.
    return qp.expval(qp.PauliZ(0))


# These functions are responsible for testing the solution
def run(test_case_input: str) -> str:
    ins = json.loads(test_case_input)
    output = quantum_neural_network(ins[0],ins[1:])

    return str(output)


def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)
    assert np.isclose(solution_output, expected_output, rtol=1e-4)


# These are the public test cases
test_cases = [
    ('[0.4859371, 1.32682562, -1.06015833, -4.41959946]', '0.827549'),
    ('[-0.72318627, -4.91395046, -5.0609724, 0.1125593]', '0.865457')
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
