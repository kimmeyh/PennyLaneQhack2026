# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

import json
import pennylane as qp
import pennylane.numpy as np

# Define the Pauli words

# Each word is "remove a particle from mode i, then add one back" (a_i a_i^dagger).
# The key (position, mode) gives the order in the product and the mode it acts on.
# "-" means remove a particle (a). "+" means add a particle (a^dagger).
w0 = qp.FermiWord({(0, 0): "-", (1, 0): "+"})
w1 = qp.FermiWord({(0, 1): "-", (1, 1): "+"})
w2 = qp.FermiWord({(0, 2): "-", (1, 2): "+"})


def build_hamiltonian(coeffs):
    """
   Build the Hamiltonian with the input coefficients.
    Args:
        coeffs (list(float)): A list of coefficients that will multiply the Pauli words to form the Pauli sentence that will be used to build the Hamiltonian.
    Returns:
        An operator that corresponds with the desired Hamiltonian.
    """


    # Write the Hamiltonian

    # Add the three words together, each one times its coefficient.
    fermi_sentence = coeffs[0] * w0 + coeffs[1] * w1 + coeffs[2] * w2

    # Turn the fermion operators into qubit operators (Pauli words).
    qubit_op = qp.jordan_wigner(fermi_sentence)

    # Jordan-Wigner gives complex coefficients with zero imaginary parts.
    # Keep only the real parts so the Hamiltonian has real coefficients.
    pauli_coeffs, pauli_ops = qubit_op.terms()
    return qp.dot(np.real(np.array(pauli_coeffs)), pauli_ops)


dev = qp.device("default.qubit", wires=6)
@qp.qnode(dev)
def vqe_circuit(params,coeffs):
    """
    The quantum circuit of the VQE
    Args:
        params(np.array): An array with the trainable parameters of the Variational Quantum Eigensolver circuit.
        coeffs (list(float)): A list of coefficients that will multiply the Pauli words to form the Pauli sentence that will be used to build the Hamiltonian.
    Returns:
        (np.tensor): A numpy tensor of 1 element corresponding to the expectation value of the cost Hamiltonian.
    """


    # Put your code here #

    # The Hamiltonian only looks at qubits 0, 1 and 2, one qubit at a time.
    # So one RY turn per qubit is enough. Each turn sets how "full" or
    # "empty" that mode is, and the optimizer picks the best setting.
    for wire in range(3):
        qp.RY(params[wire], wires=wire)

    # The cost is the energy: the average value of the Hamiltonian.
    return qp.expval(build_hamiltonian(coeffs))


def optimization(coeffs):
    """
    A function to optimize the parameters of the VQE circuit.
    Args:
        coeffs (list(float)): A list of coefficients that will multiply the Pauli words to form the Pauli sentence that will be used to build the Hamiltonian.
    Returns:
        (np.tensor): A numpy tensor of 1 element corresponding to the minimum eigenvalue of the Hamiltonian, i.e., the expectation value of the cost Hamiltonian
        with the parameters optimized.
    """


    # Put your code here

    # Start from random angles. A random start avoids angles where the
    # slope is exactly zero, which would leave the optimizer stuck.
    params = np.random.uniform(0, 2 * np.pi, 3, requires_grad=True)

    # Adam takes steps of about the same size no matter how big the
    # coefficients are, so it works well for small and large inputs.
    opt = qp.AdamOptimizer(stepsize=0.1)

    # Each step moves the angles a little downhill to lower the energy.
    for _ in range(200):
        params = opt.step(lambda p: vqe_circuit(p, coeffs), params)


    return vqe_circuit(params,coeffs)


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    coeffs = json.loads(test_case_input)
    np.random.seed(40)
    output = optimization(coeffs)
    return str(output)
def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)
    assert abs(solution_output - expected_output)< 0.1


# These are the public test cases
test_cases = [
    ('[-2,2,5]', '-2'),
    ('[7,6,-6]', '-6')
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
