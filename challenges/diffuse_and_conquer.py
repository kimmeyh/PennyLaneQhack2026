# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

import json
import pennylane as qp
import pennylane.numpy as np

# DO NOT CHANGE THESE VARIABLES LATER IN THE CODE

phi = np.array([0.03, 0.04, 0.07, 0.09])
source = np.array([1., 2., 1., 0.5])
dt = 0.01
h = 0.2


# These 42 angles make QSVT apply an odd polynomial P(x) of degree 41.
# P(x) is close to C/x for every x from 0.1 to 1, and |P(x)| < 1 everywhere.
# They were made by challenges/diffuse_and_conquer_angles.py.
phi_qsvt = [
    -4.717624679619126, 1.5784658656870834, 1.5597978977416924, 1.5859522042463459,
    1.5506312367637578, 1.5968568428587089, 1.5379421360597596, 1.6113296623782023,
    1.521761352074094, 1.6290375882436798, 1.5028459589210788, 1.6486684000508884,
    1.483191005411628, 1.6674544696723206, 1.4663392368865136, 1.681216194831773,
    1.4567652621921647, 1.6856717675078448, 1.4579120001857508, 1.6787631620029875,
    1.470106462524016, 1.4701064625240143, 1.6787631620029881, 1.4579120001857504,
    1.685671767507845, 1.4567652621921643, 1.6812161948317759, 1.4663392368865122,
    1.6674544696723221, 1.483191005411627, 1.6486684000508893, 1.502845958921078,
    1.62903758824368, 1.5217613520740936, 1.6113296623782023, 1.53794213605976,
    1.5968568428587087, 1.550631236763758, 1.5859522042463456, 1.5597978977416924,
    1.578465865687082, -0.005235699234436342,
]
C = 0.09623277748347164

# b does not depend on nu or k, so we can build it once here.
b = phi + dt * source

# Feel free to write any helper functions here

# Wire 0: helper qubit that removes the unwanted imaginary part (see below).
# Wire 1: the block-encoding ancilla for QSVT.
# Wires 2 and 3: the 4 concentration values (2 qubits hold 4 numbers).
CONTROL = 0
ENCODING_WIRES = [1, 2, 3]
DATA_WIRES = [2, 3]


def build_matrix(nu, k):
    """Builds the backward Euler matrix A = (1 + k dt) I - nu dt D2."""
    D2 = (np.diag([-2.0] * 4) + np.diag([1.0] * 3, 1) + np.diag([1.0] * 3, -1)) / h**2
    return (1 + k * dt) * np.eye(4) - nu * dt * D2


def qsvt_op(A_scaled, angles):
    """Returns a QSVT operator that applies the polynomial to A_scaled."""
    block = qp.BlockEncode(A_scaled, wires=ENCODING_WIRES)
    # Each PCPhase turns the phase of the top-left 4x4 block (dim=4).
    projectors = [qp.PCPhase(angle, dim=4, wires=ENCODING_WIRES) for angle in angles]
    return qp.QSVT(block, projectors)


device = qp.device("default.qubit", wires=4)


@qp.qnode(device)
def qsvt_diffusion(nu, k):

    """
    Implements QSVT to find the concentration phi after one time step

    Args:
    - nu (float): The diffusion coefficient
    - k (float): The reaction rate

    Returns:
    - (np.array): The concentation vector on the next time step.
    """


    # Write your QSVT code for matrix inversion here

    A = build_matrix(nu, k)

    # A block encoding only works for a matrix with size at most 1.
    # Divide A by a bit more than its largest eigenvalue. Then all its
    # eigenvalues land between about 0.104 and 0.99, which is where P(x) ~ C/x.
    # (For nu >= 0 and k >= 0, the largest eigenvalue of A is never more
    # than 9.47 times the smallest one, so 1 / (1.01 * 9.47) = 0.104.)
    alpha = 1.01 * np.max(np.linalg.eigvalsh(A))
    A_scaled = A / alpha

    # Load b (made length 1) onto the data qubits.
    qp.StatePrep(b / np.linalg.norm(b), wires=DATA_WIRES)

    # PennyLane's QSVT gives P(A) + i Q(A): the part we want, plus an
    # imaginary part we do not want. Running it with the angles flipped in
    # sign gives P(A) - i Q(A). Averaging the two cancels the imaginary part.
    # The Hadamard, the two controlled QSVTs and the second Hadamard do this
    # averaging when wire 0 is measured as 0.
    qp.Hadamard(wires=CONTROL)
    qp.ctrl(qsvt_op(A_scaled, phi_qsvt), control=CONTROL, control_values=0)
    qp.ctrl(qsvt_op(A_scaled, [-angle for angle in phi_qsvt]), control=CONTROL)
    qp.Hadamard(wires=CONTROL)

    # Return the state
    # The first 4 entries (wires 0 and 1 both 0) hold P(A_scaled) b / |b|,
    # which is close to C * alpha * A^-1 b / |b|: the new concentration,
    # times a number. The grader removes that number by normalizing.
    return qp.state()


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    ins = json.loads(test_case_input)
    out_state = qsvt_diffusion(*ins)[:4]
    rescaled_out= out_state * np.linalg.norm(b) / C
    output = rescaled_out/ np.linalg.norm(rescaled_out)

    return str(np.real(output).tolist())

def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)
    fidelity = np.dot(solution_output, expected_output)
    assert fidelity >=0.99, "Your circuit doesn't look quite right "


# These are the public test cases
test_cases = [
    ('[0.2,0.5]', '[0.27959746, 0.42869397, 0.56892447, 0.64371709]'),
    ('[1.0, 1.2]', '[0.28550356, 0.4595721 , 0.59350887, 0.59584262]')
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
