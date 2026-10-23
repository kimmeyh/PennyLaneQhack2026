"""QHack 2026, Group 3, Problem 7: Implementing POVMs (400 pts).

STATUS: DRAFT. Not solved yet. The starter code below is unchanged.

Challenge statement
===================

In introductory courses on quantum theory, we quickly get acquainted with the
concept of a projective measurement. To get on the same page, let's quickly
review the topic.

When we measure an observable B acting on a quantum system S, the possible
outcomes are its eigenstates {|b_0>, |b_1>, ..., |b_N>}, which form an
orthonormal basis of the Hilbert space that represents S. Bohr's rule
postulates that the probability of observing the eigenstate |b_i> when the
quantum system is in the state |psi> is

    p(i) = |<b_i|psi>|^2.

Alternatively, defining P_i = |b_i><b_i|, we can express

    p(i) = <psi| P_i |psi>.

Note that the operators P_i are orthogonal projections, that is, they are
Hermitian operators that satisfy

    P_i^2 = P_i,
    P_i P_j = 0 when i != j,
    sum_{i=0}^{N} P_i = I.

We can model this type of measurement on S by specifying the set {P_i} of
projectors. This set is known as a projection-valued measure.

In more advanced courses in quantum theory, we learn that there are more
general measurements we can perform, some of which can be modelled through a
positive operator-valued measure, or POVM for short. Generalizing the above,
the measurement is specified via a set {E_i}_{i=0}^{N} of positive hermitian
operators such that

    sum_{i=0}^{N} E_i = I.

The probabilities associated to the i-th measurement outcome are given by

    p(i) = <psi| E_i |psi>.

In this challenge, we will construct a protocol that implements the
measurement given by the POVM

    E_0 = alpha |1><1|,
    E_1 = beta |-><-|,
    E_2 = I - E_0 - E_1,

on one qubit. Here, alpha and beta are real numbers between 0 and 1.

The protocol consists of coupling the qubit to an auxiliary qubit, evolving
the two-qubit joint system, and finally measuring the joint system in the
computational basis, as shown in the figure below.

    [Figure: images/implementing_povms/povm_protocol.png]
    Two wires. The top wire starts in |0> (the auxiliary qubit). The bottom
    wire starts in |psi> (the system qubit). One two-qubit unitary U acts on
    both wires, and then both wires are measured.

Denoting the probability of measuring the basis state |i>|j> by p_ij and the
initial state of the qubit by |psi>, the circuit should be such that

    p_00         = <psi| E_0 |psi>,
    p_01         = <psi| E_1 |psi>,
    p_10 + p_11  = <psi| E_2 |psi>.

Can you find the unitary that accomplishes this?

Challenge code
--------------
In the code template shown, you must complete the circuit implement_POVM,
which applies the unitary that implements the alpha and beta-dependent POVM.
In implement_POVM, wire 0 must be the auxiliary qubit and wire 1 must be the
system qubit.

You are also given some space to code any helper functions you may need.

Input
-----
As input to this problem, you are given:

- alpha (float): Coefficient between 0 and 1 associated with the POVM
  element E_0.
- beta (float): Coefficient between 0 and 1 associated with the POVM
  element E_1.

Output
------
Your circuit will be fed into a quantum device that measures the
probabilities in the computational basis. This is done through the function
povm_circuit, which is given for you in the challenge code. Then, it will be
run with ten random quantum states in order to verify that the output
probabilities match the POVM probabilities. If they all match, the output
will be "Correct circuit". The relative error tolerance in the probabilities
is 1e-4.

Test cases
----------
There are additional hidden test cases.

    test_input: 0.25, 0.25
    expected_output: "Correct circuit"

    test_input: 0.2, 0.4
    expected_output: "Correct circuit"

Notes
-----
- The figure was pasted into the chat. It is saved in
  challenges/images/implementing_povms/.
- The first paste of the code had the web editor's line numbers mixed in.
  The second, clean paste is the one used below.
- The statement says the tolerance is 1e-4, but run() calls np.allclose with
  its defaults (rtol=1e-5, atol=1e-8). So the real check is tighter than the
  statement says.
- run() draws the 10 test states with np.random and no seed, so each run uses
  different states. The states also have only real, non-negative entries.
- The povm_circuit docstring says the state goes "in the first wire", but the
  vector [s0, s1, 0, 0] puts wire 0 in |0> and the state on wire 1. This
  matches "wire 0 is auxiliary, wire 1 is the system".
"""
import json
import pennylane as qp
import pennylane.numpy as np

# Write any helper functions you need here


def implement_POVM(alpha,beta):
    """Quantum function that implements the protocol for the POVM

    args:
    - alpha (float): coefficient between 0 and 1 associated with the E_0 element
    - beta (float): coefficient between 0 and 1 associated with the E_1 element

    returns:
    - This function is a quantum function (a list of gates to be applied) and must not return anything
    """


    # Your gates here

    # No need to return anything. We will check whether your circuit returns the correct probabilities


dev = qp.device("default.qubit", wires = [0,1])

@qp.qnode(dev)
def povm_circuit(values, state):
    """
    This circuit will apply your POVM to some initial state in the first wire and will be used to
    verify that we obtain the right probabilities

    args:
    - values: An array [alpha, beta], containing the coefficients that define the POVM
    - state: A (not normalized) vector specifying the initial joint state for the circuit

    returns:
    - np.array: The probabilities on both wires to verify that your unitary gives the right output.

    """

    vec = np.array([state[0],state[1],0,0])
    vec = vec/np.linalg.norm(vec)

    qp.StatePrep(vec, wires = [0,1])

    implement_POVM(*values)

    return qp.probs(wires = [0,1])


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:

    ins = json.loads(test_case_input)
    alpha = ins[0]
    beta = ins[1]
    def e0_probs(alpha, vec):

        vec = vec/np.linalg.norm(vec)
        e0 = np.kron([0,1],[[0],[1]])
        return alpha * (vec@e0@vec)

    def e1_probs(beta, vec):

        vec = vec/np.linalg.norm(vec)
        e1 = 1/2 * np.kron([1,-1],[[1],[-1]])
        return beta * (vec@e1@vec)

    for i in range(10):
        v = np.random.rand(1,2)[0]
        v = v/np.linalg.norm(v)
        if not np.allclose(povm_circuit(ins,v)[:2], [e0_probs(alpha,v), e1_probs(beta,v)]):
            return "Incorrect circuit"

    return "Correct circuit"

def check(solution_output: str, expected_output: str) -> None:
    solution_output = solution_output
    expected_output = expected_output

    assert solution_output == expected_output, "Not the correct POVM implementation."


# These are the public test cases
test_cases = [
    ('[0.25,0.25]', 'Correct circuit'),
    ('[0.2,0.4]', 'Correct circuit')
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
