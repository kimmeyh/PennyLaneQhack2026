# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 9: Pulse Optimization (400 pts).

STATUS: SOLVED. Both public test cases pass locally.

Challenge statement
===================

Pulse programming is used as a method of controlling quantum operations in
quantum systems. Essentially, a time-dependent electromagnetic field is
applied to the quantum degrees of freedom, the state of whom are governed by
time-dependent Schrodinger equation:

    d/dt |psi> = -i H(t) |psi>,

where H is the Hamiltonian that describes the system interacting with its
environment.

In this challenge, we're going to give you a Hamiltonian with tunable
parameters (akin to tuning the electromagnetic field) and ask you to turn the
knobs, let a quantum state evolve for some time, and generate a desired
output state. You'll want to have the documentation for qp.pulse handy if
you're not familiar with it already!

Ok, so here's the deal. You're in the lab with a one-qubit
pulse-programmable quantum computer. The Hamiltonian governing your system is
this:

    H(t) = p_0 t X + p_1 t^2 Y + p_2 t^3 Z,

where t = 2 (this is hard-coded) and p_i are tunable parameters. Your job is
to evolve the |0> state for the given time and obtain a given target state,
|psi>:

    exp(-i H(t) t) |0> = |psi>.

To do this, you have to turn some knobs and figure out what the optimal
values of p_i are by maximizing the fidelity between |psi> and
exp(-i H(t) t)|0> (or, equivalently, minimizing the negative of the fidelity)
with respect to the parameters p_i:

    F = |<psi| exp(-i H(t) t) |0>|^2.

The maximum value of F is 1.

Challenge code
--------------
In the code below you must complete the following functions:

- hamiltonian: this function creates the time-dependent Hamiltonian provided
  in the description above. Create it similarly to what's outlined in the
  qp.pulse documentation.
- circuit: this is a QNode that will only have one operation: an instance of
  qp.evolve that requires the Hamiltonian from the hamiltonian function. This
  QNode returns qp.state().
- cost: this function takes the output of circuit and target_state and
  calculates the fidelity. Check out the qp.math.fidelity_statevector
  function in PennyLane's documentation.

Input
-----
As input to this challenge, you are given the target state (list(float))
that circuit must produce.

Output
------
Your code will output the parameters p_i (list(float)) such that
exp(-i H(t) t)|0> = |psi>.

Test cases
----------
There are additional hidden test cases. Your circuit QNode must only contain
1 operation (an instance of qp.evolve). The check uses a 1e-4 relative error
tolerance.

    test_input: [0.11775969, 0.99304212]
    expected_output: [0.0, 0.062368193925808904, 0.0]

    test_input: [0.7071067812, 0.7071067812]
    sample_output: [0.0, 0.26666667860250887, 0.0]

Notes
-----
- IMPORTANT, starter code: in optimal_parameters, the lines
  "params = [param.tolist() ...]" and "return params" are indented inside
  the "for i in range(20)" loop. So the function returns after the first
  gradient step, not after 20 steps. This code is outside the "Put your code
  here" sections, so it is left alone.
- CONFIRMED: the expected outputs are exactly this one-step answer. For small
  angles, one step from p = 0 with gamma = 0.1 gives
      p1 = 0.1 * (16/3) * psi0 * psi1,   p0 = p2 = 0.
  For [0.7071, 0.7071] this is 0.26667, and for [0.1178, 0.9930] it is
  0.062368. Both match. They are NOT the best parameters (the best p1 for
  |+> is 3 pi / 32 = 0.2945), so "fixing" the loop would fail the grader.
- ORGANIZER REPLY (10/23/2026): we reported the indent bug. The organizers
  said several teams had already submitted and that a correct solution still
  passes, so they will not change the challenge or tests during QHack 2026.
  They plan to fix it later. Keep the starter loop as it is.
- CONFIRMED: time means "evolve from t = 0 to t = 2". The 16/3 above comes
  from the integral of t^2 from 0 to 2 (8/3), times 2. A fixed H(2) held for
  time 2 would give 16 instead of 16/3 and does not match.
- The second test case is labeled "sample_output" in the statement, but the
  code uses it as a normal expected output.
- This file uses jax, which is installed (jax 0.12.0).

Solution summary
----------------
- hamiltonian: 3 coefficient functions p*t, p*t**2, p*t**3 times X, Y, Z.
- circuit: one qp.evolve(hamiltonian())(params, t=t), then qp.state().
- cost: minus qp.math.fidelity_statevector(circuit(params), target).
"""
import jax
import jax.numpy as jnp
import json
import pennylane as qp

jax.config.update("jax_enable_x64", True)
dev = qp.device("default.qubit", wires=1)
t = jnp.array(2)

@qp.qnode(dev)
def target_state(state):
    """ A QNode that prepares the target state.

    Args:
    state (numpy.tensor): The 1-qubit target state.
    Returns:
    (numpy.tensor): The same state.
    """
    qp.StatePrep(state, wires=0)
    return qp.state()


def hamiltonian():
    """Creates the time-dependent Hamiltonian: H(t) = p0 t X + p1 t^2 Y + p2 t^3 Z

    Returns:
    (qp.pulse.parametrized_hamiltonian.ParametrizedHamiltonian): the Hamiltonian.
    """


    # Put your code here #

    # H(t) = p0 t X + p1 t^2 Y + p2 t^3 Z.
    # Each term is (a number that changes with time) x (a Pauli operator).
    # PennyLane describes a changing number with a function f(p, t):
    #   p is the knob (the parameter we tune), t is the time.
    # These functions are called many times while PennyLane solves the
    # evolution, and jax must be able to take their gradient, so they use
    # only plain arithmetic.
    def x_coefficient(p, time):
        return p * time          # p0 * t

    def y_coefficient(p, time):
        return p * time ** 2     # p1 * t^2

    def z_coefficient(p, time):
        return p * time ** 3     # p2 * t^3

    # "function * operator" makes a time-dependent term. Adding the 3 terms
    # gives a ParametrizedHamiltonian. Its parameters are given later, in
    # the same order as the terms: [p0, p1, p2].
    return (
        x_coefficient * qp.PauliX(0)
        + y_coefficient * qp.PauliY(0)
        + z_coefficient * qp.PauliZ(0)
    )


@qp.qnode(dev)
def circuit(params):
    """A QNode that evolves the |0> state under the time-dependent Hamiltonian.
    This QNode must contain one operation only: an instance of qp.evolve.

    Args:
    params (list(numpy.tensor)): The parameters p0, p1, and p2 (in that order).
    Returns:
    (numpy.tensor): The evolved state.
    """


    # Put your code here #

    # The one and only operation: let the qubit evolve under H(t).
    # The qubit starts in |0> by default, so no other gate is needed.
    # t=t means "from time 0 to time t", with t = 2 set at the top of the
    # file. PennyLane solves the time-dependent Schrodinger equation over
    # that window for us.
    qp.evolve(hamiltonian())(params, t=t)

    # The full state of the qubit after the evolution.
    return qp.state()


def optimal_parameters(state):
    """Optimizes the parameters p0, p1, and p2.

    Args:
        state (numpy.tensor): The 1-qubit target state.

    Returns:
        params (list(float)): The optimized parameters p0, p1, and p2 (in that order).
    """

    def cost(params):
        """Computes the negative fidelity between the output of circuit and the target state

        args:
            params (list(numpy.tensor)): The parameters p0, p1, and p2 (in that order).
        returns:
            (numpy.tensor): the negative fidelity.
        """


        # Put your code here #

        # Fidelity measures how close 2 states are: 1 means the same state,
        # 0 means as different as possible. We want it as high as possible,
        # so the cost is MINUS the fidelity (the optimizer makes the cost
        # as low as possible).
        evolved = circuit(params)
        target = target_state(state)
        return -qp.math.fidelity_statevector(evolved, target)


    def update(gamma, params):
        """Updates the parameters, params, via a simple gradient descent routine.

        Args:
        gamma (float): the learning
        params (list(numpy.tensor)): the parameters p0, p1, and p2 (in that order)
        Returns:
        params (list(numpy.tensor)): the updated parameters.
        """

        gradient = jax.grad(cost)(params)

        for i  in range(len(params)):
            params[i] -= gradient[i] * gamma

        return params

    params = [jnp.array(0.0), jnp.array(0.0), jnp.array(0.0)]
    gamma = 0.1

    for i in range(20):
        params = update(gamma, params)
        if i > 10:
            gamma *= 0.9

        params = [param.tolist() for param in params]

        return params


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    state = json.loads(test_case_input)
    output = optimal_parameters(jnp.array(state))

    return str(output)

def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)

    tape = qp.workflow.construct_tape(circuit)([jnp.array(0.0), jnp.array(0.0), jnp.array(0.0)])
    op_names = [op.name for op in tape.operations]

    assert op_names.count("ParametrizedEvolution") == 1, "You may only use one operation."

    assert op_names[0] == "ParametrizedEvolution", "You can only use an instance of qp.evolve in your circuit."
    assert jnp.allclose(jnp.array(expected_output), jnp.array(solution_output), rtol=1e-4), "Your calculated parameters are incorrect."


# These are the public test cases
test_cases = [
    ('[0.11775969, 0.99304212]', '[0.0, 0.062368193925808904, 0.0]'),
    ('[0.7071067812, 0.7071067812]', '[0.0, 0.26666667860250887, 0.0]')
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
