# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 4: Break the Tie (200 pts).

STATUS: SOLVED. Both public test cases pass locally. 31 random cases
(m = 1 to 4, n = 4 to 8, a above and below 0.5) matched the hand formula
k = round(2**n theta) to within 1e-9.

Challenge statement
===================

You have a discrete random variable X for which outcome i occurs with
probability p_i, and a non-negative quantity f(X) defined on its outcomes.
You want its average/expectation value,

    E[f(X)] = sum_i p_i f_i.

Classically, we can estimate this by sampling: draw N outcomes, evaluate f on
each, and average. Amplitude estimation performs the same task with an error
that falls quadratically faster in the number of times the circuit is
applied. That quadratic improvement is one of the attractive characteristics
of quantum Monte Carlo. Part of the price for it is that the answer comes
back ambiguous, and this challenge is about that ambiguity.

Putting an average into an amplitude
------------------------------------
In quantum Monte Carlo, there are two important steps. First, a unitary A
loads the distribution onto m data wires so that the squared amplitudes
reproduce the probabilities:

    A |0>^{(x) m} = sum_i sqrt(p_i) |i>.

Second, we add one objective wire, and a unitary R rotates it controlled on
the data wires, so that the outcome |i> puts amplitude sqrt(ft_i) on |1>:

    sum_i sqrt(p_i) |i> ( sqrt(1 - ft_i) |0> + sqrt(ft_i) |1> ).

Amplitudes cannot exceed a value of 1, so f has to be rescaled into the
[0, 1] interval first. Dividing by f_max = max_i f_i achieves this, giving
ft_i = f_i / f_max. (Here "ft" stands for "f tilde", the rescaled f.)

If we then read the objective wire, we get

    Pr[1] = sum_i p_i ft_i = E[f(X)] / f_max = a.

The desired average is now encoded in a single probability amplitude, and
multiplication by f_max at the end recovers it.

Why two answers come back
-------------------------
Amplitude estimation runs phase estimation on a Grover-like operator Q built
from that state. Q acts as a rotation inside a two-dimensional invariant
subspace, and a rotation has a conjugate pair of eigenvalues
e^{+-2 pi i theta}. The circuit above prepares an equal superposition of the
two corresponding eigenvectors. These have equal overlap, and therefore equal
peak height.

With n estimation wires the register reports a phase theta = k / 2^n for an
integer bin k, from which

    a = (1 - cos(pi theta)) / 2.

Because both eigenvectors are present in equal measure, the register shows
two peaks of exactly equal height: one at bin k, one at bin 2^n - k. The
mirror bin corresponds to the phase 1 - theta, and
cos(pi (1 - theta)) = -cos(pi theta), so the two bins map to

    (1 - cos(pi theta)) / 2   and   (1 + cos(pi theta)) / 2,

which are a and 1 - a. Both are perfectly consistent with everything the
algorithm measured. No amount of extra estimation wires will separate them,
because sharpening the peaks sharpens both, so the ambiguity is structural to
the algorithm rather than a matter of resolution.

It is worth having the relation in the forward direction as well, so that you
can predict your own readout before running anything:

    theta = arccos(1 - 2a) / pi,      k = round(2^n theta).

A warning about the template's documentation
--------------------------------------------
The worked example in the qp.QuantumMonteCarlo docstring resolves the
ambiguity silently, with

    phase_estimated = np.argmax(circuit()[:int(N / 2)]) / N

The slice searches only the lower half of the estimation register, which
amounts to always taking the smaller of the two candidates. That is right for
the example it appears in but wrong in general. Note that following this
procedure will fail on three of this challenge's test cases (one of which is
public).

The same docstring also gives the relation twice: as
mu = (1 + cos(pi theta)) / 2 in its algorithm summary, and as
mu = (1 - cos(pi theta)) / 2 in its example. Those are not a typo. They are
the two candidates, and which one applies depends on information the
estimation register does not contain. Supplying that information is the work
this challenge is asking for.

Breaking the tie
----------------
Resolving the ambiguity requires information from outside the estimation. Any
independent estimate of a will do, provided it is accurate to better than
half the distance between the two candidates. The candidates are a and 1 - a,
so that distance is |1 - 2a| and the requirement is an error below
|0.5 - a|. The estimate does not need to be precise, only unambiguous. In
this challenge's test cases the two candidates are between 0.13 and 0.81
apart.

As a approaches 0.5 the two candidates merge. That edge case is also why the
mirror bin is taken modulo 2^n: at a = 0 the peak sits at k = 0, which is its
own mirror.

There is a method that allows you to readily perform this estimate: build the
encoding directly on m + 1 wires and measure the objective wire. That gives a
outright, with no estimation register at all.

If that seems like cheating (if you can measure a directly, why estimate
it?), note what is actually being traded. Both circuits contain the same
encoding, one controlled rotation per outcome, 2^m of them. The direct
circuit applies it once and reads Pr[1], which is ordinary sampling and so
costs 1/eps^2 shots to reach accuracy eps. Amplitude estimation applies that
same encoding inside Q roughly 2^n times, in one deep circuit, and reaches
1/eps. Shots are traded for depth, not gates. The direct circuit is the
cheap, shallow, coarse instrument you use to point the sharp one in the right
direction, and the number you report at the end is the estimated one.

One thing this challenge deliberately does not exercise: the tests run on an
exact simulator with no shots, so there is no sampling noise anywhere in it.
The gap between your estimate and the true average comes purely from
discretisation, because 2^n theta has to be rounded to an integer bin. That
is why the tolerance can be as tight as 1e-9, and why reporting
sum_i p_i f_i instead of the estimate would fail.

Symbols
-------
The names below follow the qp.QuantumMonteCarlo documentation, so that the
challenge and the docs can be read side by side.

- m: data wires; the distribution has 2^m entries.
- objective wire: one further wire, the last of target_wires, carrying
  sqrt(ft_i).
- target_wires: the m data wires and the objective wire together, m + 1 in
  all. This is the single easiest argument to get wrong.
- n: estimation wires, which hold the phase readout.
- N: applications of Q, or classical samples: the currency in which the two
  methods are compared.
- eps: absolute error on E[f(X)]. The matching error on a is
  delta = eps / f_max.
- a: the amplitude, equal to E[f(X)] / f_max.
- A, R, Q: load the distribution, rotate the objective wire, and the
  Grover-like operator built from the two.

Two differences from the docstring are worth noting here:

- It calls the estimated quantity mu, which is exactly this challenge's a.
- Its f is already rescaled into [0, 1], so it is this challenge's ft_i and
  not the raw values. f_max has to be divided out before the function is
  handed to the template.

Challenge code
--------------
Write estimate_mean(probabilities, values, n).

Your solution builds and runs two circuits, which you define first and then
run using the run_circuit(num_wires, circuit) helper function:

1. The amplitude-estimation circuit, on m + 1 + n wires. Call
   qp.QuantumMonteCarlo with target_wires=range(m + 1) (the m data wires plus
   the objective wire) and the n estimation wires after them, and measure the
   estimation register. This is the circuit that produces the two-peak
   readout, so it is where the two candidates come from. It cannot say which
   of them is correct.

2. The tie-breaker circuit, on m + 1 wires. Build the same encoding by hand:
   qp.StatePrep for the distribution on the data wires, then one
   multi-controlled qp.RY per outcome, and measure the objective wire. This
   gives a outright, with no estimation register involved. That number is
   what tells you which candidate to keep, but it is not the number you
   report.

The Challenge Template gives you two helpers and you have to write the two
circuit bodies described above. rotation_angle(fraction) is the angle that
puts amplitude sqrt(fraction) on |1>. run_circuit(num_wires, circuit) builds
an analytic simulator of num_wires wires, turns your circuit function into a
QNode, runs it, and hands back the measurement as a list of floats.

Inputs
------
Your function is called with three arguments:

- probabilities: a list of float, the probability of each outcome. They sum
  to 1, and the length is a power of two: length 8 means m = 3 data wires.
- values: a list of float, all non-negative, the value of the quantity at
  each outcome. Same length as probabilities.
- n: an int, the number of estimation wires.

Note that m is not passed in. You derive it from the length of
probabilities, with m = int(round(np.log2(len(probabilities)))).

A concrete call, which is the second public test case:

    estimate_mean([0.125] * 8,
                  [0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0],
                  8)

Here len(probabilities) == 8, so m = 3. Your circuits therefore need m = 3
data wires, 1 objective wire and n = 8 estimation wires. 12 wires for the
estimation, and 4 for the direct encoding.

Outputs
-------
Return a single float: the estimated average of the quantity. It is f_max
times whichever of the two candidate amplitudes your direct encoding
identifies as the right one.

For the call above, the correct return is

    0.8745681972617296

Because this is the estimate, it will not agree exactly with
sum_i p_i f_i, which is 0.875 here. The graded value is checked to an
absolute tolerance of 1e-9, so returning the exact average instead of the
estimate fails.

Rules
-----
Within the two circuits the layout is free. The order of the data wires does
not matter, the objective wire may sit before them rather than after, and
any loading route works as long as the squared amplitudes are the
probabilities, so qp.MottonenStatePreparation is accepted in place of
qp.StatePrep.

Checking your pipeline by hand
------------------------------
Every stage of the second public test case can be checked with a calculator,
before any circuit runs. The distribution is uniform on 8 outcomes and the
quantity sits close to its maximum of 1, so a = E[f(X)] exactly:

    f_max                                  1.0
    a = E[f] / f_max                       0.875
    theta = arccos(1 - 2a) / pi            0.769947
    2**n * theta,  n = 8                 197.106
    tallest bin k = round(2**n * theta)  197
    mirror bin 2**n - k                   59
    the two candidates                     0.125432  and  0.874568
    reported mean, f_max * the right one   0.874568
    exact sum(p_i f_i), for comparison     0.875

The register can only report the integer 197, not 197.106. That rounding is
the entire difference between 0.874568 and 0.875: the estimate is not noisy,
it is quantised. Both of those peaks are 0.4817 tall, and between them they
hold 96% of the probability in the register.

Public test cases
-----------------
    input: [[0.4008104395612045, 0.24310382032676792, 0.14744992052145606,
             0.0894328975684541, 0.054243794362206846, 0.03290052437982574,
             0.019955176756987287, 0.012103426523097706],
            [0.0, 0.25, 1.0, 2.25, 4.0, 6.25, 9.0, 12.25], 8]
    expected output: 1.160949660702857

    input: [[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125],
            [0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0], 8]
    expected output: 0.8745681972617296

The first case is a decaying distribution and a squared quantity, and the
answer is the smaller candidate. The second is the one traced above, where
the answer is the larger. There is no way to tell which from the readout
alone. Note that the recipe in the template's own documentation would return
0.125432 for the second case.

Notes
-----
- "The circuit above prepares an equal superposition ..." refers to a
  circuit figure. No figure was included with this problem, so it may be
  missing from the statement.
- The starter code places the 5 steps as comments in estimate_mean. The
  answer goes between "m = ..." and "return None". The placeholder
  "return None" was changed to "return estimate" (the comment after it is
  kept), because the function must return the answer.

Solution summary
----------------
- Divide values by f_max. Run qp.QuantumMonteCarlo with target_wires =
  range(m + 1) and n estimation wires after them, and read qp.probs.
- The tallest bin k and its mirror (2**n - k) % 2**n give the candidates a
  and 1 - a, from a = (1 - cos(pi k / 2**n)) / 2.
- Tie-breaker: qp.StatePrep(sqrt(p)) on the data wires, then one
  multi-controlled RY per outcome on the objective wire. Pr[1] is a.
- Report f_max times the candidate closest to that direct a.
"""
import json
import pennylane as qp
import pennylane.numpy as np

# Two helpers are given to you. You do not need to change either one.
def rotation_angle(fraction):
    """The RY angle that puts amplitude sqrt(fraction) on |1>.

    Args:
        fraction (float): a number in [0, 1].

    Returns:
        float: the angle theta with sin(theta / 2)**2 == fraction.
    """
    return float(2 * np.arcsin(np.sqrt(fraction)))

def run_circuit(num_wires, circuit):
    """Runs a circuit as an analytic QNode on a fresh default.qubit simulator.

    This exists so that you only have to write the circuit itself. There are no
    shots anywhere in this challenge, so every number that comes back is exact.

    Args:
        num_wires (int): the number of wires the circuit needs.
        circuit (callable): takes no arguments, applies operations, and returns a
            single measurement.

    Returns:
        list[float]: what the circuit measured, flattened into plain floats.
    """
    device = qp.device("default.qubit", wires=num_wires)
    return [float(value) for value in np.asarray(qp.QNode(circuit, device)()).ravel()]





def estimate_mean(probabilities, values, n):
    """Estimates the average of a quantity over a discrete distribution with
    amplitude estimation, resolving the two-fold ambiguity in the readout.

    Args:
        probabilities (list[float]): the probability of each outcome, summing to 1.
            Its length is a power of two, 2**m, where m is the number of data wires.
        values (list[float]): the value of the quantity at each outcome, all
            non-negative, same length as probabilities.
        n (int): the number of estimation wires.

    Returns:
        float: the estimated average of the quantity.
    """

    probabilities = np.array(probabilities, dtype=float)
    values = np.array(values, dtype=float)
    m = int(round(np.log2(len(probabilities))))     # number of data wires



    # --- Step 1: rescale the quantity into [0, 1] ----------------------------

    # An amplitude can never be more than 1, so we divide every value by
    # the largest one. Now every scaled value f_tilde[i] is between 0 and 1.
    f_max = float(np.max(values))
    if f_max == 0.0:
        # Every value is 0, so the average is 0. (This also avoids a
        # divide-by-zero below.)
        return 0.0
    f_tilde = values / f_max

    # qp.QuantumMonteCarlo wants the function as a Python callable that
    # takes an outcome number i and returns its scaled value.
    def scaled_value(i):
        return float(f_tilde[i])

    # Wire layout (the same numbers are used in both circuits):
    #   wires 0 .. m-1      the data wires (they hold the outcome i),
    #   wire  m             the objective wire (it holds sqrt(f_tilde[i])),
    #   wires m+1 .. m+n    the estimation wires (they hold the phase).
    target_wires = list(range(m + 1))
    estimation_wires = list(range(m + 1, m + 1 + n))

    # --- Step 2: run the amplitude estimation --------------------------------

    def estimation_circuit():
        # This one template does all of quantum Monte Carlo: it loads the
        # distribution, rotates the objective wire, builds the Grover-like
        # operator Q, and runs phase estimation on it.
        qp.QuantumMonteCarlo(
            probabilities,
            scaled_value,
            target_wires=target_wires,
            estimation_wires=estimation_wires,
        )
        # The chance of every bin k = 0 .. 2**n - 1 on the estimation wires.
        return qp.probs(wires=estimation_wires)

    readout = run_circuit(m + 1 + n, estimation_circuit)

    # --- Step 3: turn the readout into the two candidates --------------------

    # The readout has 2 peaks of equal height, at bin k and at its mirror
    # bin 2**n - k. np.argmax finds one of them (the first one it meets).
    # The "% n_bins" keeps the mirror of bin 0 at bin 0 (a = 0 case).
    n_bins = 2 ** n
    k = int(np.argmax(readout))
    k_mirror = (n_bins - k) % n_bins

    # Each bin is a phase theta = k / 2**n, and a = (1 - cos(pi*theta)) / 2.
    # The 2 bins give the 2 candidates: a and 1 - a. Both fit the readout
    # equally well, so the estimation alone cannot choose.
    def amplitude_from_bin(bin_number):
        theta = bin_number / n_bins
        return float((1 - np.cos(np.pi * theta)) / 2)

    candidates = [amplitude_from_bin(k), amplitude_from_bin(k_mirror)]

    # --- Step 4: build the tie-breaker circuit  --------------------------

    # Same encoding, built by hand, with no estimation wires. Measuring
    # the objective wire gives a directly. It is less precise in real life
    # (it needs many shots), but it only has to tell a from 1 - a.
    def tie_breaker_circuit():
        # Load the distribution: amplitude sqrt(p_i) on outcome |i>.
        # (Squared amplitudes are the probabilities.)
        qp.StatePrep(np.sqrt(probabilities), wires=range(m))
        # For each outcome i, rotate the objective wire by the angle that
        # puts amplitude sqrt(f_tilde[i]) on |1>, but only when the data
        # wires hold exactly i. control_values spells i in binary
        # (wire 0 is the most significant bit).
        for i in range(2 ** m):
            bits = [int(b) for b in format(i, f"0{m}b")]
            qp.ctrl(
                qp.RY(rotation_angle(f_tilde[i]), wires=m),
                control=range(m),
                control_values=bits,
            )
        # The chance of 0 and 1 on the objective wire. Pr[1] is a.
        return qp.probs(wires=m)

    a_direct = run_circuit(m + 1, tie_breaker_circuit)[1]

    # --- Step 5: break the tie -----------------------------------------------

    # Keep the candidate that is closer to the direct value of a. We report
    # the ESTIMATED candidate (not a_direct), times f_max to undo Step 1.
    best = min(candidates, key=lambda candidate: abs(candidate - a_direct))
    estimate = f_max * best



    return estimate # return the estimate mean


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    probabilities, values, n = json.loads(test_case_input)
    return json.dumps(float(estimate_mean(probabilities, values, n)))


def check(solution_output: str, expected_output: str) -> None:
    got = json.loads(solution_output)
    exp = json.loads(expected_output)
    assert np.isclose(got, exp, rtol=0.0, atol=1e-9), \
        "Wrong average. It has to be f_max times whichever of the two candidates " \
        "your tie-breaker picks out -- the amplitude-estimation estimate, not the " \
        "exact sum of p_i f_i, and not always the smaller of the two candidates."


# These are the public test cases
test_cases = [
    ('[[0.4008104395612045, 0.24310382032676792, 0.14744992052145606, 0.0894328975684541, 0.054243794362206846, 0.03290052437982574, 0.019955176756987287, 0.012103426523097706], [0.0, 0.25, 1.0, 2.25, 4.0, 6.25, 9.0, 12.25], 8]', '1.160949660702857'),
    ('[[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], [0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0], 8]', '0.8745681972617296')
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
