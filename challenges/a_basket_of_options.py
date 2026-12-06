# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 2, Problem 6: A Basket of Options (400 pts).

STATUS: SOLVED. Both public test cases pass locally and match the expected
values exactly. The grader's expected values come from a quantum Monte Carlo
reference with the same 10-bit phase rounding, which is why they differ
slightly (up to about 0.05) from the exact classical average.

Challenge statement
===================

Diversification is one of the fundamental ideas of finance: instead of
investing in a single asset, investors hold portfolios containing many
different assets. The value of such a portfolio depends not only on how each
asset behaves individually, but also on how their prices move together.

In this challenge, we have two assets whose prices S_1 and S_2 follow
correlated geometric Brownian motions. Long story short, this means that, at a
future time T, their prices can be written as

    S_{i,T} = S_{i,0} exp[ (r - sigma_i^2 / 2) T + sigma_i sqrt(T) Z_i ],

where r is the risk-free interest rate, sigma_i is the volatility of asset i,
and the random variables Z_1 and Z_2 follow a correlated bivariate standard
normal distribution,

    (Z_1, Z_2) ~ N( (0, 0), [[1, rho], [rho, 1]] ).

Consider now a basket containing a fraction (between 0 and 1) w of the first
asset and 1 - w of the second. Its value at time T is

    B_T = w S_{1,T} + (1 - w) S_{2,T}.

A European call option is a contract that allows you (but does not obligate
you) to pay a strike price K for the basket at a maturity time T. An option
written on this basket has payoff

    g(S_{1,T}, S_{2,T}) = max(B_T - K, 0).

This means that at time T, you make a profit if the value of the basket is
greater than K. Otherwise, you just don't pay K for something that is actually
cheaper, and have zero profit.

Some smart people (does the name Feynman ring a bell?) proved that the fair
value of the option (you don't get the option for free!) can be calculated as

    V_0 = e^{-rT} E[ max(w S_{1,T} + (1 - w) S_{2,T} - K, 0) ].

Unlike a standard European option on a single asset, this expectation depends
on the joint distribution of two correlated asset prices. Let's use quantum
Monte Carlo to estimate it!

Challenge Code
--------------
Complete the QNode quantum_montecarlo which estimates the value of the basket
option using quantum Monte Carlo.

For this challenge, use the fixed market parameters

    S_{1,0} = S_{2,0} = 100,  sigma_1 = 0.20,  sigma_2 = 0.30,  r = 0.05.

You are required to approximate the probability density function by
discretizing each variable on the interval [-3, 3], using 8 equally spaced
points. Therefore, there are 64 (z_1, z_2) points representing 64 possible
market scenarios.

For each scenario, you will need to evaluate the bivariate normal probability
density

    p(z_1, z_2) = 1 / (2 pi sqrt(1 - rho^2))
                  * exp[ -(z_1^2 - 2 rho z_1 z_2 + z_2^2) / (2 (1 - rho^2)) ],

and normalize the resulting discrete probabilities so that sum_i p_i = 1.

Next, calculate the terminal asset prices associated with each pair
(z_1, z_2), followed by the corresponding basket payoff.

Quantum Monte Carlo requires the function being averaged to take values
between zero and one. You should therefore normalize the payoffs by their
maximum value on the discretized grid,

    f(i) = g_i / g_max,    where g_max = max_i g_i.

You will need to implement all of the above as helper functions. You are given
space to do so in the template.

After this, you may use PennyLane's built-in quantum Monte Carlo functionality
to perform the quantum estimation.

Your quantum algorithm produces an estimate

    mu ~ E[f],

This is the expectation of the normalized payoff.

Important notes:

- Use 10 estimation wires.
- Please make the bottom (last) wires the estimation wires for the grader to
  work.

This is all you will need to do. The grader will take your output and
calculate the value of the basket option. This is done by extracting the
estimated phase from the estimation wires, undoing the normalization and
discounting the expected payoff back to the present:

    V_0 = e^{-rT} g_max mu.

Inputs
------
- K (float): strike price of the basket option.
- w (float): weight of the first asset in the basket, with 0 <= w <= 1.
- rho (float): correlation between the Brownian shocks of the two assets,
  with -1 < rho < 1.
- T (float): time to maturity in years.

Output
------
(float): the quantum Monte Carlo estimate of the basket option's present
value. This is calculated by the grader from the output of your Monte Carlo
circuit.

Test cases
----------
There are also hidden test cases. The check uses a 1e-3 absolute error
tolerance. The statement says the inputs are K, w, rho and T in that order.

    test_input: [0.3, 1.0, 1.0, 100]
    expected_output: 10.556134590137553

    test_input: [0.4, 0.5, 1.0, 110]
    expected_output: 6.487093067342844

Notes
-----
- The input order in the statement does not match the code. The values above
  only make sense as [rho, w, T, K] (for example rho = 0.3, w = 1.0, T = 1.0,
  K = 100), which matches quantum_montecarlo(rho, w, T, K).
- run() calls a helper named payoff(i, w, T, K) for i in range(64). So one of
  the helpers must be named payoff and take exactly those arguments. It has no
  rho argument, so it must use the fixed 8 x 8 grid of (z_1, z_2) values.
- run() reads only the first half of the estimation-wire probabilities and
  uses mu = (1 - cos(pi * phase)) / 2.
"""
import json
import pennylane as qp
import pennylane.numpy as np
import scipy

# DO NOT CHANGE THE FOLLOWING CONSTANTS LATER IN THE CODE

M = 64

S10 = 100.0
S20 = 100.0

sigma1 = 0.20
sigma2 = 0.30

r = 0.05


# Write any helper functions you need here

# --- The market scenarios ----------------------------------------------------
# Each random shock Z1 and Z2 is replaced by 8 evenly spaced values from -3
# to 3. Every pair (z1, z2) is one possible "future" of the market, which
# gives 8 x 8 = 64 scenarios. Scenario i (0 to 63) uses:
#     z1 = Z_GRID[i // 8]    (which row of the 8 x 8 table)
#     z2 = Z_GRID[i % 8]     (which column of the 8 x 8 table)
# 64 scenarios fit exactly in 6 qubits, because 2^6 = 64.
POINTS_PER_SHOCK = 8
Z_GRID = np.linspace(-3, 3, POINTS_PER_SHOCK)


def scenario_shocks(i):
    """Returns the pair (z1, z2) used by scenario i."""
    return Z_GRID[i // POINTS_PER_SHOCK], Z_GRID[i % POINTS_PER_SHOCK]


def scenario_probabilities(rho):
    """Returns the chance of each of the 64 scenarios, adding up to 1.

    It uses the bivariate normal density from the challenge:
        p(z1, z2) = 1 / (2 pi sqrt(1 - rho^2))
                    * exp(-(z1^2 - 2 rho z1 z2 + z2^2) / (2 (1 - rho^2)))
    rho is the correlation: how much the two shocks tend to move together.

    Args:
        rho (float): correlation between the two shocks, -1 < rho < 1.

    Returns:
        np.array: 64 probabilities, in scenario order.
    """
    densities = []
    for i in range(M):
        z1, z2 = scenario_shocks(i)
        exponent = -(z1**2 - 2 * rho * z1 * z2 + z2**2) / (2 * (1 - rho**2))
        densities.append(np.exp(exponent) / (2 * np.pi * np.sqrt(1 - rho**2)))
    densities = np.array(densities)

    # The 64 density values do not add up to 1 on their own (they are
    # samples of a smooth curve). Dividing by their total fixes that, so they
    # can be used as probabilities.
    return densities / np.sum(densities)


def asset_price(S0, sigma, T, z):
    """Price of one asset at time T for the shock z (geometric Brownian motion).

        S_T = S0 * exp((r - sigma^2 / 2) * T + sigma * sqrt(T) * z)
    """
    return S0 * np.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * z)


def payoff(i, w, T, K):
    """The option payoff g_i in scenario i.

    The grader calls this function by name, with exactly these arguments, to
    find g_max. It has no rho argument because the payoff only depends on the
    shocks (z1, z2), not on how likely they are.

    Args:
        i (int): scenario number, 0 to 63.
        w (float): share of asset 1 in the basket (asset 2 gets 1 - w).
        T (float): time to maturity in years.
        K (float): strike price.

    Returns:
        float: max(basket value - K, 0).
    """
    z1, z2 = scenario_shocks(i)
    S1 = asset_price(S10, sigma1, T, z1)
    S2 = asset_price(S20, sigma2, T, z2)
    basket = w * S1 + (1 - w) * S2

    # A call option is only used when it makes money. If the basket is worth
    # less than K, we just walk away, so the payoff is 0 (never negative).
    return max(basket - K, 0.0)


def normalized_payoff_function(w, T, K):
    """Builds f(i) = g_i / g_max, which always lies between 0 and 1.

    Quantum Monte Carlo can only average a function whose values are between
    0 and 1, because it stores each value as a rotation angle. Dividing by the
    largest payoff on the grid makes the largest value exactly 1. The grader
    multiplies by g_max again at the end to undo this.

    Returns:
        callable: f(i) for i = 0 to 63.
    """
    payoffs = [payoff(i, w, T, K) for i in range(M)]
    g_max = max(payoffs)

    def f(i):
        # Guard: if every payoff is 0, the option is worthless. Return 0
        # instead of dividing by zero.
        if g_max == 0:
            return 0.0
        return payoffs[i] / g_max

    return f


n = 10
N = 2 ** n
m = int(np.log2(M))
target_wires = range(m + 1)
estimation_wires = range(m + 1, n + m + 1)

dev = qp.device("default.qubit", wires=(n + m + 1))

@qp.qnode(dev)
def quantum_montecarlo(rho, w, T, K):

    """This function uses Quantum Monte Carlo to estimate the option basket price
    given a correlation coefficient, a weight, a time to maturity, and a strike price K

    Args:
    - rho (float): correlation between the Brownian shocks of the two assets.
    - w (float): weight of the first asset in the basket.
    - K (float): strike price of the basket option.
    - T (float): time to maturity in years.

    Returns:
    - float: measurement probabilities in the estimation wires. The grader will use
    this to estimate the option price
    """


    # Write your Monte Carlo circuit here

    # Classical Monte Carlo would average f over many random scenarios.
    # Quantum Monte Carlo gets the same average, mu = E[f], with far fewer
    # samples. It works in 3 parts:
    #   1. Load the 64 scenario chances into 6 qubits (one amplitude per
    #      scenario).
    #   2. Use 1 extra qubit to store f(i): the chance of reading that qubit
    #      as 1 becomes exactly mu.
    #   3. Use quantum phase estimation on the 10 estimation wires to read
    #      mu out as a phase. The grader turns the phase back into mu with
    #      mu = (1 - cos(pi * phase)) / 2.
    #
    # qp.QuantumMonteCarlo does all 3 parts for us. It needs:
    #   - probs: the 64 scenario chances (they depend only on rho),
    #   - func: the payoff scaled to 0..1 (it depends on w, T and K),
    #   - target_wires: 7 wires (6 for the scenarios + 1 for f), which are
    #     wires 0 to 6, the top wires,
    #   - estimation_wires: 10 wires, which are wires 7 to 16, the bottom
    #     (last) wires, as the grader requires.
    probs = scenario_probabilities(rho)
    func = normalized_payoff_function(w, T, K)

    qp.QuantumMonteCarlo(
        probs,
        func,
        target_wires=target_wires,
        estimation_wires=estimation_wires,
    )


    return qp.probs(estimation_wires)


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    ins = json.loads(test_case_input)
    phase_estimated = np.argmax(quantum_montecarlo(*ins)[:int(N / 2)]) / N
    payoffs = np.array([
        payoff(i, ins[1], ins[2], ins[3]) for i in range(M)
    ])

    payoff_max = np.max(payoffs)
    output = (1 - np.cos(np.pi * phase_estimated)) / 2 * payoff_max *np.exp(-r * ins[2])

    return str(output)

def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)
    assert np.allclose(
        solution_output, expected_output, atol=1e-3
    ), "Your circuit doesn't look quite right "


# These are the public test cases
test_cases = [
    ('[0.3, 1.0, 1.0, 100]', '10.556134590137553'),
    ('[0.4, 0.5, 1.0, 110]', '6.487093067342844')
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
