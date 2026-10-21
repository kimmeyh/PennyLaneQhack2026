"""QHack 2026, Group 2, Problem 6: A Basket of Options (400 pts).

STATUS: DRAFT. Not solved yet. The code below is the starter code as given.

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
