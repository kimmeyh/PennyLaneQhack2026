"""QHack 2026, Group 2, Problem 7: Approximation Ratio for QAOA (400 pts).

STATUS: DRAFT. Not solved yet. The code below is the starter code as given.

Challenge statement
===================

The Quantum Approximate Optimization Algorithm (QAOA) is well-known due to its
efficacy in solving combinatorial optimization problems. In this challenge, we
will use it to solve the Minimum Vertex Cover problem. Then we will compare the
QAOA output to the exact classical solution in order to determine how well the
algorithm performs.

The Minimum Vertex Cover problem asks us to find a set of vertices in a graph
such that all of the edges in the graph are connected to at least one vertex
in the set. This set must also contain the smallest number of vertices.

For example, in the figure below, the green vertices are in the set and the
blue edges are adjacent to them. A vertex set that makes all edges in the graph
blue is a vertex cover. Finding a minimum vertex cover amounts to finding the
minimum amount of green vertices that makes all the edges blue.

    [Figure not included in this file.]

Our objective in this challenge is to write a routine that solves this problem
for an arbitrary graph.

The cost Hamiltonian for this problem is given by

    H_cost = 3/4 * sum_{(i,j) in edges} (Z_i Z_j + Z_i + Z_j)
             - sum_{i in vertices} Z_i

and the mixer Hamiltonian is

    H_mixer = sum_{i in vertices} X_i.

You will build these Hamiltonians, implement the QAOA circuit, and optimize
the QAOA parameters to find the minimum expectation value of the cost
Hamiltonian. Your ultimate task is to find the approximation ratio

    r* = (Minimum expectation value estimated by QAOA)
         / (True minimum eigenvalue of the cost Hamiltonian).

The QAOA circuit consists of a layer of Hadamard gates followed by the QAOA
layers shown below.

    [Figure not included in this file. A standard QAOA layer applies
     exp(-i gamma H_cost) and then exp(-i alpha H_mixer).]

To grade your solution, we ask you to use four of these QAOA layers.

Challenge code
--------------
You must complete the approximation_ratio function, which takes the edges of
the graph as an argument. The edges list's elements are ordered pairs of
integers representing each edge in the graph. The integers in each pair are
the vertices joined by the edge. For example, the graph with 4 vertices where
vertex 2 joins vertices 0, 1 and 3, and vertices 0 and 1 are also joined, is
represented via edges = [[0,1], [0,2], [1,2], [2,3]].

The approximation_ratio function must return a numpy.tensor containing one
real number.

You are also given some blank space to write any helper functions you may
need.

Input
-----
As input to this problem, you are given the edges of the graph to solve for,
as explained above.

Output
------
This code will output a float corresponding to the approximation ratio of the
depth-4 QAOA algorithm. This float will be automatically extracted from the
output of your approximation_ratio function.

Test cases
----------
There are also hidden test cases. The check uses a 5e-2 relative error
tolerance.

    test_input: [[0, 1], [1, 2], [0, 2], [2, 3]]
    expected_output: 0.58160924

    test_input: [[0, 1], [1, 2], [2, 3], [3, 0]]
    expected_output: 0.94746734

Notes
-----
- The two figures in the original statement are not included here.
- The ratio is the QAOA result divided by the true minimum, so it depends on
  how well the optimizer does. The expected 0.58 for the first graph is well
  below 1, so the grader's answer likely comes from a particular optimizer,
  starting point and number of steps. Matching it within 5% may need some
  trial and error.
- PennyLane has qp.qaoa.min_vertex_cover(graph, constrained=False), which may
  build these same Hamiltonians. Check its terms against the formula above
  before using it.
"""
import json
import pennylane as qp
import pennylane.numpy as np

# Write any helper functions you may need here


def approximation_ratio(edges):

    """This function calculates the approximation ratio of QAOA for
    the minimum vertex cover problem

    Args:
    - Edges (list(list(int))): A list of ordered pairs of integers, representing
    the edges of the graph for which we need to solve the minimum vertex cover problem.

    Returns:
    - np.tensor(float): The approximation ratio of QAOA for the minimum vertex cover problem for
    the input graph.
    """


    # Write your QAOA circuit and optimization routine to find the minimum expval

    # Return the approximation ratio


# These functions are responsible for testing the solution.
def run(test_case_input: str) -> str:
    ins = json.loads(test_case_input)
    output = approximation_ratio(ins)

    return str(output)

def check(solution_output: str, expected_output: str) -> None:
    solution_output = json.loads(solution_output)
    expected_output = json.loads(expected_output)
    assert np.allclose(
        solution_output, expected_output, rtol=5e-2
    ), "Your code does not yield the right approximation ratio"


# These are the public test cases
test_cases = [
    ('[[0, 1], [1, 2], [0, 2], [2, 3]]', '0.58160924'),
    ('[[0, 1], [1, 2], [2, 3], [3, 0]]', '0.94746734')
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
