# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 2, Problem 1: Quantum Kernel (QSVM).

STATUS: SOLVED. Both public test cases pass locally.

Challenge statement
===================

Kernel methods are a set of techniques that have gained a considerable amount
of interest among the classical machine learning community. But what are they?
How do they work? Well, kernel methods are built around the idea of kernels,
which are functions that try to address how similar two data points are to one
another by going into a high-dimensional feature space. It is believed that
mapping the input data into a high-dimensional feature space will make it
simpler to distinguish between classes or generate predictions.

One of the most well-known kernel methods is the support vector machine (SVM),
a supervised binary classifier that aims to determine the hyperplane that most
effectively divides data in two groups.

    [Figure: images/building_quantum_kernel/embedding_nonlinear_classification.png]
    Left: pink points sit inside a circle and blue points sit outside it, so
    no straight line can split them. Middle: the feature map phi(x) moves the
    points into a new space. Right: in the new space, a straight boundary
    (with normal vector w) splits pink from blue.

Cool! So far, so good, but where does the quantum part come into play? Let's
start with some math!

The SVM algorithm will perform the binary classification of a data point
according to the following expression:

    y(x) = sign( <w, x> + b ),

where <w, x> denotes the inner product of the vector w, which is perpendicular
to the hyperplane, and the independent term b, which specifies the position on
the hyperplane. Then, following the kernel's definition one can remap x into a
larger feature space: x -> phi(x). Also, one can rewrite w as a linear
combination of the remapped datapoints: w = sum_i alpha_i phi(x_i). Putting
this all together, the previous formula will read:

    y(x) = sign( sum_i alpha_i <phi(x_i), phi(x)> + b ).

Now the prediction only contains inner products in the enlarged feature space.
These products are what we will call kernel functions:

    k(x_i, x_j) = <phi(x_i), phi(x_j)>.

From this you can start guessing at the relation of this technique to quantum
computing. This relation will naturally appear if we think of our feature space
as a Hilbert space and our map phi(x) as a quantum state in such Hilbert space:

    |phi(x)> = S(x) |0>,

where S(x) corresponds to the embedding routine to prepare such a state.

Thus, we can now obtain our desired quantum kernel:

    k(x_i, x_j) = |<phi(x_i) | phi(x_j)>|^2.

Finally, this quantum kernel can be inserted as a subroutine to efficiently
compute the kernel in a quantum approach in the SVM method to create the
so-called quantum support vector machine (QSVM).

Then, after feeding our quantum machine learning model with data, one would be
able to train the weights alpha_i to solve our target problem. This can easily
be done using machine learning libraries such as scikit-learn, but that is of
no interest of this challenge. Here we will focus on how to build a quantum
kernel. Exciting, yeah? Let's get started!

Challenge code
--------------
In the code below, you must complete two functions:

- quantum_kernel: A QNode that returns the value of the quantum kernel.
  Arguments:
    x1 (list(float)): The first of the datapoints from which we want to
        compute the kernel.
    x2 (list(float)): The second of the datapoints from which we want to
        compute the kernel.

- kernel_matrix: A function that returns the matrix of pairwise kernel values
  for two given datapoints. Arguments:
    X1 (list(list(float))): The first list of datapoints from which we want to
        compute the kernel matrix.
    X2 (list(list(float))): The second list of datapoints from which we want
        to compute the kernel matrix.

Input
-----
X1 (list(list(float))) and X2 (list(list(float))): the two lists of
datapoints from which we want to compute the kernel matrix.

Output
------
An np.array(float) corresponding to the kernel matrix of the two input
datasets.

Test cases
----------
The test cases are given as lists of the form [X1, X2]. There are also hidden
test cases. The check uses a 1e-4 relative error tolerance.

    test_input = [[[0.32058496, 0.07741205, 0.53200578, 0.91373749],
                   [0.71838322, 0.45665254, 0.19871986, 0.1157332 ],
                   [0.04515,    0.66228969, 0.69793587, 0.64664178]],
                  [[0.32058496, 0.07741205, 0.53200578, 0.91373749],
                   [0.71838322, 0.45665254, 0.19871986, 0.1157332 ],
                   [0.04515,    0.66228969, 0.69793587, 0.64664178]]]
    expected_output = [[1, 0.76528062, 0.87759179],
                       [0.76528062, 1, 0.77075905],
                       [0.87759179, 0.77075905, 1]]

    test_input = [[[0.94727029, 0.40665627, 0.05521391, 0.06570142],
                   [0.32897296, 0.89902984, 0.59060573, 0.11193315]],
                  [[0.11815914, 0.47388796, 0.64337692, 0.59215516],
                   [0.69635966, 0.65039949, 0.17727646, 0.76091743]]]
    expected_output = [[0.71461545, 0.85406897],
                       [0.89085434, 0.81902278]]

Note: the statement does not say which embedding S(x) to use. The expected
outputs above fix it. Testing showed that qp.AngleEmbedding (one rotation per
feature, one feature per qubit) reproduces them exactly. Amplitude embedding
and IQP embedding do not.

Solution summary
----------------
- quantum_kernel: embed x1, then undo the embedding of x2. If x1 and x2 are
  the same, every qubit returns to |0000>. The chance of measuring |0000> is
  exactly the kernel |<phi(x2)|phi(x1)>|^2.
- kernel_matrix: call quantum_kernel for every pair (one row per point in
  X1, one column per point in X2).
"""
import json
import pennylane as qp
import pennylane.numpy as np

dev  = qp.device("default.qubit", wires=4)
@qp.qnode(dev)
def quantum_kernel(x1,x2):
    """
    A function implementing the quantum kernel of two datapoints
    Args:
        x1 (list(float)): The first of the datapoints from which we want to compute the kernel
        x2 (list(float)): The second of the datapoints from which we want to compute the kernel
    Returns:
        (np.tensor): The value of the square of the overlap of x1 and x2: |⟨x2|x1⟩|^2

    """


    # Put your code here #

    # --- The idea: "embed, then un-embed" ------------------------------------
    # The kernel is |<phi(x2)|phi(x1)>|^2, which measures how much the two
    # quantum states overlap. 1 means "the same state". 0 means "nothing alike".
    #
    # We cannot read an overlap directly, but there is a simple trick:
    #   1. Start in |0000> and apply S(x1). The qubits are now in |phi(x1)>.
    #   2. Apply the reverse (adjoint) of S(x2). This "undoes" the embedding
    #      of x2.
    #   3. Measure the chance of getting |0000> back.
    # If x1 and x2 are the same, step 2 exactly undoes step 1, and we get
    # |0000> every time (kernel = 1). The more x1 and x2 differ, the less
    # likely we are to land back on |0000>. The math says this chance is
    # exactly |<phi(x2)|phi(x1)>|^2, the kernel we want.

    # Step 1: the embedding S(x1).
    # AngleEmbedding turns each of the 4 numbers into a rotation angle on its
    # own qubit: feature 0 rotates qubit 0, feature 1 rotates qubit 1, and so
    # on. (The default rotation is RX.) We picked this embedding because it
    # is the one that reproduces the expected outputs in the test cases.
    qp.AngleEmbedding(x1, wires=range(4))

    # Step 2: the reverse of S(x2).
    # qp.adjoint(...) builds the "undo" version of an operation. For a
    # rotation, that is just the same rotation with the opposite angle.
    qp.adjoint(qp.AngleEmbedding)(x2, wires=range(4))

    # Step 3: the chance of measuring |0000>.
    # A Projector onto the bit string [0, 0, 0, 0] has expectation value equal
    # to the probability of that outcome. Using expval (instead of qp.probs,
    # which gives all 16 probabilities) makes the QNode return one number:
    # the kernel value itself.
    return qp.expval(qp.Projector([0, 0, 0, 0], wires=range(4)))


def kernel_matrix(X1,X2):
    """
    A function that returns the matrix of pairwise kernel values for two given datapoints
    Args:
    - X1 (list(list(float))): The first list of datapoints from which we want to compute the kernel matrix
    - X2 (list(list(float))): The second list of datapoints from which we want to compute the kernel matrix
    Returns:
        (np.array): A matrix with the kernel values of all different combinations of X1 and X2

    """


    # Put your code here #

    # The kernel matrix is a table of kernel values:
    #   - one row for each point in X1,
    #   - one column for each point in X2,
    #   - the entry in row i, column j is quantum_kernel(X1[i], X2[j]).
    #
    # Example: if X1 has 3 points and X2 has 2 points, the matrix is 3 x 2.
    # When X1 and X2 are the same list (like the first test case), the
    # diagonal entries compare each point with itself, so they are all 1.
    #
    # The inner list builds one row (all of X2 against one x1). The outer
    # list stacks the rows. np.array turns the list of lists into a matrix,
    # which the grader needs because it calls .tolist() on the result.
    return np.array([[quantum_kernel(x1, x2) for x2 in X2] for x1 in X1])


# These functions are responsible for testing the solution
def run(test_case_input: str) -> str:
    ins = json.loads(test_case_input)
    output = kernel_matrix(*ins)
    return output


def check(solution_output: str, expected_output: str) -> None:
    expected_output = json.loads(expected_output)
    assert np.allclose(solution_output.tolist(), expected_output, rtol=1e-4)


# These are the public test cases
test_cases = [
    ('[[[0.32058496, 0.07741205, 0.53200578, 0.91373749], [0.71838322, 0.45665254, 0.19871986, 0.1157332 ], [0.04515,    0.66228969, 0.69793587, 0.64664178]], [[0.32058496, 0.07741205, 0.53200578, 0.91373749], [0.71838322, 0.45665254, 0.19871986, 0.1157332 ], [0.04515,    0.66228969, 0.69793587, 0.64664178]]]', '[[1, 0.76528062, 0.87759179], [0.76528062, 1, 0.77075905], [0.87759179, 0.77075905, 1]]'),
    ('[[[0.94727029, 0.40665627, 0.05521391, 0.06570142], [0.32897296, 0.89902984, 0.59060573, 0.11193315]], [[0.11815914, 0.47388796, 0.64337692, 0.59215516], [0.69635966, 0.65039949, 0.17727646, 0.76091743]]]', '[[0.71461545, 0.85406897], [0.89085434, 0.81902278]]')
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
