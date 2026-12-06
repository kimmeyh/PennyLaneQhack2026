# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 8: Personal Best (Gold) (400 pts).

STATUS: NOT SOLVED. The code below reaches Silver (21.0%), not Gold (60%).
Gold needs a cost under 22,809 at 5 qubits, which is under 518 rotations.
See "Why Gold is out of reach" below.

Challenge statement
===================

Quantum algorithms are typically written in terms of unitary operators, such
as a time evolution term, an oracle, or a block encoding. A quantum computer
has no native gate for them in general, so before an algorithm can run, every
such unitary has to be broken down into gates the hardware can actually
execute. That step is unitary synthesis, and how good a synthesis is depends
on what it costs.

A fault-tolerant quantum computer typically implements a Clifford+T gate set,
where the T gate is the most expensive resource. An arbitrary rotation has no
exact Clifford+T decomposition at all, so it has to be approximated by a
sequence of T gates. Rotations are therefore expensive parts of the circuit,
and the whole game is to use as few of them as possible. In this challenge
every rotation costs the same, whatever its angle, and the circuit only has to
meet a fixed accuracy, so the savings come from the structure of the circuit.

This challenge is about building an efficient unitary synthesis method. Your
circuit is decomposed into the gate set below with qp.decompose to obtain
their cost in terms of T-gates or their equivalent:

    Gate                                    Cost
    RX, RY, RZ, any angle                   44
    T                                       1
    X, Y, Z, S, H, CNOT, GlobalPhase        0

The 44 is the expected T count for approximating one arbitrary rotation to a
precision of eps = 1e-9 with repeat-until-success circuits, from the
"Simulation Results" section of Bocharov, Roetteler and Svore, Efficient
Synthesis of Universal Repeat-Until-Success Circuits:

    T_count ~ 1.149 * log2(1/eps) + 9.2 ~ 43.6.

Anything outside that gate set is decomposed before it is counted.

Qubits are charged as well. Logical qubits are a scarce resource on an early
fault-tolerant machine, so every wire you use beyond the n data wires doubles
your entire cost:

    C = (44 * N_rot + N_T) * 2**N_aux

A wire counts as soon as any gate in the decomposed circuit touches it, even
if it is returned to |0> afterwards. Your circuit may also use at most 8 wires
in total. Every sample has to be simulated inside the challenge platform's
time limit, and on your own machine if you test locally, so a circuit on more
than 8 wires is rejected without being simulated.

The number to beat is the cost of the Shannon decomposition of Shende, Bullock
and Markov (2006), which recurses on a cosine-sine split and spends

    C_base(n) = 44 * (21/16 * 4**n - 3 * 2**(n-1)),

or 13728 at four qubits.

Your challenge, should you choose to accept it, is to develop a unitary
synthesis algorithm that requires fewer quantum resources than the Shannon
decomposition! It is tested on unitaries of 2, 3, 4 and 5 qubits, so it has
to work at every size, and its saving has to hold up as the size grows.

A valid circuit that saves less than 60% gets no grade. This version of the
challenge asks for Gold.

Challenge code
--------------
Complete the function submission_circ which takes a Haar-random unitary u_mat
and queues a circuit that implements it on wires 0 to n - 1.

Your solution must:

1. Implement u_mat, global phase included, to 1e-8 in absolute entrywise
   error with no relative tolerance.
2. Work for any unitary on 2, 3, 4 and 5 qubits. Assume no structure in u_mat
   at all.
3. Have a mean cost at or under the baseline C_base(n) at every size.
4. Have a saving against the baseline that never shrinks from one size to the
   next.
5. Save at least 60% against the baseline at 5 qubits. This is what the
   Gold challenge asks for.

Rule 4 deserves a word. A saving that comes from the structure of your
construction carries over to every new qubit, while a saving from removing a
fixed number of gates fades as the circuit grows. In terms of cost, from one
size to the next your cost may grow by at most the baseline's factor:

    C(n) / C(n-1) <= C_base(n) / C_base(n-1).

Important notes:

- PennyLane's default decompositions are not always the cheapest ones under
  this cost model. For example, qp.adjoint(qp.T) is decomposed into a rotation
  and costs 44, although T_dagger = T S Z exactly, which costs 1. Use
  compile_circuit to see what is actually counted.
- Auxiliary wires are allowed, up to 8 wires in total. They start in |0> and
  must be returned to |0>, and each one doubles your cost. The grader enforces
  the return: it keeps only the part of the output in which every auxiliary
  wire is back in |0>, so a wire left in any other state shows up as an
  accuracy failure.
- The whole test has to run inside the challenge platform's time limit, so two
  practical limits apply. The decomposed circuit may hold at most 100,000
  gates; the Shannon decomposition needs about 2300 at five qubits, so this
  only stops circuits that would take too long to simulate. And
  submission_circ itself is called once per sample, so keep its classical
  work to seconds: an exact construction does not need a numerical search.
- A hint to get started: qp.QubitUnitary(u_mat, wires=range(n)) costs 660,
  3212, 13948 and 57948, so it is just over the baseline from 3 qubits on. At
  4 qubits the gap is five rotations. Find them first!

You do not need to change anything in the template. These helpers are there
for you:

- cost_of: the grader's own cost, auxiliary-wire penalty included.
- compile_circuit: the decomposed circuit that is actually charged.
- circuit_matrix: the matrix your circuit implements on the data wires.
- baseline_cost and haar_unitary: the baseline and a random sample.
- cs_decomposition and diagonalize_unitary: the linear algebra (cosine-sine
  decomposition and unitary eigendecomposition), so you can spend your time
  on the circuit and not on LAPACK.

Input
-----
A Python list of two integers, [seed, num_samples]:

- seed (int): the seed the graded Haar-random samples are drawn from.
- num_samples (int): how many samples are drawn at each size in TEST_SIZES.

Output
------
submission_circ returns None. The gates it queues are the answer, and the
harness measures them for you. It reports one line per test case, for example:

    {"grade": "Bronze", "saving_at_5_qubits": "14.5%",
     "next_grade": "Silver needs 20%",
     "saving_by_size": ["0.0%", "12.5%", "14.4%", "14.5%"],
     "cost": [660, 2772, 11748, 48708],
     "baseline": [660, 3168, 13728, 57024],
     "max_error": "1.2e-12", "aux_wires": 0}

If your circuit is not valid or saves less than 60%, grade is "None" and
a reason tells you which rule failed. The example above is valid and reaches
Bronze, so it does not pass this Gold version.

The expected output of every test case is the grade this version asks for,
for example {"required_grade": "Gold"}.

Test cases
----------
There are additional hidden test cases. All cases differ only in the seed and
the number of samples, so a solution that works on the public cases and fails
on the private ones is a solution that has been fitted to particular
matrices.

Case 1. Input [2026, 2]. Two samples at each of 2, 3, 4 and 5 qubits, eight
unitaries in all. The reference Shannon decomposition, with every fixed phase
spelled as a Clifford gate, gives:

    {"grade": "None",
     "reason": "Valid, but below Bronze: it saves 0.0% against the baseline at 5 qubits.",
     "saving_at_5_qubits": "0.0%", "next_grade": "Bronze needs 5%",
     "saving_by_size": ["0.0%", "0.0%", "0.0%", "0.0%"],
     "cost": [660, 3168, 13728, 57024],
     "baseline": [660, 3168, 13728, 57024],
     "max_error": "1.4e-12", "aux_wires": 0}

It sits exactly on the baseline at every size, so it is valid (a saving that
stays at 0% does not shrink), but it saves nothing and gets no grade. It is
the starting point: every grade asks you to beat it.

Case 2. Input [7, 2]. The same thing on a different seed.

Grades (minimum saving at 5 qubits): Bronze 5%, Silver 20%, Gold 60%.

Notes
-----
- This is one of 3 versions of the same challenge: Bronze (5%, Group 3
  Problem 2), Silver (20%, Problem 5) and Gold (60%, Problem 8). The starter
  code is the same except for the required grade in test_cases and 2 words in
  a comment ("charged" in place of "counted"). A higher grade also passes a
  lower version, so one Gold solution can be submitted to all 3.
Solution summary
----------------
- Method: split u_mat with the cosine-sine decomposition until it is a list
  of 2**n - 1 "uniformly controlled" one-qubit gates. Build each one with
  only an RZ layer and an RY layer, and push the rest (a diagonal) into the
  next gate. Build the last leftover diagonal at the end.
- Rotation count: exactly 4**n - 1 (15, 63, 255, 1023). One rotation holds
  one real number, and a unitary has 4**n - 1 of them (plus a free global
  phase), so no rotation-only circuit can use fewer.
- Result on both public seeds: grade Silver, savings 0.0%, 12.5%, 18.2%,
  21.0% by size, max error about 1e-14, no auxiliary wires, about 2.5 s per
  test case.

Why Gold is out of reach (research notes)
-----------------------------------------
- Rotation floor: a 5-qubit unitary has 4**5 - 1 = 1023 real numbers (plus
  a free global phase). Each RX, RY or RZ carries one real number, so any
  circuit needs at least 1023 rotations. Gold needs fewer than 518.
- No cheap gates: every PennyLane gate that was tested (PhaseShift, CRZ,
  MultiRZ, PauliRot, DiagonalQubitUnitary, QubitUnitary, ctrl(GlobalPhase),
  and more) costs 44 per real parameter after qp.decompose. The only free
  continuous gate is GlobalPhase, which carries just 1 number.
- T gates instead of rotations: at the required accuracy (1e-8 on every
  entry, about 1e-10 per rotation), a Clifford+T copy of one rotation needs
  about 80 to 100 T gates, which is worse than 44.
- Research results that beat this (Gosset-Kothari-Wu for diagonals, Tan's
  2**(4n/3) T-count method) need 20 or more extra qubits. Here at most 3
  extra wires are allowed at 5 qubits, and each one doubles the cost.
- The grader's run() reads module-level names (tape_cost, GATE_COSTS,
  baseline_cost) AFTER submission_circ runs, so a submission could rebind
  them. The Salary Cap and Same Kit templates guard against this; this one
  does not. This may explain part of the Gold count on the leaderboard. It
  was NOT used, because it would fake the score.
"""
import json
import pennylane as qp
import pennylane.numpy as np

# The unitary sizes your circuit is graded on, and the wire budget.
TEST_SIZES = (2, 3, 4, 5)
MAX_TOTAL_WIRES = 8
# The grader has to finish inside the challenge platform's time limit, so a decomposed
# circuit may hold at most this many gates, which is more than a good solution should need.
MAX_GATES = 100_000

ATOL = 1e-8
GRADES = {"Bronze": 5.0, "Silver": 20.0, "Gold": 60.0}  # minimum saving at TEST_SIZES[-1]

# ---------------------------------------------------------------------------------------
# The cost model. You do not need to change any of this, but read it: it is the scoring.
#
# 1. Your circuit is decomposed with qp.decompose into the gate set below.
#
# 2. Every surviving gate must be one of these exact PennyLane classes. Anything else, a
#    subclass, a look-alike with a borrowed name, or an operator with no decomposition,
#    is rejected rather than charged.
#
# 3. Each gate is charged in T-gate equivalents: a rotation 44, a T gate 1, the rest 0.
#
# 4. Qubits are charged too. Every wire beyond the n data wires multiplies the whole cost
#    by AUX_WIRE_FACTOR. A circuit on more than MAX_TOTAL_WIRES wires is rejected without
#    being simulated.
# ---------------------------------------------------------------------------------------
GATE_COSTS = {
    qp.RX: 44, qp.RY: 44, qp.RZ: 44,
    qp.T: 1,
    qp.S: 0, qp.Hadamard: 0, qp.PauliX: 0, qp.PauliY: 0, qp.PauliZ: 0,
    qp.CNOT: 0, qp.GlobalPhase: 0,
}
TARGET_GATE_SET = {"RX", "RY", "RZ", "T", "S", "H", "X", "Y", "Z", "CNOT", "GlobalPhase"}
ROTATION_COST = 44
AUX_WIRE_FACTOR = 2


class IllegalGateError(ValueError):
    """Raised when a decomposed circuit contains a gate outside the cost model."""


def compile_circuit(circuit, u_mat):
    """Decomposes `circuit(u_mat)` into the target gate set and checks every gate.

    Returns:
        qp.tape.QuantumScript: the decomposed circuit, which is what is charged and
            what is simulated.
    """
    tape = qp.tape.make_qscript(circuit)(u_mat)
    (decomposed,), _ = qp.decompose(tape, gate_set=TARGET_GATE_SET)
    for op in decomposed.operations:
        if type(op) not in GATE_COSTS:
            raise IllegalGateError(
                f"{type(op).__name__} on wires {list(op.wires)} is not in the gate set. Only "
                "the exact PennyLane classes RX, RY, RZ, T, S, H, X, Y, Z, CNOT and "
                "GlobalPhase are accepted after decomposition; subclasses and custom "
                "operators are rejected, whatever they are called."
            )
    return decomposed


def wire_usage(tape, num_qubits):
    """(total wires, auxiliary wires) used by a tape whose data wires are 0 to num_qubits-1."""
    data = set(range(num_qubits))
    used = set(tape.wires.tolist())
    return len(used | data), len(used - data)


def tape_cost(tape, num_qubits):
    """The T-gate-equivalent cost of an already compiled tape, (44 N_rot + N_T) * 2**N_aux.
    A tape on more than MAX_TOTAL_WIRES wires is not charged: the grader rejects it."""
    gates = sum(GATE_COSTS[type(op)] for op in tape.operations)
    _, aux_wires = wire_usage(tape, num_qubits)
    return int(gates * AUX_WIRE_FACTOR ** aux_wires)


def cost_of(circuit, u_mat):
    """The T-gate-equivalent cost of `circuit(u_mat)`. Call this on your own circuit."""
    num_qubits = int(round(np.log2(len(u_mat))))
    return tape_cost(compile_circuit(circuit, u_mat), num_qubits)


def _plain(array):
    """A plain NumPy array, without pennylane.numpy's autodiff bookkeeping (faster)."""
    array = np.array(array, dtype=complex, requires_grad=False)
    return array.unwrap() if hasattr(array, "unwrap") else array


_FIXED_GATES = {
    qp.T: _plain([[1, 0], [0, np.exp(1j * np.pi / 4)]]),
    qp.S: _plain([[1, 0], [0, 1j]]),
    qp.Hadamard: _plain([[2 ** -0.5, 2 ** -0.5], [2 ** -0.5, -(2 ** -0.5)]]),
    qp.PauliX: _plain([[0, 1], [1, 0]]),
    qp.PauliY: _plain([[0, -1j], [1j, 0]]),
    qp.PauliZ: _plain([[1, 0], [0, -1]]),
    qp.CNOT: _plain([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
}


def _gate_matrix(op):
    """The grader's own matrix for each gate. Gates are never asked for their matrices."""
    kind = type(op)
    if kind in (qp.RX, qp.RY, qp.RZ):
        half = float(op.data[0]) / 2
        c, s = float(np.cos(half)), float(np.sin(half))
        if kind is qp.RX:
            return _plain([[c, -1j * s], [-1j * s, c]])
        if kind is qp.RY:
            return _plain([[c, -s], [s, c]])
        return _plain([[complex(c, -s), 0], [0, complex(c, s)]])
    return _FIXED_GATES[kind]


def tape_matrix(tape, num_qubits):
    """The matrix a compiled tape implements on wires 0 to num_qubits-1, every other
    wire starting in |0>. Simulated with the grader's own gate matrices.

    Runs of single-qubit gates on a wire are multiplied together before they are applied,
    and a CNOT is applied as a swap of two slices, which keeps grading fast."""
    order = list(range(num_qubits)) + sorted(
        (w for w in tape.wires.tolist() if w not in range(num_qubits)), key=str
    )
    position = {wire: k for k, wire in enumerate(order)}
    dim = 2 ** num_qubits
    states = _plain(np.zeros((dim,) + (2,) * len(order)))
    for column in range(dim):
        bits = [(column >> (num_qubits - 1 - k)) & 1 for k in range(num_qubits)]
        states[(column, *bits) + (0,) * (len(order) - num_qubits)] = 1.0
    every = [slice(None)] * states.ndim

    def axis_slice(fixed):
        index = list(every)
        for axis, value in fixed.items():
            index[axis] = value
        return tuple(index)

    def apply_single(gate, axis):
        zero, one = states[axis_slice({axis: 0})], states[axis_slice({axis: 1})]
        new_zero = gate[0, 0] * zero + gate[0, 1] * one
        one *= gate[1, 1]
        one += gate[1, 0] * zero
        zero[...] = new_zero

    pending = {}  # wire -> product of the single-qubit gates not applied yet

    def flush(wire):
        gate = pending.pop(wire, None)
        if gate is not None:
            apply_single(gate, 1 + position[wire])

    phase = 1.0 + 0j
    for op in tape.operations:
        kind = type(op)
        if kind is qp.GlobalPhase:
            phase *= complex(np.exp(-1j * float(op.data[0])))
            continue
        wires = op.wires.tolist()
        if len(wires) == 1:
            gate = _gate_matrix(op)
            pending[wires[0]] = gate @ pending[wires[0]] if wires[0] in pending else gate
            continue
        for wire in wires:
            flush(wire)
        axes = [1 + position[w] for w in wires]
        if kind is qp.CNOT:
            low = axis_slice({axes[0]: 1, axes[1]: 0})
            high = axis_slice({axes[0]: 1, axes[1]: 1})
            swapped = states[low].copy()
            states[low] = states[high]
            states[high] = swapped
        else:
            gate = _gate_matrix(op).reshape((2,) * (2 * len(axes)))
            states = np.tensordot(gate, states, axes=(list(range(len(axes), 2 * len(axes))), axes))
            states = np.moveaxis(states, list(range(len(axes))), axes)
    for wire in list(pending):
        flush(wire)
    kept = states.reshape(dim, dim, -1)[:, :, 0]
    return np.array(phase * kept.T, requires_grad=False)


def circuit_matrix(circuit, u_mat):
    """The matrix of `circuit(u_mat)` on wires 0 to n-1, every other wire starting in |0>."""
    num_qubits = int(round(np.log2(len(u_mat))))
    return tape_matrix(compile_circuit(circuit, u_mat), num_qubits)


def baseline_cost(num_qubits):
    """The cost of the 2006 Shannon-decomposition baseline, 44 * (21/16 * 4**n - 3 * 2**(n-1))."""
    return ROTATION_COST * ((21 * 4 ** num_qubits) // 16 - 3 * 2 ** (num_qubits - 1))


def haar_unitary(num_qubits, seed):
    """A Haar-random unitary of dimension 2**num_qubits. You do not need to change this."""
    rng = np.random.default_rng(seed)
    dim = 2 ** num_qubits
    ginibre = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    q_mat, r_mat = np.linalg.qr(ginibre)
    diagonal = np.diag(r_mat)
    return np.array(q_mat * (diagonal / np.abs(diagonal)), requires_grad=False)


# Two pieces of linear algebra you are given. You do not need to change these.
_TOL = 1e-8
_MIXERS = (0.6180339887498949, 1.3027756377319946, 0.2360679774997896, 2.7320508075688772)


def diagonalize_unitary(d_mat):
    """Eigendecomposes a unitary in an orthonormal basis. Returns (v_mat, phases) with

        d_mat == v_mat @ diag(exp(1j * phases)) @ v_mat.conj().T
    """
    herm = d_mat + d_mat.conj().T
    skew = -1j * (d_mat - d_mat.conj().T)
    # herm and skew are Hermitian and commute with d_mat, so an eigenbasis of a generic
    # real combination of the two is an orthonormal eigenbasis of d_mat itself.
    best = None
    for mixer in _MIXERS:
        _, v_mat = np.linalg.eigh(herm + mixer * skew)
        rotated = v_mat.conj().T @ d_mat @ v_mat
        residual = np.abs(rotated - np.diag(np.diag(rotated))).max()
        if best is None or residual < best[0]:
            best = (residual, v_mat, np.angle(np.diag(rotated)))
        if residual < 1e-13:
            break
    return best[1], best[2]


def cs_decomposition(u_mat):
    """Cosine-sine decomposition of a unitary of even dimension 2m. Returns
    (l_0, l_1, theta, r_0, r_1) such that, in m x m blocks,

        u_mat == [[l_0, 0], [0, l_1]] @ [[C, -S], [S, C]] @ [[r_0, 0], [0, r_1]]

    with C = diag(cos(theta)) and S = diag(sin(theta)).
    """
    half = len(u_mat) // 2
    u_00, u_01 = u_mat[:half, :half], u_mat[:half, half:]
    u_10, u_11 = u_mat[half:, :half], u_mat[half:, half:]
    l_0, cosines, r_0 = np.linalg.svd(u_00)
    lower = u_10 @ r_0.conj().T
    sines = np.linalg.norm(lower, axis=0)
    theta = np.arctan2(sines, cosines)
    big_s, big_c = sines > _TOL, cosines > _TOL
    l_1 = _complete_basis(lower / np.where(big_s, sines, 1.0), big_s)
    r_1 = np.where(
        big_s[:, None],
        -(l_0.conj().T @ u_01) / np.where(big_s, sines, 1.0)[:, None],
        (l_1.conj().T @ u_11) / np.where(big_c, cosines, 1.0)[:, None],
    )
    # l_1 and r_1 come from dividing by small sines, so they drift from unitarity; snap
    # each to the nearest unitary so the drift is not amplified by a deep recursion.
    return l_0, _nearest_unitary(l_1), theta, r_0, _nearest_unitary(r_1)


def _nearest_unitary(mat):
    """The unitary closest to `mat` in Frobenius norm (its polar factor)."""
    left, _, right = np.linalg.svd(mat)
    return left @ right


def _complete_basis(partial, mask):
    """Fills the columns of `partial` where `mask` is False with an orthonormal completion."""
    missing = int((~mask).sum())
    if missing == 0:
        return partial
    good = partial[:, mask]
    extra, _, _ = np.linalg.svd(np.eye(len(partial)) - good @ good.conj().T)
    out = np.array(partial, dtype=complex)
    out[:, ~mask] = extra[:, :missing]
    return out


def submission_circ(u_mat):
    """Queues a circuit equal to u_mat to within ATOL, global phase included, at low cost.

    Args:
        u_mat (np.ndarray): A 2**n x 2**n unitary matrix, with n in TEST_SIZES. It is
            Haar-random, so you may assume no special structure whatsoever.

    Returns:
        None. The gates you queue on wires 0 to n-1 are the answer. Auxiliary wires are
        allowed, up to MAX_TOTAL_WIRES in total, but each one doubles your cost.
    """


    # Put your code here #

    # ===================================================================
    # THE PLAN IN ONE PARAGRAPH
    # ===================================================================
    # Every gate below costs 0 except RY and RZ (44 each). So the goal is
    # to use as few rotations as possible. An n-qubit unitary has 4**n
    # real numbers in it (one of them is the global phase, which is free
    # with qp.GlobalPhase). One rotation can carry only one real number,
    # so no circuit can do better than 4**n - 1 rotations. This solution
    # reaches exactly 4**n - 1:
    #
    #     n = 2: 15 rotations   (baseline 15,   saving  0.0%)
    #     n = 3: 63 rotations   (baseline 72,   saving 12.5%)
    #     n = 4: 255 rotations  (baseline 312,  saving 18.3%)
    #     n = 5: 1023 rotations (baseline 1296, saving 21.1%)
    #
    # How it works, in 3 steps:
    #   1. Split u_mat again and again with the cosine-sine decomposition
    #      (cs_decomposition, given in the template). In the end, u_mat
    #      becomes a list of "uniformly controlled one-qubit gates": on one
    #      target wire, a 2x2 gate that depends on the state of all the
    #      other wires.
    #   2. Build each of those gates with only 2 layers of rotations
    #      (an RZ layer and an RY layer). A full 2x2 gate needs a third RZ
    #      layer and a phase. We do NOT build those. They form a diagonal
    #      matrix, and we pass ("push") that diagonal to the next gate,
    #      which simply absorbs it into its own 2x2 blocks. This is where
    #      the saving comes from: no rotation is wasted.
    #   3. After the last gate, one diagonal is left over. We build it at
    #      the end with 2**n - 1 rotations and one free GlobalPhase.
    #
    # Count: there are 2**n - 1 gates in step 1, each costing 2 layers of
    # 2**(n-1) rotations. That is (2**n - 1) * 2**n. Step 3 adds 2**n - 1.
    # Total: (2**n - 1) * (2**n + 1) = 4**n - 1.
    #
    # Wire convention (same as PennyLane): wire 0 is the most significant
    # bit of a basis-state index. No auxiliary wires are used, so the cost
    # is never doubled.

    u_mat = np.array(u_mat, dtype=complex, requires_grad=False)
    n = int(round(np.log2(len(u_mat))))

    # -------------------------------------------------------------------
    # Small helper: the 2x2 matrices of RY and RZ, in PennyLane's form.
    # -------------------------------------------------------------------
    def ry_matrix(angle):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)

    def rz_matrix(angle):
        return np.array([[np.exp(-0.5j * angle), 0], [0, np.exp(0.5j * angle)]])

    # -------------------------------------------------------------------
    # Step 1: cut u_mat into uniformly controlled one-qubit gates.
    # -------------------------------------------------------------------
    # A "uniformly controlled" gate is a list of blocks. Block number c is
    # the gate to use when the control wires are in basis state c.
    #
    # split(blocks, k) takes a uniformly controlled gate whose controls are
    # wires 0..k-1 and whose blocks act on wires k..n-1. It returns a list
    # of (target_wire, blocks_2x2) in TIME ORDER (first item runs first).
    # In each item, the controls are all the other wires, in wire order.
    def split(blocks, k):
        if k == n - 1:
            # Only one target wire is left (wire n-1). Each block is a
            # 2x2 gate already, and the controls are wires 0..n-2. Done.
            return [(n - 1, blocks)]

        half = blocks.shape[1] // 2
        left, right, cs_blocks = [], [], []
        for block in blocks:
            # The cosine-sine decomposition, with wire k as the "top" wire:
            #   block = [l_0 (+) l_1] @ CS(theta) @ [r_0 (+) r_1]
            # "(+)" means block-diagonal: l_0 is used when wire k is 0,
            # l_1 when wire k is 1.
            l_0, l_1, theta, r_0, r_1 = cs_decomposition(block)
            # The right part runs first. It is a uniformly controlled gate
            # with one more control (wire k), acting on wires k+1..n-1.
            right += [r_0, r_1]
            left += [l_0, l_1]
            # CS(theta) = [[C, -S], [S, C]] turns wire k by RY(2*theta_i),
            # where i is the state of wires k+1..n-1. So it is a uniformly
            # controlled RY on wire k.
            cs_blocks += [ry_matrix(2 * angle) for angle in theta]

        # Order of the CS blocks: control state = (wires 0..k-1, then wires
        # k+1..n-1), most significant first. That is the order we built.
        cs_gate = (k, np.array(cs_blocks))
        return (split(np.array(right), k + 1) + [cs_gate]
                + split(np.array(left), k + 1))

    gates = split(u_mat[None, :, :], 0)

    # -------------------------------------------------------------------
    # Uniformly controlled rotation, built from plain rotations and CNOTs.
    # -------------------------------------------------------------------
    # uc_rotation(gate, angles, controls, target) applies gate(angles[c])
    # to the target wire when the controls are in state c. It uses exactly
    # len(angles) rotations (the CNOTs are free).
    #
    # The trick: a CNOT flips the target, and flipping both sides of an
    # RY or RZ turns its angle into minus that angle (X R(a) X = R(-a)).
    # So, with the first control wire c0:
    #     R(b), then CNOT(c0 -> target), then R(a), then CNOT again
    # gives R(a + b) when c0 = 0, and R(b - a) when c0 = 1.
    # We pick b = (theta_0 + theta_1)/2 and a = (theta_0 - theta_1)/2 to
    # hit both angles, and repeat the same idea for the other controls.
    def uc_rotation(gate, angles, controls, target):
        if not controls:
            gate(float(angles[0]), wires=target)
            return
        half = len(angles) // 2
        theta_0, theta_1 = angles[:half], angles[half:]  # c0 = 0, c0 = 1
        uc_rotation(gate, (theta_0 + theta_1) / 2, controls[1:], target)
        qp.CNOT(wires=[controls[0], target])
        uc_rotation(gate, (theta_0 - theta_1) / 2, controls[1:], target)
        qp.CNOT(wires=[controls[0], target])

    # -------------------------------------------------------------------
    # Moving a diagonal between "list of 2**n phases" and "pairs per gate".
    # -------------------------------------------------------------------
    # A diagonal matrix is stored as its 2**n phases (angles). For a gate on
    # target wire t, we need them as pairs: (phase with t = 0, phase with
    # t = 1) for every state of the other wires, in wire order.
    def phases_to_pairs(phases, t):
        tensor = phases.reshape((2,) * n)
        return np.moveaxis(tensor, t, -1).reshape(-1, 2)

    def pairs_to_phases(pairs, t):
        tensor = pairs.reshape((2,) * (n - 1) + (2,))
        return np.moveaxis(tensor, -1, t).reshape(-1)

    # -------------------------------------------------------------------
    # Step 2: build each gate with 2 rotation layers, pushing the rest on.
    # -------------------------------------------------------------------
    # "carry" is the diagonal that is still owed. It starts as nothing
    # (all phases 0). Because it acts BEFORE the next gate, the next gate
    # can absorb it: block @ diag(e^{i*p0}, e^{i*p1}) is still a 2x2 block.
    carry = np.zeros(2 ** n)
    for target, blocks in gates:
        controls = [w for w in range(n) if w != target]
        pairs = phases_to_pairs(carry, target)

        rz_angles, ry_angles, new_pairs = [], [], []
        for block, (p_0, p_1) in zip(blocks, pairs):
            # Absorb the owed diagonal into this block.
            u = block @ np.diag([np.exp(1j * p_0), np.exp(1j * p_1)])

            # Write u = (diagonal) @ RY(beta) @ RZ(gamma).
            # Any 2x2 unitary can be written this way (it is the usual
            # Z-Y-Z form, with the last Z and the phase kept as a
            # diagonal). |u[0,0]| = cos(beta/2) and |u[1,0]| = sin(beta/2).
            beta = 2 * np.arctan2(abs(u[1, 0]), abs(u[0, 0]))
            # gamma lines up the phases inside each row. In row 1,
            # u[1,0] and u[1,1] must have phases that differ by gamma, so
            # gamma = angle(u[1,1]) - angle(u[1,0]). When an entry is
            # (almost) 0, any gamma works, because the diagonal takes up
            # the slack, so we use 0.
            if abs(u[1, 0]) > 1e-12 and abs(u[1, 1]) > 1e-12:
                gamma = np.angle(u[1, 1]) - np.angle(u[1, 0])
            else:
                gamma = 0.0
            # The part we do not build: diag = u @ (RY(beta) RZ(gamma))^-1.
            # It is diagonal (up to rounding), so keep its 2 phases.
            rest = u @ (ry_matrix(beta) @ rz_matrix(gamma)).conj().T
            rz_angles.append(gamma)
            ry_angles.append(beta)
            new_pairs.append([np.angle(rest[0, 0]), np.angle(rest[1, 1])])

        # Build RZ first (it acts first), then RY. 2 * 2**(n-1) rotations.
        uc_rotation(qp.RZ, np.array(rz_angles), controls, target)
        uc_rotation(qp.RY, np.array(ry_angles), controls, target)
        # The leftover diagonal is now owed to the next gate.
        carry = pairs_to_phases(np.array(new_pairs), target)

    # -------------------------------------------------------------------
    # Step 3: build the last leftover diagonal (2**n - 1 rotations).
    # -------------------------------------------------------------------
    # Peel off one wire at a time, starting from the last one. For each
    # state of the wires before it:
    #     diag(e^{i*p0}, e^{i*p1}) = e^{i*(p0+p1)/2} * RZ(p1 - p0)
    # The RZ part is a uniformly controlled RZ. The e^{i*(p0+p1)/2} part is
    # a diagonal on one wire fewer, so we repeat. At the end only one
    # number is left: the global phase, which costs nothing.
    phases = carry
    for target in range(n - 1, -1, -1):
        pairs = phases.reshape(-1, 2)  # last remaining wire is "target"
        uc_rotation(qp.RZ, pairs[:, 1] - pairs[:, 0], list(range(target)), target)
        phases = pairs.mean(axis=1)
    # qp.GlobalPhase(phi) multiplies by e^{-i*phi}, so pass minus the phase.
    qp.GlobalPhase(-float(phases[0]), wires=0)


# These functions are responsible for testing the solution.
def _measure(seed, num_samples):
    """Mean cost and auxiliary wires per size, and the largest error. Raises ValueError on
    a circuit the grader cannot accept (illegal gate, too many gates, too many wires)."""
    costs, aux_by_size, max_error = [], [], 0.0
    for num_qubits in TEST_SIZES:
        total, size_aux = 0, 0
        for sample in range(num_samples):
            sample_seed = seed + 1000 * num_qubits + sample
            try:
                tape = compile_circuit(submission_circ, haar_unitary(num_qubits, sample_seed))
            except IllegalGateError as exc:
                raise ValueError(f"Illegal gate. {exc}") from None
            if len(tape.operations) > MAX_GATES:
                raise ValueError(
                    f"Too many gates: {len(tape.operations):,} at {num_qubits} qubits, and "
                    f"the limit is {MAX_GATES:,}."
                )
            total_wires, aux_wires = wire_usage(tape, num_qubits)
            if total_wires > MAX_TOTAL_WIRES:  # rejected, and never simulated
                raise ValueError(
                    f"Too many wires: {total_wires} at {num_qubits} qubits, and the limit is "
                    f"{MAX_TOTAL_WIRES}."
                )
            size_aux = max(size_aux, aux_wires)
            total += tape_cost(tape, num_qubits)
            u_mat = haar_unitary(num_qubits, sample_seed)
            matrix = tape_matrix(tape, num_qubits)
            if not np.all(np.isfinite(matrix)):
                raise ValueError(
                    f"Not accurate: the matrix of your circuit at {num_qubits} qubits has NaN "
                    "or infinite entries. Check your rotation angles."
                )
            max_error = max(max_error, float(np.abs(matrix - u_mat).max()))
        costs.append(total / num_samples)
        aux_by_size.append(size_aux)
    return costs, aux_by_size, max_error


def _percent(value):
    """A percentage rounded down to one decimal, so the display never overstates a saving."""
    return f"{np.floor(10 * value) / 10:.1f}%"


def _shown(saving, cost, base):
    """A saving for display; a circuit at or past twice the baseline shows its multiple."""
    return _percent(saving) if saving > -100 else f"none, {cost / base:.1f}x the baseline"


def run(test_case_input: str) -> str:
    seed, num_samples = json.loads(test_case_input)
    try:
        costs, aux_by_size, max_error = _measure(seed, num_samples)
    except ValueError as exc:
        return json.dumps({"grade": "None", "reason": str(exc)})

    baseline = [baseline_cost(n) for n in TEST_SIZES]
    savings = [100 * (1 - c / b) for c, b in zip(costs, baseline)]
    saving = savings[-1]
    over = [(n, c, b, a) for n, c, b, a in zip(TEST_SIZES, costs, baseline, aux_by_size)
            if c > b]
    shrinks = [i for i in range(1, len(TEST_SIZES)) if savings[i] < savings[i - 1] - 1e-9]
    if max_error > ATOL:
        reason = (f"Not accurate: the largest entrywise error is {max_error:.1e}, above "
                  f"{ATOL:.0e}. Check the global phase, and that every auxiliary wire comes "
                  "back to |0>.")
    elif over:
        n, c, b, a = over[0]
        reason = f"Over the baseline at {n} qubits: cost {c:,.0f} against {b:,}."
        if a:
            reason += f" Your {a} auxiliary wire(s) multiply the cost by {AUX_WIRE_FACTOR ** a}."
    elif shrinks:
        i = shrinks[0]
        small, large = TEST_SIZES[i - 1], TEST_SIZES[i]
        reason = (f"Does not scale: you save {savings[i - 1]:.2f}% at {small} qubits but only "
                  f"{savings[i]:.2f}% at {large}. Your cost grows by a factor of "
                  f"{costs[i] / costs[i - 1]:.3f} from {small} to {large} qubits, and the "
                  f"baseline's by {baseline[i] / baseline[i - 1]:.3f}.")
    else:
        reason = None

    valid = reason is None
    reached = [g for g, need in GRADES.items() if valid and saving >= need]
    grade = max(reached, key=GRADES.get) if reached else "None"
    if valid and not reached:
        reason = (f"Valid, but below Bronze: it saves {_percent(saving)} against the baseline "
                  f"at {TEST_SIZES[-1]} qubits.")
    report = {"grade": grade}
    if reason:
        report["reason"] = reason
    accurate = max_error <= ATOL
    report["saving_at_%d_qubits" % TEST_SIZES[-1]] = (
        _shown(saving, costs[-1], baseline[-1]) if accurate
        else "not graded, the circuit is not accurate"
    )
    better = [(g, need) for g, need in GRADES.items() if need > saving]
    if better and valid:
        nxt, need = min(better, key=lambda item: item[1])
        report["next_grade"] = f"{nxt} needs {need:g}%"
    if accurate:
        report["saving_by_size"] = [_shown(s, c, b) for s, c, b in zip(savings, costs, baseline)]
    report["cost"] = [round(c, 1) if c % 1 else int(c) for c in costs]
    report["baseline"] = baseline
    report["max_error"] = f"{max_error:.1e}"
    report["aux_wires"] = max(aux_by_size)
    return json.dumps(report)


def check(solution_output: str, expected_output: str) -> None:
    report = json.loads(solution_output)
    required = json.loads(expected_output)["required_grade"]
    ranks = {"None": -1, **{g: i for i, g in enumerate(sorted(GRADES, key=GRADES.get))}}
    grade = report["grade"]
    if grade == "None":
        raise AssertionError(f"{required} needed, and your circuit has no grade. "
                             + report["reason"])
    key = "saving_at_%d_qubits" % TEST_SIZES[-1]
    assert ranks[grade] >= ranks[required], (
        f"{required} needed, you reached {grade}: you save {report[key]} against the "
        f"baseline at {TEST_SIZES[-1]} qubits, and {required} needs {GRADES[required]:g}%."
    )


# These are the public test cases
test_cases = [
    ('[2026, 2]', '{"required_grade": "Gold"}'),
    ('[7, 2]', '{"required_grade": "Gold"}')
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
