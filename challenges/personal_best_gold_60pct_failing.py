# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""QHack 2026, Group 3, Problem 8: Personal Best (Gold). STUDY FILE, NOT A SUBMISSION.

STATUS: FAILS THE GRADER ON PURPOSE. This file does not replace
personal_best_gold.py, which is the real answer and reaches Silver.

Summary of all the exploration (2026-10-23)
===========================================
BLUF: No honest method found beats a graded cost of 22,809 at 5 qubits.
The lowest graded cost found is the rotations-only circuit in
personal_best_gold.py: 45,012 at 5 qubits, 0 extra wires, Silver (21.0%).
The only thing that reached "Gold" was a trick that fools the local
grader (Q7 below). It builds no circuit, so it is not a solution.

Q1. Does the T-gate plan (table lookup + phase gradient) reach Gold?
    No. It is built and checked below (study_circ). The circuit is exact,
    but at 5 qubits it needs 104 wires (the limit is 8) and 206,855 gates
    (the limit is 100,000). Raw cost 34,466; graded cost about 2.2e34.

Q2. Can more wires reach Gold (6, 7, 9 or 20 wires in total)?
    No. Each extra wire doubles the graded cost, so it halves the raw
    cost you may spend. The counting lower bound (counting_lower_bound)
    is a LOWER bound only, and it is rough:

      wires  extra  raw cost allowed  lower bound raw  lower bound graded
          5      0            22,809            2,201               2,201
          6      1            11,404            1,832               3,664
          7      2             5,702            1,568               6,272
          8      3             2,851            1,370              10,960
          9      4             1,425            1,216              19,451
         10      5               712            1,092              34,947
         20     15                 0              530          17,376,591

    - 5 to 8 wires: the bound does not rule Gold out, but no method we
      know comes close. The best known is still 45,012.
    - 9 wires: the bound is just under the budget, but a circuit would
      have to be within about 17% of the bound. The grader also rejects
      more than 8 wires.
    - 10 or more wires: ruled out by the bound (if the rough bound
      holds). At 20 wires the budget is under 1 T gate.

Q3. Can it be done on 4 wires (fewer than the 5 data wires)?
    No. The grader always counts the 5 data wires, and a random 5-qubit
    unitary must touch all 5. The cost multiplier cannot go below
    2**0 = 1, which the current answer already has. The 4-qubit test
    case does not decide the grade: only the 5-qubit saving does.

Q4. What does a 9-wire circuit really cost?
    Every known method that fits in 4 extra wires still needs 1023
    rotations (one per real number), so raw 45,012 x 16 = 720,192 graded.
    The phase gradient cannot fit: even a 1-bit version needs 6 extra
    wires. So 9 wires is about 32 times over the Gold limit.

Q5. Can we approximate first (say within 10%) and then correct?
    No. The fix U W^dagger is close to the identity, but it still has 1023
    independent real numbers. Each rotation costs 44 whatever its angle,
    so the fix alone costs 45,012. Getting within 10% gives only about
    3.3 bits of the 22 to 27 bits each number needs. Small angles do not
    need fewer T gates either (gridsynth, measured: 60, 64, 56 and 58 T for
    angles 2.3, 0.3, 0.03 and 0.003; gridsynth caches results, so these
    counts may be slightly off). Known two-stage methods do not fit:
    - Solovay-Kitaev: about 6,000 to 7,000 T per rotation in our run
      (its accuracy was not checked).
    - Mixing (Campbell, Hastings): gives a random mix of circuits, but
      the grader checks one fixed matrix.
    - Repeat-until-success and fallback: need measurements. The 44 per
      rotation already is their price.
    - Coarse pi/4 part + fine rotation: the fine part still costs 44.

Q6. Can a classical heuristic leave a smaller job for the quantum part?
    No. The current answer is already a hybrid: the cosine-sine split, the
    diagonal pushing and all 1023 angles are classical. The grader takes
    one fixed circuit with no measurements, so there is no feedback loop.
    The circuit has exactly 1023 parameters for a 1023-dimension target,
    so fixing any angle to a cheap value loses a dimension that must be
    paid back with about 22 bits of discrete choices. A rough count says
    free Clifford choices cannot pay for it, so Gold needs a circuit that
    is mostly T gates. Searching for one is a huge search. Our
    understanding (not checked against current papers) is that Clifford+T
    search tools reach 1e-3 to 1e-6 on 2 or 3 qubits, not 1e-8 on 5
    qubits in seconds.

Q7. Creative ideas: other gates, or "pre-fill the matrix with the answer"?
    - Pre-filling the answer DOES fool the local grader. In a scratch copy,
      submission_circ queued no gates and replaced the grader's simulator
      (global tape_matrix) with one that returns u_mat. The grader said:
        {"grade": "Gold", "saving_at_5_qubits": "100.0%",
         "cost": [0, 0, 0, 0], "max_error": "0.0e+00", "aux_wires": 0}
      It works because _measure() looks up tape_matrix, tape_cost and
      GATE_COSTS by name after submission_circ has run. It is NOT a
      solution: the circuit is empty. The Salary Cap and Same Kit templates
      guard against this, so the real platform may too. It is not used in
      any file in this repo.
    - Free GlobalPhase: holds 1 real number of the 1024. Already used.
    - Angles that are multiples of pi/4: exact for 1 T or less, but a
      random unitary almost never has them.
    - Other PennyLane gates (PhaseShift, CRZ, MultiRZ, PauliRot,
      DiagonalQubitUnitary, QubitUnitary, controlled GlobalPhase, ...):
      all decompose to rotations at 44 per real number.
    - Gridsynth per rotation: about 95 T each, worse than 44.
    - Catalyst states, Hamming-weight phasing: save T only when many
      angles are the same. Haar-random angles are all different.
    - Extra wires with a data wire's label (for example 0.0 for 0): they
      count as that data wire, so nothing is gained.
    - Keeping only the part where the extra wires are back in |0>: the
      grader does not scale that part up, so nothing is gained.
    - Precomputing answers for known seeds: the hidden seeds are different,
      and a precomputed circuit still costs the same.
    - Mid-circuit measurement: not allowed by the grader.

Bug found on the way: PennyLane 0.45.1 clifford_t_decomposition with
method="gridsynth" fails silently at eps = 1e-8 and below. It returns about
30 T, but the true error is near 1e-3. It is correct at 1e-4 and 1e-6.

What this file is
=================
It builds the "table lookup + phase gradient" idea for Gold, so you can see
it work and see what it costs. The idea is to replace each 44-cost rotation
with T gates (cost 1 each):

1. Same skeleton as personal_best_gold.py. The cosine-sine split gives
   2**n - 1 uniformly controlled gates. Each one is a phase group and then
   a Y group. A Y group is a phase group with free S and H gates around it.
2. A phase-gradient register of b wires holds sum_k e^(2 pi i k / 2**b)|k>.
   It is built once at the start and taken apart once at the end.
3. Each group of angles is done like this:
   - A table lookup (unary iteration) reads the control wires and writes
     the angle for that control state as a b-bit number onto b angle wires.
     The lookup is switched on by the target wire, so it writes 0 when the
     target is 0. This replaces the "controlled adder" in the plan with an
     adder that has no control, which is cheaper.
   - An adder adds the angle wires into the phase-gradient register. The
     register does not change, but the state picks up the phase. This is
     "phase kickback".
   - The same lookup runs again to erase the angle wires.
4. The final diagonal is done the same way, with groups of 2**(n-1), ...,
   2, 1 angles.

A phase group here is a uniformly controlled PHASE gate diag(1, e^(i phi)),
not an RZ. The two differ by a phase that depends only on the control
wires, and the skeleton pushes that phase into the next gate for free.

Every AND gate (used by the lookup and the adder) costs 4 T to make and 4 T
to undo. The cheaper undo uses a mid-circuit measurement, which the grader
does not allow.

Why it fails the grader (the numbers from the report below)
===========================================================
- Wires. At 5 qubits with b = 32 it needs 5 data wires + 32 angle wires
  + 32 gradient wires + 31 carry wires + 4 lookup wires = 104 wires. The
  grader allows 8 in total and rejects the circuit without running it.
- Cost. Each extra wire doubles the cost. 99 extra wires multiply it by
  2**99, so the graded cost is about 2.2e34.
- Even the raw cost (no doubling) misses Gold. At 5 qubits it is 34,466
  (58 rotations for the gradient register + 31,914 T). Gold needs 22,809
  or less. The rotation-only answer in personal_best_gold.py costs 45,012.
- Each 16-angle group costs 488 T, not the 260 T in the plan:
    lookup  2**4 - 1 = 15 AND pairs x 8 T = 120 T, done twice = 240 T
    adder   31 AND pairs x 8 T = 248 T
  Both parts cost twice the plan's figure because each AND is undone with
  4 T and not with a free measurement.
- Size. At 5 qubits the circuit has 206,855 gates. The limit is 100,000.

Measured report (uv run, about 50 s for the whole report)
-------------------------------------------------------
  n  wires  aux  rotations      T      raw cost  baseline  Gold needs <=
  2     98   96         58    2098         4,650       660           264
  3    100   97         58    4954         7,506     3,168         1,267
  4    102   98         58   11970        14,522    13,728         5,491
  5    104   99         58   31914        34,466    57,024        22,809

What the checks show
====================
- At small sizes (n = 2 and 3, b = 4) the circuit is simulated. It matches
  the skeleton with the angles rounded to b bits to under 1e-13 (2.3e-14
  and 5.5e-14). All the extra wires come back to |0>. So the machinery is
  correct.
- The error against u_mat comes only from rounding each angle to b bits.
  It is at most pi / 2**b per angle, about 7e-10 for b = 32. For the
  whole 5-qubit circuit with b = 32 (computed in NumPy with plan_matrix,
  4 samples from the public seeds) the largest entry error is 1.4e-9 to
  1.6e-9. That is under the 1e-8 limit, so accuracy is NOT a reason this
  fails. Wires and cost are.
- The smallest b that meets 1e-8 at 5 qubits is 30 (6.1e-9). b = 29
  gives 1.3e-8 and fails.

Can more qubits reach Gold? (alternatives, measured by the report)
=================================================================
BLUF: No alternative found here beats a graded cost of 22,809 at 5 qubits.
The best valid answer is still A, rotations only, at 45,012 (Silver).

The budget. Each extra wire halves the raw cost you may spend:

  aux  wires  raw cost allowed  counting lower bound (raw / graded)
    0      5            22,809              2,201 /  2,201
    1      6            11,404              1,832 /  3,664
    2      7             5,702              1,568 /  6,272
    3      8             2,851              1,370 / 10,960

So an extra wire pays off only if it cuts the raw cost by more than half.
The counting bound (counting_lower_bound) is rough (it ignores the constant
in the size of the covering net) and it is a LOWER bound only. It says no
circuit can have fewer than about 2,200 T on 5 wires. That leaves room
under the 22,809 budget, so the bound does not rule Gold out. But it does
not say that such a circuit exists, or how to find one. No method I know
of gets near it without many extra wires or measurements. That last point
is NOT checked against the current literature. The closest work I know is
Low, Kliuchnikov and Schaeffer, "Trading T gates for dirty qubits in state
preparation and unitary synthesis", arXiv:1812.00954 (Quantum 8, 1375,
2024). Its exact T-count formulas were not checked for this file.

  name                                aux   raw cost   graded cost  why it fails
  A rotations only (gold.py)            0     45,012        45,012  Silver only
  B phase gradient, b = 32, no meas.   99     34,466       2.2e+34  wires
  B phase gradient, b = 30, no meas.   93     33,218       3.3e+32  wires
  C pasted plan, b = 32, with meas.    99     14,684       9.3e+33  wires, meas.
  C pasted plan, b = 30, with meas.    93     13,972       1.4e+32  wires, meas.
  D gridsynth for each rotation         0    ~97,000       ~97,000  worse than A

- B is built and counted in this file (study_circ). It needs about 3b
  extra wires. The phase-gradient register needs b wires for b-bit angles,
  and b must be at least 30 for the accuracy. That is far over 3.
- C is an estimate (pasted_plan_estimate) of the plan as pasted, with
  free measurement-based uncompute. Its raw cost would beat Gold with 0
  extra wires, but it needs 93 or more, and the grader allows no
  measurements.
- D needs no extra wires. Each rotation becomes its own Clifford+T
  sequence of about 3 log2(1/eps) T. About 1023 errors add up, so each
  rotation needs eps of about 3e-10, which is about 95 T. That is more than
  the 44 a rotation is charged. Measured with PennyLane: 40 T at 1e-4 and
  56 T at 1e-6, close to 3 log2(1/eps).
  WARNING: PennyLane 0.45.1 gridsynth fails silently at eps = 1e-8 and
  below. It returns about 30 T, but the true error is near 1e-3.
- Ideas that do not apply to Haar-random input: Hamming-weight phasing and
  catalyst states save T gates only when many rotations share one angle.
  Here every angle is different. Repeat-until-success circuits need
  measurements, and the 44 per rotation already is their price.

Run it with:  uv run python challenges/personal_best_gold_60pct_failing.py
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


# ---------------------------------------------------------------------------------------
# Everything above this line is copied unchanged from the challenge template. Everything
# below is the study circuit.
# ---------------------------------------------------------------------------------------

# Number of bits per angle. 32 bits gives an angle error of at most pi / 2**32 (7e-10).
ANGLE_BITS = 32


# -----------------------------------------------------------------------
# Part 1: the classical plan (the same skeleton as personal_best_gold.py)
# -----------------------------------------------------------------------
# The plan is a list of steps on the data wires, in time order:
#   ("S", wire), ("Sdag", wire), ("H", wire)          free Clifford gates
#   ("phase", target, controls, angles)               uniformly controlled
#        phase gate: when the controls are in state c and the target is 1,
#        multiply by e^(i * angles[c]). Nothing happens when the target is 0.
#   ("global", phi)                                    multiply by e^(i*phi)
def make_plan(u_mat):
    u_mat = np.array(u_mat, dtype=complex, requires_grad=False)
    n = int(round(np.log2(len(u_mat))))

    def ry_matrix(angle):
        c, s = np.cos(angle / 2), np.sin(angle / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)

    def phase_matrix(angle):
        return np.diag([1, np.exp(1j * angle)])

    # Step 1: cut u_mat into uniformly controlled one-qubit gates. Same as
    # split() in personal_best_gold.py.
    def split(blocks, k):
        if k == n - 1:
            return [(n - 1, blocks)]
        left, right, cs_blocks = [], [], []
        for block in blocks:
            l_0, l_1, theta, r_0, r_1 = cs_decomposition(block)
            right += [r_0, r_1]
            left += [l_0, l_1]
            cs_blocks += [ry_matrix(2 * angle) for angle in theta]
        return (split(np.array(right), k + 1) + [(k, np.array(cs_blocks))]
                + split(np.array(left), k + 1))

    def phases_to_pairs(phases, t):
        return np.moveaxis(phases.reshape((2,) * n), t, -1).reshape(-1, 2)

    def pairs_to_phases(pairs, t):
        return np.moveaxis(pairs.reshape((2,) * (n - 1) + (2,)), -1, t).reshape(-1)

    # Step 2: write each 2x2 block as  u = (diagonal) @ Y(beta) @ P(gamma),
    # where P(gamma) = diag(1, e^(i gamma)) and Y(beta) = S H P(beta) H S^dag.
    # Y(beta) is RY(beta) times the phase e^(i beta / 2). Both P and Y are
    # phase groups, which is what the lookup + adder can build. The diagonal
    # is pushed into the next gate, as before.
    plan = []
    carry = np.zeros(2 ** n)
    for target, blocks in split(u_mat[None, :, :], 0):
        controls = [w for w in range(n) if w != target]
        p_angles, y_angles, new_pairs = [], [], []
        for block, (p_0, p_1) in zip(blocks, phases_to_pairs(carry, target)):
            u = block @ np.diag([np.exp(1j * p_0), np.exp(1j * p_1)])
            beta = 2 * np.arctan2(abs(u[1, 0]), abs(u[0, 0]))
            if abs(u[1, 0]) > 1e-12 and abs(u[1, 1]) > 1e-12:
                gamma = np.angle(u[1, 1]) - np.angle(u[1, 0])
            else:
                gamma = 0.0
            y_mat = np.exp(0.5j * beta) * ry_matrix(beta)
            rest = u @ (y_mat @ phase_matrix(gamma)).conj().T
            p_angles.append(gamma)
            y_angles.append(beta)
            new_pairs.append([np.angle(rest[0, 0]), np.angle(rest[1, 1])])
        plan.append(("phase", target, controls, np.array(p_angles)))
        # Y(beta) = S H P(beta) H S^dag. S^dag acts first.
        plan += [("Sdag", target), ("H", target)]
        plan.append(("phase", target, controls, np.array(y_angles)))
        plan += [("H", target), ("S", target)]
        carry = pairs_to_phases(np.array(new_pairs), target)

    # Step 3: the last diagonal. diag(e^(i p0), e^(i p1)) = e^(i p0) P(p1 - p0).
    # The e^(i p0) part is a diagonal on one wire fewer, so repeat.
    phases = carry
    for target in range(n - 1, -1, -1):
        pairs = phases.reshape(-1, 2)
        plan.append(("phase", target, list(range(target)), pairs[:, 1] - pairs[:, 0]))
        phases = pairs[:, 0]
    plan.append(("global", float(phases[0])))
    return n, plan


def round_angles(angles, bits):
    """The b-bit integers the lookup writes. Adding x into the gradient
    register multiplies by e^(-2 pi i x / 2**b), so x = -angle * 2**b / (2 pi)."""
    size = 2 ** bits
    return [int(round(-float(a) * size / (2 * np.pi))) % size for a in angles]


def plan_matrix(n, plan, bits=None):
    """The matrix of a plan, in plain NumPy. With `bits`, every angle is first
    rounded to b bits, which is exactly what the quantum circuit builds."""
    dim = 2 ** n
    one_qubit = {"S": np.diag([1, 1j]), "Sdag": np.diag([1, -1j]),
                 "H": np.array([[1, 1], [1, -1]]) / np.sqrt(2)}
    total = np.eye(dim, dtype=complex)
    for step in plan:
        if step[0] == "global":
            total = np.exp(1j * step[1]) * total
            continue
        if step[0] == "phase":
            _, target, controls, angles = step
            if bits is not None:
                angles = [-2 * np.pi * x / 2 ** bits for x in round_angles(angles, bits)]
            diag = np.ones(dim, dtype=complex)
            for index in range(dim):
                bit = [(index >> (n - 1 - w)) & 1 for w in range(n)]
                if bit[target]:
                    c = int("".join(str(bit[w]) for w in controls) or "0", 2)
                    diag[index] = np.exp(1j * angles[c])
            total = np.diag(diag) @ total
            continue
        gate = np.kron(np.kron(np.eye(2 ** step[1]), one_qubit[step[0]]),
                       np.eye(2 ** (n - 1 - step[1])))
        total = gate @ total
    return total


# -----------------------------------------------------------------------
# Part 2: the quantum building blocks. Only gates from the grader's set
# are used, so qp.decompose leaves them alone and the counts are exact.
# -----------------------------------------------------------------------
def t_dag(wire):
    """T^dagger = T S Z exactly. Costs 1 T (qp.adjoint(qp.T) would cost 44)."""
    qp.T(wire)
    qp.S(wire)
    qp.Z(wire)


def s_dag(wire):
    """S^dagger = S Z exactly. Free."""
    qp.S(wire)
    qp.Z(wire)


def _and_phases(x, y, out, inverse):
    """4 T gates that give the phase pattern of a CCZ times a CS^dagger.
    The phase on wire values (a, b, t) is
        e^(i pi/4 (t - (a xor t) - (b xor t) + (a xor b xor t))),
    which equals e^(i pi a b t) * e^(-i pi a b / 2)."""
    plus = t_dag if inverse else qp.T
    minus = qp.T if inverse else t_dag
    plus(out)                                  # phase on t
    qp.CNOT([out, x])
    qp.CNOT([out, y])
    minus(x)                                   # phase on a xor t
    minus(y)                                   # phase on b xor t
    qp.CNOT([x, out])
    qp.CNOT([y, out])
    plus(out)                                  # phase on a xor b xor t
    qp.CNOT([y, out])
    qp.CNOT([x, out])
    qp.CNOT([out, y])
    qp.CNOT([out, x])


def and_compute(x, y, out):
    """out = x AND y, for `out` in |0>. 4 T gates, exact (no leftover phase)."""
    qp.Hadamard(out)
    _and_phases(x, y, out, inverse=False)
    qp.Hadamard(out)
    qp.S(out)  # cancels the CS^dagger part


def and_uncompute(x, y, out):
    """The exact inverse of and_compute: out goes from x AND y back to 0. 4 T.
    With a measurement this could cost 0 T, but the grader allows none."""
    s_dag(out)
    qp.Hadamard(out)
    _and_phases(x, y, out, inverse=True)
    qp.Hadamard(out)


def table_lookup(enable, controls, table, out_wires, level_wires):
    """Unary iteration. When `enable` is 1, XORs table[c] onto out_wires, where c
    is the state of `controls` (first control = most significant bit). When
    `enable` is 0, nothing changes. Running it twice undoes it.

    It walks a binary tree over the control bits. At each node one AND gate
    makes a flag "parent flag AND this bit is 0". A CNOT from the parent flag
    turns it into "parent flag AND this bit is 1". So each node needs only one
    AND pair: 2**k - 1 pairs for k controls, 8 T each."""
    bits = len(out_wires)

    def visit(flag, rest, offset, depth):
        if not rest:
            value = table[offset]
            for j in range(bits):  # out_wires[0] is the most significant bit
                if (value >> (bits - 1 - j)) & 1:
                    qp.CNOT([flag, out_wires[j]])
            return
        bit, new = rest[0], level_wires[depth]
        half = 2 ** (len(rest) - 1)
        qp.X(bit)
        and_compute(flag, bit, new)            # new = flag AND (bit == 0)
        qp.X(bit)
        visit(new, rest[1:], offset, depth + 1)
        qp.CNOT([flag, new])                   # new = flag AND (bit == 1)
        visit(new, rest[1:], offset + half, depth + 1)
        and_uncompute(flag, bit, new)

    visit(enable, list(controls), 0, 0)


def add_into(a_wires, g_wires, carry_wires):
    """g = g + a (mod 2**b). a is not changed. Both registers have the most
    significant bit first. A ripple-carry adder built from AND gates
    (Gidney 2018): b - 1 ANDs to make the carries and b - 1 to undo them,
    so 8 (b - 1) T. carry_wires holds b - 1 wires, all back to |0> at the end.

    Uses  carry_out = carry_in xor ((a xor carry_in) AND (g xor carry_in))."""
    b = len(a_wires)
    a = lambda i: a_wires[b - 1 - i]           # bit i, counted from the low end
    g = lambda i: g_wires[b - 1 - i]
    c = lambda i: carry_wires[i - 1]           # carry into bit i, for i >= 1

    for i in range(b - 1):                     # make the carries
        if i > 0:
            qp.CNOT([c(i), a(i)])
            qp.CNOT([c(i), g(i)])
        and_compute(a(i), g(i), c(i + 1))
        if i > 0:
            qp.CNOT([c(i), c(i + 1)])
    qp.CNOT([a(b - 1), g(b - 1)])              # top bit: no carry out (mod 2**b)
    if b > 1:
        qp.CNOT([c(b - 1), g(b - 1)])
    for i in range(b - 2, -1, -1):             # undo the carries, write the sum
        if i > 0:
            qp.CNOT([c(i), c(i + 1)])
        and_uncompute(a(i), g(i), c(i + 1))
        if i > 0:
            qp.CNOT([c(i), a(i)])
        qp.CNOT([a(i), g(i)])


def gradient_state(g_wires, undo):
    """Builds sum_k e^(2 pi i k / 2**b)|k> on g_wires (undo=False), or takes it
    apart again (undo=True). Wire j holds |0> + e^(2 pi i / 2**(j+1)) |1>.
    The first 3 wires use Z, S and T. The rest each need one RZ (cost 44)."""
    order = range(len(g_wires) - 1, -1, -1) if undo else range(len(g_wires))
    for j in order:
        wire = g_wires[j]
        if not undo:
            qp.Hadamard(wire)
        if j == 0:
            qp.Z(wire)
        elif j == 1:
            (s_dag if undo else qp.S)(wire)
        elif j == 2:
            (t_dag if undo else qp.T)(wire)
        else:
            # RZ is the phase gate times a constant phase. The constant is
            # the same on the way in and the way out, so it cancels.
            angle = 2 * np.pi / 2 ** (j + 1)
            qp.RZ(-angle if undo else angle, wires=wire)
        if undo:
            qp.Hadamard(wire)


def wire_layout(n, bits):
    """Wire numbers: data 0..n-1, then angle, gradient, carry and lookup wires."""
    start = n
    angle = list(range(start, start + bits))
    gradient = list(range(start + bits, start + 2 * bits))
    carry = list(range(start + 2 * bits, start + 3 * bits - 1))
    levels = list(range(start + 3 * bits - 1, start + 3 * bits - 1 + n - 1))
    return angle, gradient, carry, levels


def study_circ(u_mat, bits=ANGLE_BITS):
    """Queues the full lookup + phase-gradient circuit for u_mat."""
    n, plan = make_plan(u_mat)
    angle, gradient, carry, levels = wire_layout(n, bits)
    gradient_state(gradient, undo=False)
    for step in plan:
        kind = step[0]
        if kind == "S":
            qp.S(step[1])
        elif kind == "Sdag":
            s_dag(step[1])
        elif kind == "H":
            qp.Hadamard(step[1])
        elif kind == "global":
            qp.GlobalPhase(-step[1], wires=0)
        else:
            _, target, controls, angles = step
            table = round_angles(angles, bits)
            table_lookup(target, controls, table, angle, levels)   # write
            add_into(angle, gradient, carry)                       # kickback
            table_lookup(target, controls, table, angle, levels)   # erase
    gradient_state(gradient, undo=True)


# -----------------------------------------------------------------------
# Part 3: the report
# -----------------------------------------------------------------------
def check_correct(n, bits, seed):
    """Simulates the study circuit at a small size and returns
    (error against the rounded plan, error against u_mat)."""
    u_mat = haar_unitary(n, seed)
    circuit = lambda u: study_circ(u, bits)
    matrix = tape_matrix(compile_circuit(circuit, u_mat), n)
    _, plan = make_plan(u_mat)
    rounded = plan_matrix(n, plan, bits)
    exact = plan_matrix(n, plan)
    return (float(np.abs(matrix - rounded).max()), float(np.abs(matrix - u_mat).max()),
            float(np.abs(exact - u_mat).max()))


def count(n, bits, seed):
    """Gate counts of the full circuit, without simulating it."""
    tape = compile_circuit(lambda u: study_circ(u, bits), haar_unitary(n, seed))
    rotations = sum(type(op) in (qp.RX, qp.RY, qp.RZ) for op in tape.operations)
    t_gates = sum(type(op) is qp.T for op in tape.operations)
    total_wires, aux = wire_usage(tape, n)
    return {"wires": total_wires, "aux": aux, "rotations": rotations, "T": t_gates,
            "gates": len(tape.operations), "raw": 44 * rotations + t_gates,
            "graded": tape_cost(tape, n)}


def gold_budget(n=TEST_SIZES[-1]):
    """The largest raw cost (44 N_rot + N_T) that still reaches Gold, for each
    number of extra wires the 8-wire limit allows."""
    gold = int(0.4 * baseline_cost(n))
    return {aux: gold // AUX_WIRE_FACTOR ** aux for aux in range(MAX_TOTAL_WIRES - n + 1)}


def counting_lower_bound(n, aux):
    """A rough lower bound on the T count of ANY Clifford+T circuit on n + aux
    wires that meets the grader's accuracy for most unitaries. A counting
    argument, not a construction:

    - An error of ATOL in every entry allows an error of at most 2**n * ATOL
      in the operator norm. Covering U(2**n) to that error takes about
      (1 / eps)**(4**n - 1) different circuits.
    - A T gate is a pi/8 turn about one of 4**m Pauli strings (m wires), so
      t T gates give at most 4**(m t) choices, times the m-wire Clifford group.

    So t >= ((4**n - 1) log2(1/eps) - log2 |Clifford_m|) / (2 m). A rotation
    adds about log2(1/eps) bits for a cost of 44, which is far worse than T,
    so this bound also bounds the raw cost of mixed circuits."""
    m = n + aux
    eps = 2 ** n * ATOL
    bits = (4 ** n - 1) * np.log2(1 / eps)
    clifford_bits = 2 * m * m + 3 * m  # log2 of the Clifford group size, roughly
    return max(0.0, float(bits - clifford_bits) / (2 * m))


def five_qubit_error(bits, samples=((2026, 0), (2026, 1), (7, 0), (7, 1))):
    """Largest entry error of the plan with b-bit angles at 5 qubits, on the
    public-seed samples. Pure NumPy, so b does not change the run time."""
    worst = 0.0
    for seed, sample in samples:
        u_mat = haar_unitary(5, seed + 5000 + sample)
        n, plan = make_plan(u_mat)
        worst = max(worst, float(np.abs(plan_matrix(n, plan, bits) - u_mat).max()))
    return worst


def pasted_plan_estimate(n, bits):
    """Raw cost of the pasted plan IF mid-circuit measurements were allowed.
    Not buildable here. Each AND could then be undone for 0 T, and the second
    table lookup (the erase) could be replaced by a measurement and a few
    free Clifford fixes. Per group: 4 (2**k - 1) T for the lookup and
    4 (b - 1) T for the adder. Same wire count as the built circuit."""
    groups = [n - 1] * (2 * (2 ** n - 1)) + list(range(n))  # control counts
    t_gates = sum(4 * (2 ** k - 1) + 4 * (bits - 1) for k in groups)
    return 44 * 2 * (bits - 3) + t_gates


def gridsynth_t_count(eps, seed=5):
    """(T count, true error) of PennyLane's gridsynth for one random RZ.
    Its output is only trusted when the true error is under eps: below
    about 1e-7 it returns ~30 T with an error near 1e-3 and gives no warning."""
    theta = float(np.random.default_rng(seed).uniform(0, 2 * np.pi))
    tape = qp.tape.QuantumScript([qp.RZ(theta, 0)])
    (out,), _ = qp.clifford_t_decomposition(tape, epsilon=eps, method="gridsynth")
    built, want = qp.matrix(out, wire_order=[0]), qp.matrix(qp.RZ(theta, 0))
    return sum(op.name == "T" for op in out.operations), float(np.abs(built - want).max())


if __name__ == "__main__":
    print("Correctness check (simulated, small b so it fits in memory)")
    print("  n  b  wires  vs rounded plan  vs u_mat  plan itself vs u_mat")
    for n, bits in ((2, 4), (3, 4)):
        err_rounded, err_u, err_plan = check_correct(n, bits, seed=2026)
        wires = n + 3 * bits - 1 + n - 1
        print(f"  {n}  {bits}  {wires:5d}  {err_rounded:15.1e}  {err_u:8.1e}  {err_plan:.1e}")
    print("  The first error column is rounding noise: the T-gate machinery builds")
    print("  exactly the rounded plan, and every extra wire returns to |0>.")
    print("  The second column is large only because b = 4 here.")
    print()
    print(f"Cost at b = {ANGLE_BITS} (counted, not simulated)")
    print("  n  wires  aux  rotations      T      raw cost  grader cost  baseline  Gold needs <=")
    for n in TEST_SIZES:
        c = count(n, ANGLE_BITS, seed=2026 + 1000 * n)
        base = baseline_cost(n)
        print(f"  {n}  {c['wires']:5d}  {c['aux']:3d}  {c['rotations']:9d}  {c['T']:6d}  "
              f"{c['raw']:12,d}  {float(c['graded']):11.1e}  {base:8,d}  {int(0.4 * base):12,d}"
              f"   ({c['gates']:,} gates)")
    print()
    print(f"Grader limits: at most {MAX_TOTAL_WIRES} wires and {MAX_GATES:,} gates.")
    print(f"Rotation-only answer (personal_best_gold.py) at 5 qubits: "
          f"{44 * (4 ** 5 - 1):,} with 0 extra wires.")
    print()
    print("Gold budget at 5 qubits, and a counting lower bound for any Clifford+T circuit")
    print("  aux  wires  raw cost allowed  lower bound (raw)  lower bound (graded)")
    for aux, allowed in gold_budget().items():
        low = counting_lower_bound(5, aux)
        print(f"  {aux:3d}  {5 + aux:5d}  {allowed:16,d}  {low:17,.0f}  "
              f"{low * AUX_WIRE_FACTOR ** aux:20,.0f}")
    print("  The bound does not rule Gold out. No known construction comes close to it.")
    print()
    print("Smallest angle size b that meets 1e-8 at 5 qubits (NumPy, 4 samples)")
    for bits in range(28, 33):
        print(f"  b = {bits}: max error {five_qubit_error(bits):.1e}")
    print()
    print("Alternatives at 5 qubits")
    print("  name                               aux   raw cost    graded cost  buildable")
    print(f"  A rotations only (gold.py)           0  {44 * 1023:9,d}  {44 * 1023:13,d}  yes")
    for bits in (32, 30):
        c = count(5, bits, seed=7005)
        print(f"  B phase gradient, b = {bits}, no meas.  {c['aux']:3d}  {c['raw']:9,d}  "
              f"{float(c['graded']):13.1e}  no (wires)")
    for bits in (32, 30):
        raw = pasted_plan_estimate(5, bits)
        aux = 3 * bits - 1 + 4
        print(f"  C pasted plan, b = {bits}, with meas.  {aux:3d}  {raw:9,d}  "
              f"{float(raw * 2 ** aux):13.1e}  no (wires, meas.)")
    # D: every rotation as its own Clifford+T sequence, no extra wires. About
    # 1023 rotation errors add up, so each needs about 1e-8 / sqrt(1023), 3e-10.
    per_rotation = 3 * np.log2(1 / 3e-10)
    print(f"  D gridsynth per rotation (est.)      0  {int(1023 * per_rotation):9,d}  "
          f"{int(1023 * per_rotation):13,d}  yes, but worse than A")
    print()
    print("PennyLane gridsynth, one RZ (D is projected from the trusted rows)")
    for eps in (1e-4, 1e-6, 1e-8):
        t_gates, err = gridsynth_t_count(eps)
        note = "trusted" if err <= eps else "NOT trusted: error is far above eps"
        print(f"  eps {eps:.0e}: {t_gates:3d} T, true error {err:.1e}, "
              f"3 log2(1/eps) = {3 * np.log2(1 / eps):.0f}  ({note})")
