"""
Overlapping patch relaxation for the heat method's diffusions (CUDA only).

A diffusion ``(M - t L) u = b`` over a short time is a well-conditioned solve whose answer falls by
hundreds of orders of magnitude away from the sources, and every entry is wanted to its own
precision. Conjugate gradient takes a round, two launches over every row, for each hop the front
advances, and its global combinations carry round-off of the peak into the far field. Here each
round is one launch in which a block solves a **patch**: ``PATCH_OWN`` rows consecutive along a
Hilbert curve of their positions, and the two rings of rows around them, cut at ``PATCH_ROWS``.
From the current iterate it forms its rows' residual in ``float64``, solves the patch for a
correction in ``float32`` (``local_solve``'s conjugate gradient, scaled to the residual's largest
entry), and adds the correction to the rows it owns: restricted additive Schwarz (Cai & Sarkis
1999). A front crosses a patch a round, the overlap carries what a patch's rim got wrong to
its neighbours' interiors, and nothing global is combined, so an entry's error is relative to the
values around it.

Rounds to a componentwise backward error of 1e-9 (2026-12-28), one source: 37 on ``sphere_med``
(161 patches), 36 on ``bunny``, against ~250 and ~270 conjugate-gradient ones. With no overlap,
100-130 and 360-375, whether or not the patches shift by half between rounds; one ring 45 on
``sphere_med``, four rings 25 of dearer ones. 512 owned rows save five rounds of thirty. Owning
fewer rows of a ``wp.mat22d`` expansion, whose rings are cut in 60 % of patches, saves none.

**A settled row's residual enters its patch's solve as zero.** It is ``float64`` round-off, and
where the field falls by more than ~50 e-folds within a patch the ``float32`` solve spreads its own
error on that round-off over rows smaller than it: nine patches of ``saddle`` and 240 of
``bunny``'s edge system then never settled.

**A patch at rest skips its round.** Two rounds in three of a patch find it settled, the front not
there yet or gone by, and forming the residual to say so was 0.7 of a round's time. A patch keeps
the last round it wrote in, and one whose own and neighbours' are all older than the round before
answers at once: the same iterates in 0.7 of the time on ``sphere_large`` (2 561 vector patches).

**A patch must be well conditioned**, or its ``float32`` conjugate gradient stalls: needles and
obtuse triangles take 58-109 steps (the median patch) where the spheres take 18 and ``bunny`` 23.
``patch_round``'s trial counts the patches that do before anything is solved
(``linalg._PATCH_HARD_SHARE`` prices the split). Exact local solves do not rescue such a mesh
(2026-12-30, a ``float64`` factor a patch): needles couple hardest across the patches' cuts, and 22
of ``dragon``'s 1 710 patches never settle, nor 105 of the 139 of ``saddle_graded``'s vector system.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})

# Rows a patch owns (a lane each), the most it holds with its overlap (two a lane), and the most
# entries its rows may have among themselves; a patch past the last is unfit.
PATCH_OWN = 256
PATCH_ROWS = 512
PATCH_ENTRIES = 14 * PATCH_ROWS

# Steps ``local_solve`` takes at most, and the residual norm squared it stops at, over the first.
# A looser stop is a margin spent (2026-12-30): 1e-10 takes 0.91-0.99x at the heat method's time,
# but a steeper field no longer settles and falls to the iteration, 2.5-6x (``saddle`` and
# ``sphere_med`` at 0.03 ``h ** 2``, a strip at 0.25), and tightening it after the first rounds does
# not bring those back.
_LOCAL_STEPS = 48
_LOCAL_REDUCTION = 1e-14
# Entries of each of its two rows ``local_solve`` keeps in a lane's registers: a vertex's
# neighbours, and twice them for the rows of a ``wp.mat22d`` operator's expansion.
_ROW_REGISTERS = 8
_BLOCK_ROW_REGISTERS = 14
# Steps past which the trial counts a patch as slow, and as hard, where it stops.
#
# 2026-12-28, the median / 90th percentile patch at the heat method's time ``h ** 2`` and at 1 000
# times it: ``sphere_med`` 20 / 21 and 57 / 59, ``saddle`` 26 / 26 and 69 / 79, ``bunny`` 26 / 27
# and 69 / 72, ``bunny_decimated`` 34 / 40 and 81 / 88, against ``saddle_graded`` 66 / 201 and
# 93 / 232 and ``dragon`` 116 / 162 and 184 / 240. A long time makes every patch slow, and only
# needles make one hard at any time.
TRIAL_SLOW_STEPS = 44
TRIAL_HARD_STEPS = 90

# What a round reports of a patch, and the trial.
SETTLED = 0
UNSETTLED = 1
NEARLY_SETTLED = 2
SLOW = 3
HARD = 4

# The table a patch's rows are looked up in while it is built, a power of two of slots, and the
# candidates a ring may meet.
_TABLE_SLOTS = 2048
_RING_ROWS = 1024

# The most patches a patch keeps a list of, those whose rows its own read, and the table they are
# told apart in, a power of two of slots. One that reads more is never at rest.
PATCH_NEAR = 32
_NEAR_SLOTS = 128
_READS_MANY = -2

# The turn of the first round, the trial having had turn 1: it finds every patch awake.
FIRST_TURN = 2

# Gathers patch ``j``. Its own rows are ``order[PATCH_OWN * j :]``'s, local row ``i`` lane ``i``'s
# (``-1`` past the last); then two rings of the matrix's neighbours, each in ascending order of
# row, so that the patch does not depend on the order the lanes found them in. A ring that does not
# fit is cut to its lowest rows, one past ``_RING_ROWS`` candidates left out. The entries between
# two rows of the patch are scaled to a unit diagonal, which is not stored. ``out_near`` takes the
# patches that own a row its rows read (``ranks`` places every row in ``order``), itself among them,
# then ``-1``. Returns the patch's rows, or ``-1`` for one with too many entries.
_BUILD = f"""
#if defined(__CUDA_ARCH__)
static __shared__ int keys[{_TABLE_SLOTS}];
static __shared__ unsigned short locals[{_TABLE_SLOTS}];
static __shared__ int held[{PATCH_ROWS}];
static __shared__ int ring[{_RING_ROWS}];
static __shared__ unsigned short count[{PATCH_ROWS}];
static __shared__ int met;
static __shared__ int owners[{_NEAR_SLOTS}];
static __shared__ int n_owners;
const unsigned int mask = {_TABLE_SLOTS} - 1;
const auto slot_of = [&](int row) {{
    unsigned int slot = ((unsigned int)row * 2654435761u) >> 21;
    while (keys[slot] != row && keys[slot] != -1)
        slot = (slot + 1) & mask;
    return slot;
}};
// Claims ``row``'s slot; true for the one lane that put it there.
const auto insert = [&](int row, int local) {{
    unsigned int slot = ((unsigned int)row * 2654435761u) >> 21;
    while (true) {{
        const int found = atomicCAS(&keys[slot], -1, row);
        if (found == -1) {{
            locals[slot] = (unsigned short)local;
            return true;
        }}
        if (found == row)
            return false;
        slot = (slot + 1) & mask;
    }}
}};
// Lists patch ``owner`` once.
const auto list_owner = [&](int owner) {{
    unsigned int slot = ((unsigned int)owner * 2654435761u) % {_NEAR_SLOTS}u;
    for (int tried = 0; tried < {_NEAR_SLOTS}; ++tried) {{
        const int found = atomicCAS(&owners[slot], -1, owner);
        if (found == owner)
            return;
        if (found == -1) {{
            const int place = atomicAdd(&n_owners, 1);
            if (place < {PATCH_NEAR})
                out_near.data[j * {PATCH_NEAR} + place] = owner;
            return;
        }}
        slot = (slot + 1) % {_NEAR_SLOTS}u;
    }}
}};
for (int slot = lane; slot < {_TABLE_SLOTS}; slot += {PATCH_OWN})
    keys[slot] = -1;
if (lane < {_NEAR_SLOTS})
    owners[lane] = -1;
if (lane == 0)
    n_owners = 0;
held[lane] = -1;
__syncthreads();
const int at = j * {PATCH_OWN} + lane;
if (at < order.shape[0]) {{
    held[lane] = order.data[at];
    insert(held[lane], lane);
}}
int size = {PATCH_OWN};
int begin = 0;
for (int hop = 0; hop < 2; ++hop) {{
    __syncthreads();
    if (lane == 0)
        met = 0;
    __syncthreads();
    for (int i = begin + lane; i < size; i += {PATCH_OWN}) {{
        const int row = held[i];
        if (row < 0)
            continue;
        for (int k = offsets.data[row]; k < offsets.data[row + 1]; ++k) {{
            // Past a full ring nothing more is inserted, which also keeps the table from filling.
            if (met < {_RING_ROWS} && insert(columns.data[k], 0xffff)) {{
                const int found = atomicAdd(&met, 1);
                if (found < {_RING_ROWS})
                    ring[found] = columns.data[k];
            }}
        }}
    }}
    __syncthreads();
    const int found = met;
    begin = size;
    if (found >= {_RING_ROWS})
        break;
    for (int c = lane; c < found; c += {PATCH_OWN}) {{
        int rank = size;
        for (int other = 0; other < found; ++other)
            rank += ring[other] < ring[c];
        if (rank < {PATCH_ROWS}) {{
            held[rank] = ring[c];
            locals[slot_of(ring[c])] = (unsigned short)rank;
        }}
    }}
    size = size + found < {PATCH_ROWS} ? size + found : {PATCH_ROWS};
}}
__syncthreads();
for (int i = lane; i < size; i += {PATCH_OWN}) {{
    int inside = 0;
    const int row = held[i];
    if (row >= 0) {{
        int last = -1;
        for (int k = offsets.data[row]; k < offsets.data[row + 1]; ++k) {{
            const int column = columns.data[k];
            const int owner = ranks.data[column] / {PATCH_OWN};
            if (owner != last)
                list_owner(owner);
            last = owner;
            const unsigned int slot = slot_of(column);
            inside += column != row && keys[slot] == column && locals[slot] != 0xffff;
        }}
    }}
    count[i] = (unsigned short)inside;
    out_members.data[j * {PATCH_ROWS} + i] = row;
}}
__syncthreads();
if (lane < {PATCH_NEAR} && lane >= n_owners)
    out_near.data[j * {PATCH_NEAR} + lane] = -1;
if (lane == 0 && n_owners > {PATCH_NEAR})
    out_near.data[j * {PATCH_NEAR}] = {_READS_MANY};
int total = 0;
for (int i = 0; i < size; ++i)
    total += count[i];
if (total > {PATCH_ENTRIES})
    return -1;
const int base = j * {PATCH_ENTRIES};
for (int i = lane; i < size; i += {PATCH_OWN}) {{
    int entry = 0;
    for (int before = 0; before < i; ++before)
        entry += count[before];
    unsigned short* start = out_starts.data + j * {PATCH_ROWS + 1};
    start[i] = (unsigned short)entry;
    if (i == size - 1)
        start[size] = (unsigned short)total;
    const int row = held[i];
    if (row < 0)
        continue;
    for (int k = offsets.data[row]; k < offsets.data[row + 1]; ++k) {{
        const int column = columns.data[k];
        const unsigned int slot = slot_of(column);
        if (column == row || keys[slot] != column || locals[slot] == 0xffff)
            continue;
        out_columns.data[base + entry] = locals[slot];
        out_values.data[base + entry]
            = (float)(values.data[k] * scales.data[row] * scales.data[column]);
        ++entry;
    }}
}}
return size;
#else
return -1;
#endif
"""


@wp.func_native(_BUILD)
def gather_patch(
    j: wp.int32,
    lane: wp.int32,
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    scales: wp.array[wp.float64],
    out_members: wp.array[wp.int32],
    out_starts: wp.array[wp.uint16],
    out_columns: wp.array[wp.uint16],
    out_values: wp.array[wp.float32],
    out_near: wp.array[wp.int32],
) -> wp.int32: ...


# ``local_solve``'s sum of one float a lane, to every lane, behind one barrier: the warps' sums meet
# in ``slots``, of which there are two since a warp may still be reading the last call's.
_BLOCK_SUM = """
const auto block_sum = [&](float value, int turn) {
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    if ((lane & 31) == 0)
        slots[turn][lane >> 5] = value;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < 8; ++w)
        total += slots[turn][w];
    return total;
};
"""


# One round of patch ``j``. Returns ``SETTLED`` where every row it owns already holds to
# ``tolerance`` (nothing is solved), ``UNSETTLED`` where one is off by more than ten times that,
# which keeps the rounds going, and ``NEARLY_SETTLED`` between the two: such a patch is improved
# while others run but does not ask for a round, or rows sitting on the tolerance would ask for
# ever.
#
# A patch at rest answers ``SETTLED`` at once: none of the patches it reads, itself among them, has
# written since it was found settled (``touched``, the last round each wrote in), so it would find
# itself settled again. On a sphere of 164 k vertices two patches in three are, the front not there
# yet or gone by, and forming their residuals was 0.7 of a round.
#
# With ``trial`` it solves for a residual of ones, writes nothing, and returns ``SLOW`` or ``HARD``
# where that takes the steps above, else ``SETTLED``.
#
# ``first`` is where the column relaxed starts in ``rhs``, ``x`` and ``out_x``.
#
# ``x`` and ``out_x`` may be one array: a patch then reads what its neighbours have written so far,
# from L2 (``__ldcg``), since this SM's L1 may hold the lines from before.
def _round_snippet(registers: int) -> str:
    return f"""
#if defined(__CUDA_ARCH__)
static __shared__ float direction[{PATCH_ROWS}];
static __shared__ float slots[2][8];
{_BLOCK_SUM}
const int size = sizes.data[j];
const int* member = members.data + j * {PATCH_ROWS};
const unsigned short* start = starts.data + j * {PATCH_ROWS + 1};
const unsigned short* local = patch_columns.data + j * {PATCH_ENTRIES};
const float* entry = patch_values.data + j * {PATCH_ENTRIES};
const int own = lane < size ? member[lane] : -1;
double residual[2] = {{ 0.0, 0.0 }};
int verdict = {UNSETTLED};
int top = 0;
if (trial == 0) {{
    int awake = 0;
    if (lane < {PATCH_NEAR}) {{
        const int other = near.data[j * {PATCH_NEAR} + lane];
        awake = turn == {FIRST_TURN} || other == {_READS_MANY}
            || (other >= 0 && touched.data[first_stamp + other] >= turn - 1);
    }}
    if (!__syncthreads_or(awake))
        return {SETTLED};
    int state = 0;
    top = -(1 << 20);
    for (int s = 0; s < 2; ++s) {{
        const int i = lane + {PATCH_OWN} * s;
        const int row = i < size ? member[i] : -1;
        if (row < 0)
            continue;
        double sum = rhs.data[first + row];
        double magnitude = fabs(sum);
        for (int k = offsets.data[row]; k < offsets.data[row + 1]; ++k) {{
            const double term = values.data[k] * __ldcg(x.data + first + columns.data[k]);
            sum -= term;
            magnitude += fabs(term);
        }}
        if (fabs(sum) > tolerance * magnitude)
            residual[s] = sum * scales.data[row];
        if (s == 0 && magnitude > {1e-290} && !(fabs(sum) <= tolerance * magnitude))
            state = fabs(sum) <= 10.0 * tolerance * magnitude ? 2 : 1;
        if (residual[s] != 0.0)
            top = max(top, ilogb(residual[s]));
    }}
    const int unsettled = __syncthreads_or(state == 1);
    if (!__syncthreads_or(state)) {{
        if (own >= 0 && x.data != out_x.data)
            out_x.data[first + own] = x.data[first + own];
        return {SETTLED};
    }}
    verdict = unsettled ? {UNSETTLED} : {NEARLY_SETTLED};
    for (int offset = 16; offset > 0; offset >>= 1)
        top = max(top, __shfl_xor_sync(0xffffffffu, top, offset));
    if ((lane & 31) == 0)
        slots[1][lane >> 5] = (float)top;
    __syncthreads();
    for (int w = 0; w < 8; ++w)
        top = max(top, (int)slots[1][w]);
}}
float r[2];
float p[2];
float q[2];
float e[2] = {{ 0.0f, 0.0f }};
for (int s = 0; s < 2; ++s) {{
    r[s] = trial != 0 ? (lane + {PATCH_OWN} * s < size ? 1.0f : 0.0f)
                      : (float)scalbn(residual[s], -top);
    p[s] = r[s];
}}
// The lane's two rows, in registers for the steps: the first {registers} entries, the rest read
// again each step.
int at[2][{registers}];
float of[2][{registers}];
int rest[2];
int end[2];
for (int s = 0; s < 2; ++s) {{
    const int i = lane + {PATCH_OWN} * s;
    const int first = i < size ? start[i] : 0;
    end[s] = i < size ? start[i + 1] : 0;
    rest[s] = first + {registers};
    for (int k = 0; k < {registers}; ++k) {{
        const bool held = first + k < end[s];
        at[s][k] = held ? local[first + k] : 0;
        of[s][k] = held ? entry[first + k] : 0.0f;
    }}
}}
float rr = block_sum(r[0] * r[0] + r[1] * r[1], 0);
const float stop = {_LOCAL_REDUCTION}f * rr;
const int steps = trial != 0 ? {TRIAL_HARD_STEPS} : {_LOCAL_STEPS};
int step = 0;
for (; step < steps && rr > stop; ++step) {{
    direction[lane] = p[0];
    direction[lane + {PATCH_OWN}] = p[1];
    __syncthreads();
    for (int s = 0; s < 2; ++s) {{
        q[s] = p[s];
        for (int k = 0; k < {registers}; ++k)
            q[s] += of[s][k] * direction[at[s][k]];
        for (int k = rest[s]; k < end[s]; ++k)
            q[s] += entry[k] * direction[local[k]];
    }}
    const float pq = block_sum(p[0] * q[0] + p[1] * q[1], 1);
    if (!(pq > 0.0f))
        break;
    const float alpha = rr / pq;
    for (int s = 0; s < 2; ++s) {{
        e[s] += alpha * p[s];
        r[s] -= alpha * q[s];
    }}
    const float next = block_sum(r[0] * r[0] + r[1] * r[1], 0);
    const float beta = next / rr;
    rr = next;
    for (int s = 0; s < 2; ++s)
        p[s] = r[s] + beta * p[s];
}}
if (trial != 0)
    return rr > stop ? {HARD} : step > {TRIAL_SLOW_STEPS} ? {SLOW} : {SETTLED};
if (own >= 0)
    out_x.data[first + own]
        = x.data[first + own] + scalbn((double)e[0], top) * scales.data[own];
return verdict;
#else
return {SETTLED};
#endif
"""


@wp.func_native(_round_snippet(_ROW_REGISTERS))
def relax_patch(
    j: wp.int32,
    first: wp.int32,
    first_stamp: wp.int32,
    lane: wp.int32,
    trial: wp.int32,
    turn: wp.int32,
    near: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    members: wp.array[wp.int32],
    sizes: wp.array[wp.int32],
    starts: wp.array[wp.uint16],
    patch_columns: wp.array[wp.uint16],
    patch_values: wp.array[wp.float32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    scales: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    tolerance: wp.float64,
    x: wp.array[wp.float64],
    out_x: wp.array[wp.float64],
) -> wp.int32: ...


@wp.func_native(_round_snippet(_BLOCK_ROW_REGISTERS))
def relax_block_patch(
    j: wp.int32,
    first: wp.int32,
    first_stamp: wp.int32,
    lane: wp.int32,
    trial: wp.int32,
    turn: wp.int32,
    near: wp.array[wp.int32],
    touched: wp.array[wp.int32],
    members: wp.array[wp.int32],
    sizes: wp.array[wp.int32],
    starts: wp.array[wp.uint16],
    patch_columns: wp.array[wp.uint16],
    patch_values: wp.array[wp.float32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    scales: wp.array[wp.float64],
    rhs: wp.array[wp.float64],
    tolerance: wp.float64,
    x: wp.array[wp.float64],
    out_x: wp.array[wp.float64],
) -> wp.int32: ...


@wp.kernel
def diagonal_scales(
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    order: wp.array[wp.int32],
    out_scales: wp.array[wp.float64],
    out_ranks: wp.array[wp.int32],
) -> None:
    # Each row's ``1 / sqrt(A_ii)``, zero for a row with no positive diagonal (an isolated vertex),
    # which then takes no part in its patch; and each row's place in ``order``.
    row = wp.int32(wp.tid())
    out_ranks[order[row]] = row
    diagonal = wp.float64(0.0)
    for k in range(offsets[row], offsets[row + 1]):
        if columns[k] == row:
            diagonal += values[k]
    scale = wp.float64(0.0)
    if diagonal > wp.float64(0.0):
        scale = wp.float64(1.0) / wp.sqrt(diagonal)
    out_scales[row] = scale


@wp.kernel
def patch_row_order(
    order: wp.array[wp.int32],
    n_vectors: wp.int32,
    n_scalars: wp.int32,
    out_rows: wp.array[wp.int32],
) -> None:
    # The scalar rows of ``[n_vectors 2-vector systems; n_scalars scalar ones]`` over one set of
    # points, each system's in the points' ``order``.
    i = wp.int32(wp.tid())
    n = order.shape[0]
    point = order[i]
    for system in range(n_vectors):
        first = 2 * n * system
        out_rows[first + 2 * i] = first + 2 * point
        out_rows[first + 2 * i + 1] = first + 2 * point + 1
    for system in range(n_scalars):
        first = 2 * n * n_vectors + n * system
        out_rows[first + i] = first + point


@wp.kernel
def build_patches(
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[wp.float64],
    scales: wp.array[wp.float64],
    out_members: wp.array[wp.int32],
    out_sizes: wp.array[wp.int32],
    out_starts: wp.array[wp.uint16],
    out_columns: wp.array[wp.uint16],
    out_values: wp.array[wp.float32],
    out_near: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # One block a patch (``gather_patch``). An unfit one holds no rows, so none may be relaxed:
    # each counts in ``out_counts[0]``, the trial's slow patches, as every patch there is.
    j, lane = wp.tid()
    size = gather_patch(
        j,
        lane,
        order,
        ranks,
        offsets,
        columns,
        values,
        scales,
        out_members,
        out_starts,
        out_columns,
        out_values,
        out_near,
    )
    if lane == 0:
        out_sizes[j] = wp.max(size, wp.int32(0))
        if size < 0:
            wp.atomic_add(out_counts, 0, out_sizes.shape[0])


def _patch_round(name: str, relax: wp.Function) -> wp.Kernel:
    def _k(
        trial: wp.int32,
        turn: wp.int32,
        near: wp.array[wp.int32],
        members: wp.array[wp.int32],
        sizes: wp.array[wp.int32],
        starts: wp.array[wp.uint16],
        patch_columns: wp.array[wp.uint16],
        patch_values: wp.array[wp.float32],
        offsets: wp.array[wp.int32],
        columns: wp.array[wp.int32],
        values: wp.array[wp.float64],
        scales: wp.array[wp.float64],
        rhs: wp.array[wp.float64],
        tolerance: wp.float64,
        x: wp.array[wp.float64],
        touched: wp.array[wp.int32],
        out_x: wp.array[wp.float64],
        out_counts: wp.array[wp.int32],
    ) -> None:
        # One block a patch of a column of ``rhs`` (``relax_patch``); ``out_counts[turn]`` counts
        # those that ask for another round. The trial, launched over the first column alone,
        # counts its slow and hard patches in slots 0 and 1. ``touched``, a stamp a patch and
        # column, is whole once the first round has run.
        column, j, lane = wp.tid()
        first_stamp = column * sizes.shape[0]
        verdict = relax(
            j,
            column * scales.shape[0],
            first_stamp,
            lane,
            trial,
            turn,
            near,
            touched,
            members,
            sizes,
            starts,
            patch_columns,
            patch_values,
            offsets,
            columns,
            values,
            scales,
            rhs,
            tolerance,
            x,
            out_x,
        )
        if lane == 0:
            if verdict == UNSETTLED or verdict == NEARLY_SETTLED:
                touched[first_stamp + j] = turn
            elif turn == FIRST_TURN:
                touched[first_stamp + j] = 0
            if verdict == UNSETTLED:
                wp.atomic_add(out_counts, turn, wp.int32(1))
            elif verdict >= SLOW:
                wp.atomic_add(out_counts, 0, wp.int32(1))
                if verdict == HARD:
                    wp.atomic_add(out_counts, 1, wp.int32(1))

    return wp.kernel(_k, name=name)


patch_round = _patch_round("patch_round", relax_patch)
# For an operator with rows of a ``wp.mat22d`` one's expansion.
patch_round_blocks = _patch_round("patch_round_blocks", relax_block_patch)
