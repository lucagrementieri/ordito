"""
Kernels for the spectral shape descriptors (``ordito/spectral.py``).

Every kernel reads the eigenvectors in the ``(k, n)`` layout ``linalg.eigsh`` returns, one
vector a row, so vertex ``v``'s spectral coordinates are the column ``vectors[:, v]``.

The signatures are one kernel: the heat and the wave kernel signature are both
``sum_i c[i, t] phi_i(v)^2`` and differ only in their coefficient table, which
``signature_coefficients`` forms on the device from the eigenvalues and the host's scalar choices
(``exp(-lambda_i t)`` against a log-normal band filter over ``log lambda_i``). Spectral
clustering is in ``kernels/clustering.py``.
"""

import warp as wp

from ordito.kernels.array import declare_block_dims, declare_map_signatures, map_probe
from ordito.kernels.reduce import block_sum

wp.set_module_options({"enable_backward": False})


# The two signatures' coefficient tables (``signature_coefficients``'s ``kind``).
SIGNATURE_HEAT = wp.int32(0)
SIGNATURE_WAVE = wp.int32(1)


@wp.func
def signature_sample(
    samples: wp.array[wp.float64],
    first: wp.float64,
    last: wp.float64,
    kind: wp.int32,
    t: wp.int32,
    count: wp.int32,
) -> wp.float64:
    # Sample ``t`` of ``count``: the caller's ``samples[t]`` when it passed any, else the default
    # spacing from ``first`` to ``last`` (both exact), as NumPy spaces them: geometric for the
    # heat kernel's times (``np.geomspace``), even for the wave kernel's log-energies
    # (``np.linspace``).
    if samples.shape[0] > 0:
        return samples[t]
    if t == 0:
        return first
    if t == count - 1:
        return last
    if kind == SIGNATURE_HEAT:
        return first * wp.exp(wp.float64(t) * wp.log(last / first) / wp.float64(count - 1))
    return wp.float64(t) * ((last - first) / wp.float64(count - 1)) + first


# Lanes of a ``signature_coefficients`` block, one sample a block: the modes are split across them,
# so each lane forms one or two of a column's ``float64`` exponentials (and logarithms) where a
# thread a sample formed all ``k`` in turn. Device time 0.15x for the wave kernel's table (100
# samples, 20 modes), 0.39x for the heat kernel's.
SIGNATURE_COEFFICIENT_LANES = 32


@wp.kernel(module="unique")
def signature_coefficients(
    eigenvalues: wp.array[wp.float64],
    samples: wp.array[wp.float64],
    first: wp.float64,
    last: wp.float64,
    kind: wp.int32,
    threshold: wp.float64,
    sigma: wp.float64,
    out_coefficients: wp.array2d[wp.float64],
) -> None:
    # Column ``t`` of a signature's ``(k, n_samples)`` coefficient table, a block a sample and its
    # lanes over the modes, from the eigenvalues' magnitudes: the heat kernel's
    # ``exp(-|lambda_i| t)``, or the wave kernel's log-normal filter
    # ``exp(-(e - log |lambda_i|)^2 / (2 sigma^2))`` over the modes above ``threshold`` (zero for
    # the rest), divided by its sum over the modes where that is positive (a block sum; a CPU block
    # is one lane, which walks every mode). Its own module (``module="unique"``), launched at
    # ``SIGNATURE_COEFFICIENT_LANES``.
    t, lane = wp.tid()
    sample = signature_sample(samples, first, last, kind, t, out_coefficients.shape[1])
    partial = wp.float64(0.0)
    i = lane
    while i < eigenvalues.shape[0]:
        magnitude = wp.abs(eigenvalues[i])
        weight = wp.float64(0.0)
        if kind == SIGNATURE_HEAT:
            weight = wp.exp(-(magnitude * sample))
        elif magnitude > threshold:
            offset = sample - wp.log(magnitude)
            weight = wp.exp(-(offset * offset) / (wp.float64(2.0) * sigma * sigma))
        out_coefficients[i, t] = weight
        partial += weight
        i += wp.block_dim()
    total = block_sum(partial)
    if kind == SIGNATURE_WAVE and total > wp.float64(0.0):
        i = lane
        while i < eigenvalues.shape[0]:
            out_coefficients[i, t] = out_coefficients[i, t] / total
            i += wp.block_dim()


# Samples a signature thread sums at once. Each squared eigenvector value then serves this many
# samples, so a term is one ``float64`` FMA where a sample a thread spent a multiply and an FMA on
# it: device time 0.55x / 0.58x / 0.76x the sample-a-thread kernel at 164 k / 41 k / 2.5 k
# vertices (RTX 5090, 100 samples, 20 modes; the FMA floor is ~0.45x). 4 samples 0.60x / 0.61x,
# 16 0.57x / 0.59x (registers). A thread's samples are ``block + w * n_blocks``, so a warp's
# lanes read and write consecutive samples; the ``(k, n_samples)`` table makes the reads
# consecutive too (alone it changed nothing: the multiplies, not the loads, were the bound).
SIGNATURE_SAMPLES_PER_THREAD = 8
_SignatureTotals = wp.types.vector(length=SIGNATURE_SAMPLES_PER_THREAD, dtype=wp.float64)


@wp.kernel
def spectral_signature(
    vectors: wp.array2d[wp.float64],
    coefficients: wp.array2d[wp.float64],
    out_signature: wp.array2d[wp.float64],
) -> None:
    # Entries ``(v, t)`` of a heat or wave kernel signature for this thread's samples ``t``: the
    # squared eigenvector values at ``v`` weighted by column ``t`` of the host's ``(k, n_samples)``
    # coefficient table, summed in eigenvalue order. A thread past the last sample reads the last
    # column and writes nothing.
    v, block = wp.tid()
    count = coefficients.shape[1]
    n_blocks = (count + SIGNATURE_SAMPLES_PER_THREAD - 1) // SIGNATURE_SAMPLES_PER_THREAD
    totals = _SignatureTotals()
    for i in range(coefficients.shape[0]):
        value = vectors[i, v]
        square = value * value
        for w in range(wp.static(SIGNATURE_SAMPLES_PER_THREAD)):
            totals[w] += coefficients[i, wp.min(block + w * n_blocks, count - 1)] * square
    for w in range(wp.static(SIGNATURE_SAMPLES_PER_THREAD)):
        t = block + w * n_blocks
        if t < count:
            out_signature[v, t] = totals[w]


@wp.kernel
def spectral_coordinates(
    vectors: wp.array2d[wp.float64],
    rows: wp.array[wp.int32],
    scales: wp.array[wp.float64],
    out_coordinates: wp.array2d[wp.float64],
) -> None:
    # Coordinate ``j`` of vertex ``v`` in a spectral embedding: eigenvector ``rows[j]`` at ``v``,
    # scaled by ``scales[j]`` (1, or ``1 / sqrt(lambda)`` for the Global Point Signature).
    # Declined (2026-11-28): a thread a vertex walking all ``k`` modes, a zero scale marking a
    # dropped one, would save the ``rows`` upload (the host's largest piece of a small call) but
    # writes its row strided across the warp: device time 2.3x / 2.3x / 2.5x this kernel's at
    # 2.5 k / 41 k / 164 k vertices (19 coordinates), more than the upload at the large end.
    v, j = wp.tid()
    out_coordinates[v, j] = scales[j] * vectors[rows[j], v]


@wp.func
def nonnegative(value: wp.float64) -> wp.float64:
    # A semi-definite operator's eigenvalue, its rounding below zero removed.
    return wp.max(value, wp.float64(0.0))


def _declare_map_kernels() -> None:
    """Declare the ``wp.map`` signatures of this module's mapped ``@wp.func``s (precompile)."""
    declare_map_signatures([(nonnegative, (map_probe(wp.float64),), wp.float64)])


_declare_map_kernels()


def _declare_block_dims() -> None:
    """Declare the launch widths of this module's tiled kernels (precompile)."""
    declare_block_dims(signature_coefficients, (SIGNATURE_COEFFICIENT_LANES,))


_declare_block_dims()
