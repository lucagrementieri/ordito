"""
The inside of a mesh at every node of a lattice, a bit a node, by one pass over the faces.

A column of a lattice's nodes along ``z`` is one upright ray (``ray_winding``): a face crosses it at
one height, and flips the parity of every node below. So a face flips *one* bit, that of the
highest node below its crossing, in each column its shadow covers, and a pass down each column sums
them. It costs the faces' shadows and the columns, where a vote a node costs a tree walk a node.

The crossings are ``ray_winding``'s exact ones, with its ties, so a column through edges and
vertices is nothing special, and on a mesh with open edges ``flip_lattice_votes`` takes the vote of
the slanted rays from them, as ``_common.inside_by_crossings`` does.
"""

import warp as wp

from ordito.kernels.algorithms.ray_winding import (
    EdgeBins,
    add_edge_hash,
    edge_side,
    flips_between_rays,
    outward_sign,
)
from ordito.kernels.array import lattice_bit, lattice_position, popcount32
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})


@wp.func
def node_range(
    low: wp.float32, high: wp.float32, lower: wp.float32, step: wp.float32, n: wp.int32
) -> wp.vec2i:
    # The nodes of an axis that may lie in ``[low, high]``, a node more at each end for rounding.
    if n == 1 or step <= 0.0:
        return wp.vec2i(0, n - 1)
    last = wp.float32(n)
    first = wp.int32(wp.clamp(wp.floor((low - lower) / step) - 1.0, 0.0, last))
    past = wp.int32(wp.clamp(wp.ceil((high - lower) / step) + 1.0, -1.0, last - 1.0))
    return wp.vec2i(first, past)


@wp.func
def is_below(a: wp.vec3, b: wp.vec3, c: wp.vec3, q: wp.vec3, leaving: wp.int32) -> wp.bool:
    # Whether the upright ray from ``q`` meets a face its column crosses.
    return outward_sign(a - q, b - q, c - q) == leaving


@wp.kernel
def flip_columns(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lower: wp.vec3,
    step: wp.vec3,
    shape: wp.vec3i,
    slices: wp.int32,
    out_hashes: wp.array[wp.int64],
    out_words: wp.array3d[wp.uint32],
) -> None:
    # dim == (n_faces, slices): a face's bit in each column it crosses, a thread every ``slices``-th
    # row of its columns, and its edges' hashes (``ray_winding.cross_faces``).
    f, s = wp.tid()
    i0, i1, i2 = corner_triple(faces, f)
    if s == 0:
        add_edge_hash(i0, i1, out_hashes)
        add_edge_hash(i1, i2, out_hashes)
        add_edge_hash(i2, i0, out_hashes)
    a = vertices[i0]
    b = vertices[i1]
    c = vertices[i2]
    low = wp.min(a, wp.min(b, c))
    high = wp.max(a, wp.max(b, c))
    if not (high[2] >= lower[2]):
        return
    rows = node_range(low[0], high[0], lower[0], step[0], shape[0])
    columns = node_range(low[1], high[1], lower[1], step[1], shape[1])
    for i in range(rows[0] + s, rows[1] + 1, slices):
        for j in range(columns[0], columns[1] + 1):
            foot = lattice_position(lower, step, i, j, 0)
            pa = a - foot
            pb = b - foot
            pc = c - foot
            ab = edge_side(pa, pb)
            bc = edge_side(pb, pc)
            if ab == 0.0 or bc == 0.0 or (ab > 0.0) != (bc > 0.0):
                continue
            ca = edge_side(pc, pa)
            if ca == 0.0 or (ab > 0.0) != (ca > 0.0):
                continue
            leaving = wp.where(ab > 0.0, wp.int32(1), wp.int32(-1))
            # The height by the corners' weights, then the exact side of the nodes about it.
            height = pa[2] + (ca * (b[2] - a[2]) + ab * (c[2] - a[2])) / (ab + bc + ca)
            top = shape[2] - 1
            k = wp.int32(0)
            if top > 0 and step[2] > 0.0:
                k = wp.int32(wp.clamp(wp.floor(height / step[2]), -1.0, wp.float32(top)))
            while k < top and is_below(
                a, b, c, lattice_position(lower, step, i, j, k + 1), leaving
            ):
                k += 1
            while k >= 0 and not is_below(
                a, b, c, lattice_position(lower, step, i, j, wp.max(k, 0)), leaving
            ):
                k -= 1
            if k >= 0:
                wp.atomic_xor(out_words, i, j, k >> 5, wp.uint32(1) << wp.uint32(k & 31))


@wp.kernel
def sum_columns(words: wp.array3d[wp.uint32]) -> None:
    # dim == (rows, columns): each node's bit becomes the parity of the bits at and above it.
    i, j = wp.tid()
    above = wp.uint32(0)
    for back in range(words.shape[2]):
        w = words.shape[2] - 1 - back
        x = words[i, j, w] + wp.uint32(0)
        x ^= x >> wp.uint32(1)
        x ^= x >> wp.uint32(2)
        x ^= x >> wp.uint32(4)
        x ^= x >> wp.uint32(8)
        x ^= x >> wp.uint32(16)
        # All ones where the words above hold an odd count.
        x ^= above
        words[i, j, w] = x
        above = wp.uint32(0) - (x & wp.uint32(1))


@wp.kernel
def flip_lattice_votes(
    bins: EdgeBins, lower: wp.vec3, step: wp.vec3, words: wp.array3d[wp.uint32]
) -> None:
    # dim == the lattice: ``ray_winding.flip_votes`` for a node, whose upright ray runs up: its bit
    # flips where the vote of the slanted rays is not the upright one's.
    i, j, k = wp.tid()
    q = lattice_position(lower, step, i, j, k)
    n_sample = bins.directions.shape[0]
    flipped = flips_between_rays(bins, q, wp.float32(1.0), wp.int32(0), wp.int32(1))
    if flipped == wp.uint32(0):
        return
    odd = lattice_bit(words, wp.vec3i(i, j, k))
    votes = popcount32(flipped)
    votes = wp.where(odd, n_sample - votes, votes)
    if (2 * votes >= n_sample) != odd:
        wp.atomic_xor(words, i, j, k >> 5, wp.uint32(1) << wp.uint32(k & 31))
