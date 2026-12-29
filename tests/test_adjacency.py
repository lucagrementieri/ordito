"""Regression tests for ``ordito.adjacency`` against Trimesh (CPU reference)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import Any

import igl
import numpy as np
import pytest
import scipy.sparse as sp
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
import ordito.typing as odt
from ordito import _common, _launch
from ordito.constants import TOLERANCE_MERGE
from tests.comparisons import lexsort_rows, same_partition
from tests.conftest import CLOSED_MESHES, MESHES
from tests.conversions import (
    meshlib_bitset_to_numpy,
    numpy_to_meshlib,
    trimesh_to_meshlib,
    trimesh_to_open3d,
    trimesh_to_pyvista,
    warp_empty,
)


def _adjacency_order(adjacency_np: np.ndarray) -> np.ndarray:
    """Row order that sorts ``(f0, f1)`` adjacency pairs canonically."""
    return np.lexsort((adjacency_np[:, 1], adjacency_np[:, 0]))


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_adjacency", "trimesh")
def test_face_adjacency(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """Class A: face pairs and their shared edges, elementwise after a canonical row sort."""
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    adjacency_tm = mesh_tm.face_adjacency
    adjacency_edges_tm = mesh_tm.face_adjacency_edges
    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(
        mesh_wp.indices, return_edges=True
    )

    order_tm = _adjacency_order(adjacency_tm)
    order_wp = _adjacency_order(adjacency_wp.numpy())
    assert np.array_equal(adjacency_wp.numpy()[order_wp], adjacency_tm[order_tm])
    assert np.array_equal(adjacency_edges_wp.numpy()[order_wp], adjacency_edges_tm[order_tm])


@pytest.mark.parametrize("mesh_name", MESHES)
def test_face_adjacency_radix_is_invariant_to_an_oversized_base(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: the edge grouping is unchanged by any base above ``max(faces)``.

    ``_shared_edge_pairs`` asserts the partition is invariant to a sufficiently large radix,
    which is what lets a caller holding a vertex buffer with *unreferenced* vertices pass
    ``vertices.shape[0]`` rather than pay the ``reduce.minmax`` that infers ``max(faces) + 1``.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    tight = od.array.index_bound(mesh_wp.indices)

    baseline_wp = od.adjacency.face_adjacency(mesh_wp.indices, n_vertices=tight)
    for base in (tight + 1, tight + 1000):
        assert np.array_equal(
            od.adjacency.face_adjacency(mesh_wp.indices, n_vertices=base).numpy(),
            baseline_wp.numpy(),
        )


@pytest.mark.parametrize("mesh_name", [*CLOSED_MESHES, "boy_surface"])
@pytest.mark.parametrize("n_vertices_given", [False, True])
def test_face_adjacency_edges_paired_matches_the_grouped_path(
    request: pytest.FixtureRequest, mesh_name: str, n_vertices_given: bool
) -> None:
    """
    Ordito against ordito: ``edges_paired=True`` is byte-identical to the run-detecting path.

    The default path carries the oracle (``test_face_adjacency``); this pins the shortcut to it on
    every closed fixture, including the non-orientable ``boy_surface``, over both radix sources.
    The row *order* is compared, not only the set, because callers mix the two paths and rely on
    row alignment.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    faces_wp = mesh_wp.indices
    assert od.validation.is_edge_manifold(faces_wp, allow_boundary_edges=False)
    n_vertices = mesh_wp.points.size if n_vertices_given else None
    grouped_wp, grouped_edges_wp = od.adjacency.face_adjacency(
        faces_wp, return_edges=True, n_vertices=n_vertices
    )
    paired_wp, paired_edges_wp = od.adjacency.face_adjacency(
        faces_wp, return_edges=True, n_vertices=n_vertices, edges_paired=True
    )
    assert paired_wp.shape == (3 * (faces_wp.size // 3) // 2, 2)
    assert np.array_equal(paired_wp.numpy(), grouped_wp.numpy())
    assert np.array_equal(paired_edges_wp.numpy(), grouped_edges_wp.numpy())
    assert np.array_equal(
        od.adjacency.face_adjacency(faces_wp, edges_paired=True).numpy(), grouped_wp.numpy()
    )


@pytest.mark.parametrize(
    ("function", "shapes"),
    [
        pytest.param(
            lambda faces_wp, _: od.adjacency.face_adjacency(faces_wp, return_edges=True),
            [(0, 2), (0, 2)],
            id="face_adjacency",
        ),
        pytest.param(
            lambda faces_wp, _: od.adjacency.vertex_face_adjacency(faces_wp, n_vertices=0),
            [(0,), (1,)],
            id="vertex_face_adjacency",
        ),
        pytest.param(
            lambda faces_wp, _: (od.adjacency.face_adjacency_unshared(faces_wp),),
            [(0, 2)],
            id="face_adjacency_unshared",
        ),
        pytest.param(
            lambda faces_wp, vertices_wp: (
                od.adjacency.face_adjacency_angles(vertices_wp, faces_wp),
            ),
            [(0,)],
            id="face_adjacency_angles",
        ),
        pytest.param(
            lambda faces_wp, vertices_wp: (
                od.adjacency.face_adjacency_projections(vertices_wp, faces_wp),
            ),
            [(0,)],
            id="face_adjacency_projections",
        ),
        pytest.param(
            lambda faces_wp, vertices_wp: (
                od.adjacency.face_adjacency_convex(vertices_wp, faces_wp),
            ),
            [(0,)],
            id="face_adjacency_convex",
        ),
        pytest.param(
            lambda faces_wp, _: (od.adjacency.face_adjacency(faces_wp),), [(0, 2)], id="pairs-only"
        ),
        pytest.param(
            lambda faces_wp, _: od.adjacency.vertex_face_adjacency_from_counts(
                faces_wp, wp.zeros(4, dtype=wp.int32, device=faces_wp.device)
            ),
            [(0,), (5,)],
            id="vertex_face_adjacency_from_counts",
        ),
        pytest.param(
            lambda faces_wp, _: (od.adjacency.face_connected_component_labels(faces_wp),),
            [(0,)],
            id="face_connected_component_labels",
        ),
    ],
)
def test_empty_mesh_gives_empty_tables(
    device: str,
    function: Callable[[wp.array[wp.int32], wp.array[wp.vec3]], tuple[Any, ...]],
    shapes: list[tuple[int, ...]],
) -> None:
    """
    Each table on an empty face buffer has its documented shape with no rows.

    ``vertex_face_adjacency`` at ``n_vertices=0`` still returns its one ``[0]`` offset, and
    ``vertex_face_adjacency_from_counts`` its ``n_vertices + 1`` offsets.
    """
    faces_wp = wp.array(np.array([], dtype=np.int32), dtype=wp.int32, device=device)
    vertices_wp = warp_empty(0, wp.vec3, device)
    results = function(faces_wp, vertices_wp)
    assert [result.shape for result in results] == shapes


def _two_face_strip(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Two triangles sharing the edge ``1-2``: the smallest mesh with one adjacency row."""
    vertices_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    return vertices_wp, wp.array([0, 1, 2, 1, 2, 0], dtype=wp.int32, device=device)


def _one_row(row: list[int], device: str) -> odt.Array2dInt32:
    """Upload one ``(1, 2)`` table row."""
    return odt.as_array2d(wp.array(np.array([row], dtype=np.int32), device=device), wp.int32)


def _no_rows(device: str) -> odt.Array2dInt32:
    return odt.empty_2d((0, 2), wp.int32, device=device)


def _empty_mesh(device: str) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    return warp_empty(0, wp.vec3, device), warp_empty(0, wp.int32, device)


# The half-supplied pair runs on an **empty** mesh on purpose: the wrappers accepting
# ``(face_adjacency, face_adjacency_edges)`` used to disagree about when a half-supplied pair is
# rejected -- two checked before their empty-mesh guard and two returned an empty answer first --
# and a non-empty mesh has always raised, so a regression is invisible without it.
_INVALID_CALLS: dict[str, tuple[Callable[[str], object], str]] = {
    "face_adjacency_edges_paired_odd_face_count": (
        lambda device: od.adjacency.face_adjacency(
            wp.array(np.arange(3, dtype=np.int32), dtype=wp.int32, device=device), edges_paired=True
        ),
        "even face count",
    ),
    "face_adjacency_unshared_half_pair": (
        lambda device: od.adjacency.face_adjacency_unshared(
            _empty_mesh(device)[1], _no_rows(device)
        ),
        "both be provided or both omitted",
    ),
    "face_adjacency_projections_half_pair": (
        lambda device: od.adjacency.face_adjacency_projections(
            *_empty_mesh(device), _no_rows(device)
        ),
        "both be provided or both omitted",
    ),
    "face_adjacency_convex_half_pair": (
        lambda device: od.adjacency.face_adjacency_convex(*_empty_mesh(device), _no_rows(device)),
        "both be provided or both omitted",
    ),
    # The kernel reads row ``i`` of both tables, so an edges table one row short is an
    # out-of-bounds read; the guard names both counts.
    "face_adjacency_unshared_misaligned_pair": (
        lambda device: od.adjacency.face_adjacency_unshared(
            _two_face_strip(device)[1], _one_row([0, 1], device), _no_rows(device)
        ),
        "row counts must match, got 1 and 0",
    ),
    "face_adjacency_projections_short_unshared": (
        lambda device: od.adjacency.face_adjacency_projections(
            *_two_face_strip(device),
            face_adjacency=_one_row([0, 1], device),
            face_adjacency_edges=_one_row([1, 2], device),
            face_adjacency_unshared=_no_rows(device),
        ),
        "row count must match",
    ),
    "sorted_face_edge_keys_non_positive_vertex_count": (
        lambda device: od.adjacency.sorted_face_edge_keys(
            wp.array([0, 1, 2], dtype=wp.int32, device=device), n_vertices=0
        ),
        "n_vertices must be positive, got 0",
    ),
}


@pytest.mark.parametrize("case", list(_INVALID_CALLS))
def test_invalid_arguments_raise(device: str, case: str) -> None:
    """Not a library comparison: each documented ``ValueError``, with its message."""
    call, message = _INVALID_CALLS[case]
    with pytest.raises(ValueError, match=message):
        call(device)


def test_require_paired_adjacency_accepts_both_and_neither(device: str) -> None:
    """
    Not a library comparison: no reference takes a precomputed face-adjacency pair at all.

    The two accepting cases as well as the raise, because a validator that rejects everything
    passes a test written around the raise alone.
    """
    pair_wp = odt.empty_2d((0, 2), wp.int32, device=device)
    od.adjacency.require_paired_adjacency(None, None)
    od.adjacency.require_paired_adjacency(pair_wp, pair_wp)
    for half in ((pair_wp, None), (None, pair_wp)):
        with pytest.raises(ValueError, match="both be provided or both omitted"):
            od.adjacency.require_paired_adjacency(*half)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("vertex_face_adjacency", "igl")
def test_vertex_face_adjacency_matches_igl(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A under the deterministic setting: the same ``(vertex_faces, offsets)`` CSR, exactly.

    ``igl.vertex_triangle_adjacency(F, n)`` returns ``(VF, NI)`` -- the payload and the offsets, in
    that order, exactly ordito's pair -- with each row's faces in ascending order, which is the
    order ordito's rows take from their stable corner sort when the setting is on. So the payloads
    are compared whole, with no per-row sort. With the setting off a row is in arrival order (a
    counting-sort scatter on a per-vertex atomic cursor), and
    ``test_vertex_face_adjacency_rows_follow_the_deterministic_setting`` pins that it holds the same
    faces. Both give ``n_vertices + 1`` offsets, so no sentinel has to be appended; an off-by-one
    there is the failure mode this function's consumers -- the decimator's normal-flip guard -- see
    as silent corruption.

    Both the supplied-``n_vertices`` call and the one that infers it (at the cost of a readback)
    are compared against igl.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_wp = mesh_wp.indices
    n_vertices = mesh_wp.points.size
    faces_np = faces_wp.numpy().reshape(-1, 3).astype(np.int64)

    payload_igl, offsets_igl = igl.vertex_triangle_adjacency(faces_np, n_vertices)
    with od.config.deterministic(True):
        answers_wp = (
            od.adjacency.vertex_face_adjacency(faces_wp, n_vertices=n_vertices),
            od.adjacency.vertex_face_adjacency(faces_wp),
        )
    for payload_wp, offsets_wp in answers_wp:
        assert np.array_equal(offsets_wp.numpy(), np.asarray(offsets_igl).ravel())
        assert np.array_equal(payload_wp.numpy(), np.asarray(payload_igl).ravel())


def test_vertex_face_adjacency_rows_follow_the_deterministic_setting(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a parity assert: deterministic rows are ascending and repeat between calls.

    The arrival-order mode holds the same faces per row, so only the order within a row depends
    on the setting. The row *contents* are compared with igl above.
    """
    _, mesh_wp = sphere_irregular
    faces_wp, n_vertices = mesh_wp.indices, mesh_wp.points.size
    with od.config.deterministic(True):
        first_wp, offsets_wp = od.adjacency.vertex_face_adjacency(faces_wp, n_vertices=n_vertices)
        second_wp, _ = od.adjacency.vertex_face_adjacency(faces_wp, n_vertices=n_vertices)
    with od.config.deterministic(False):
        arrival_wp, arrival_offsets_wp = od.adjacency.vertex_face_adjacency(
            faces_wp, n_vertices=n_vertices
        )
    first_np, offsets_np, arrival_np = first_wp.numpy(), offsets_wp.numpy(), arrival_wp.numpy()
    assert np.array_equal(second_wp.numpy(), first_np)
    assert np.array_equal(arrival_offsets_wp.numpy(), offsets_np)
    for start, stop in itertools.pairwise(offsets_np):
        assert np.all(np.diff(first_np[start:stop]) > 0)
        assert np.array_equal(np.sort(arrival_np[start:stop]), first_np[start:stop])


@pytest.mark.parametrize(
    ("n_vertices", "offsets"),
    [pytest.param(5, [0, 1, 2, 3, 3, 3], id="unreferenced"), pytest.param(0, [0], id="zero_rows")],
)
def test_vertex_face_adjacency_row_count_is_n_vertices(
    device: str, n_vertices: int, offsets: list[int]
) -> None:
    """
    The offsets have ``n_vertices + 1`` entries whatever the faces reference.

    A vertex no face touches gets an **empty row**, not a missing one: with two trailing
    unreferenced vertices the payload is unchanged and only the offsets grow, repeating the final
    value. That is the reason ``n_vertices`` is a parameter rather than inferred unconditionally.
    At ``n_vertices=0`` on a non-empty mesh the payload is zeros, not an unwritten buffer.
    """
    faces_wp = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)
    payload_wp, offsets_wp = od.adjacency.vertex_face_adjacency(faces_wp, n_vertices=n_vertices)
    assert np.array_equal(offsets_wp.numpy(), np.array(offsets, dtype=np.int32))
    assert np.array_equal(np.sort(payload_wp.numpy()), np.zeros(3, dtype=np.int32))


@pytest.mark.parametrize("deterministic", [True, False])
def test_vertex_face_adjacency_from_counts_is_the_counted_form(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], deterministic: bool
) -> None:
    """
    Ordito against ordito: the from-counts entry is the second half of the counted one.

    ``vertex_face_adjacency`` carries the oracle (igl, above); this pins that handing it the corner
    counts taken on the host builds the same CSR, bit for bit under the deterministic setting and
    as the same row sets without it, and leaves the counts as it found them.
    """
    _, mesh_wp = sphere_irregular
    faces_wp, n_vertices = mesh_wp.indices, mesh_wp.points.size
    counts_np = np.bincount(faces_wp.numpy(), minlength=n_vertices).astype(np.int32)
    assert int(counts_np.max()) > int(counts_np.min()) > 0
    counts_wp = wp.array(counts_np, dtype=wp.int32, device=faces_wp.device)
    with od.config.deterministic(deterministic):
        payload_wp, offsets_wp = od.adjacency.vertex_face_adjacency_from_counts(faces_wp, counts_wp)
        expected_wp, expected_offsets_wp = od.adjacency.vertex_face_adjacency(
            faces_wp, n_vertices=n_vertices
        )
    offsets_np, payload_np, expected_np = (
        offsets_wp.numpy(),
        payload_wp.numpy(),
        expected_wp.numpy(),
    )
    assert np.array_equal(offsets_np, expected_offsets_wp.numpy())
    if deterministic:
        assert np.array_equal(payload_np, expected_np)
    for start, stop in itertools.pairwise(offsets_np):
        assert np.array_equal(np.sort(payload_np[start:stop]), np.sort(expected_np[start:stop]))
    assert np.array_equal(counts_wp.numpy(), counts_np)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_adjacency_unshared", "trimesh")
def test_face_adjacency_unshared(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """Class A: the off-edge corner of each adjacent face, elementwise after a row sort."""
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    adjacency_tm = mesh_tm.face_adjacency
    unshared_tm = mesh_tm.face_adjacency_unshared.astype(np.int32)

    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(
        mesh_wp.indices, return_edges=True
    )
    unshared_precomputed_wp = od.adjacency.face_adjacency_unshared(
        mesh_wp.indices, face_adjacency=adjacency_wp, face_adjacency_edges=adjacency_edges_wp
    )
    order_tm = _adjacency_order(adjacency_tm)
    order_wp = _adjacency_order(adjacency_wp.numpy())
    assert np.array_equal(unshared_precomputed_wp.numpy()[order_wp], unshared_tm[order_tm])

    # The table-free path must agree **row for row**, not merely as a set: callers pair its output
    # with a separately-computed face_adjacency, so a permutation between the two would silently
    # mis-associate every row.
    unshared_wp = od.adjacency.face_adjacency_unshared(mesh_wp.indices)
    assert np.array_equal(unshared_wp.numpy(), unshared_precomputed_wp.numpy())


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_adjacency", "igl")
@pytest.mark.parity("face_adjacency_unshared", "igl")
def test_face_adjacency_and_unshared_match_igl(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B on both: igl's per-corner table decoded into ordito's pair list and off-edge corners.

    ``igl.triangle_triangle_adjacency`` returns ``(TT, TTi)`` in a ``(n_faces, 3)`` **corner**
    layout: ``TT[f, i]`` is the face across edge ``i`` of face ``f`` (``-1`` on a boundary) and
    ``TTi[f, i]`` is that edge's index within the neighbour. Two named transforms turn it into what
    ordito returns, and both are exact:

    1. **pairs** -- collect ``(f, TT[f, i])`` over every corner with a neighbour, sort each pair and
       deduplicate. Every interior pair appears exactly twice in igl's table (once per side), so the
       deduplicated count must equal ordito's row count, which the assert checks by shape before
       comparing values.
    2. **unshared corners** -- igl's edge ``i`` of face ``f`` runs ``(F[f, i], F[f, (i + 1) % 3])``,
       so the vertex *off* that edge is ``F[f, (i + 2) % 3]``. Reading that for both sides of a pair
       gives ordito's ``face_adjacency_unshared`` row.

    The second transform is the one worth pinning: the ``(i + 2) % 3`` offset depends on igl's edge
    numbering convention, and getting it wrong yields a table that is a *cyclic shift* of the right
    answer -- still a valid-looking set of vertex indices, and still one vertex per face.

    ``MESHES`` covers a closed (``sphere_irregular``) and a bounded (``saddle_graded``) mesh, so the
    ``-1`` boundary entries are exercised rather than assumed away. The shared edge of every pair
    is checked through ``TTi`` too: igl's edge ``TTi[f, i]`` of the neighbour is edge ``i`` of
    ``f`` reversed, and both are ordito's ``face_adjacency_edges`` row once sorted.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = mesh_wp.indices.numpy().reshape(-1, 3).astype(np.int64)

    neighbours_igl, corners_igl = igl.triangle_triangle_adjacency(faces_np)
    has_neighbour = neighbours_igl >= 0
    face_of_corner = np.broadcast_to(np.arange(faces_np.shape[0])[:, None], neighbours_igl.shape)[
        has_neighbour
    ]
    pairs_igl = np.unique(
        np.sort(np.stack([face_of_corner, neighbours_igl[has_neighbour]], axis=1), axis=1), axis=0
    )
    # The off-edge corner of face f across its edge i, keyed by (f, neighbour).
    off_edge_igl = {
        (int(f), int(neighbours_igl[f, i])): int(faces_np[f, (i + 2) % 3])
        for f in range(faces_np.shape[0])
        for i in range(3)
        if neighbours_igl[f, i] >= 0
    }

    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(
        mesh_wp.indices, return_edges=True
    )
    unshared_wp = od.adjacency.face_adjacency_unshared(
        mesh_wp.indices, face_adjacency=adjacency_wp, face_adjacency_edges=adjacency_edges_wp
    )
    adjacency_np = adjacency_wp.numpy()

    assert np.array_equal(lexsort_rows(np.sort(adjacency_np, axis=1)), pairs_igl)
    assert np.array_equal(
        unshared_wp.numpy(),
        np.array(
            [
                [off_edge_igl[(int(a), int(b))], off_edge_igl[(int(b), int(a))]]
                for a, b in adjacency_np
            ],
            dtype=np.int32,
        ),
    )
    # TTi is the neighbour's edge index: that edge is edge i of f reversed, and the shared edge
    # keyed by its pair is ordito's face_adjacency_edges row.
    shared_igl = {}
    for f, i in zip(*np.nonzero(has_neighbour), strict=True):
        g, j = int(neighbours_igl[f, i]), int(corners_igl[f, i])
        edge_f = (int(faces_np[f, i]), int(faces_np[f, (i + 1) % 3]))
        assert (int(faces_np[g, (j + 1) % 3]), int(faces_np[g, j])) == edge_f
        shared_igl[(int(f), g)] = tuple(sorted(edge_f))
    assert [tuple(sorted(edge)) for edge in adjacency_edges_wp.numpy().tolist()] == [
        shared_igl[(int(a), int(b))] for a, b in adjacency_np
    ]


def test_face_adjacency_unshared_duplicate_faces(device: str) -> None:
    """
    Two coincident triangles: the answer follows the *recorded shared edge*, not a set difference.

    The pair meets across all three of its edges, so three adjacency rows are reported and each
    one's unshared vertex is the corner off *that* edge -- ``[[2, 2], [1, 1], [0, 0]]``, which is
    what ``trimesh.graph.face_adjacency_unshared`` returns for this mesh. A "vertex of one face
    absent from the other" rule would give ``-1`` three times, since no vertex of either face is
    absent from the other; this is the only input class where the two rules diverge, and it is why
    the table-free kernel derives the shared edge from the *edge* index rather than the face pair.

    Both the tabled and table-free paths are checked, since only the former existed when this
    behaviour was first pinned.
    """
    faces_np = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=device)
    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(faces_wp, return_edges=True)
    unshared_tabled_wp = od.adjacency.face_adjacency_unshared(
        faces_wp, face_adjacency=adjacency_wp, face_adjacency_edges=adjacency_edges_wp
    )
    unshared_wp = od.adjacency.face_adjacency_unshared(faces_wp)

    assert adjacency_wp.shape == (3, 2)
    assert np.array_equal(adjacency_wp.numpy(), np.tile(np.array([0, 1], dtype=np.int32), (3, 1)))
    # The off-edge corner of {0, 1, 2}, computed independently in NumPy, for both faces of the pair.
    off_edge_np = np.array(
        [[int(3 - edge[0] - edge[1])] * 2 for edge in adjacency_edges_wp.numpy()], dtype=np.int32
    )
    assert np.array_equal(unshared_tabled_wp.numpy(), off_edge_np)
    assert np.array_equal(unshared_wp.numpy(), off_edge_np)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_adjacency_angles", "trimesh")
def test_face_adjacency_angles(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: row for row, since ``face_adjacency`` is trimesh's own order.

    Both enumerate the pairs by ``edges_unique`` row, so the adjacency tables are asserted equal
    first and the angle arrays then compared positionally. Measured agreement 5.4e-07
    (``sphere_irregular``) and 7.8e-08 (``saddle_graded``), both devices, all of it ordito's
    float32 normals: trimesh is within 3e-08 of an exact ``atan2`` over float64 normals.

    Ordito against ordito on the precomputed paths as well: supplying ``face_normals``, with the
    adjacency or without it (the pairs then come off the sorted halfedge keys), takes the same
    route as deriving them, and each result is compared against trimesh the same way.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    angles_tm = mesh_tm.face_adjacency_angles
    assert np.ptp(angles_tm) > 1e-3

    adjacency_wp = od.adjacency.face_adjacency(mesh_wp.indices)
    face_normals_wp, _ = od.triangles.face_normals_and_areas(mesh_wp.points, mesh_wp.indices)
    angles_wp = od.adjacency.face_adjacency_angles(
        mesh_wp.points, mesh_wp.indices, face_adjacency=adjacency_wp
    )
    angles_precomputed_wp = od.adjacency.face_adjacency_angles(
        mesh_wp.points, mesh_wp.indices, face_adjacency=adjacency_wp, face_normals=face_normals_wp
    )
    angles_normals_only_wp = od.adjacency.face_adjacency_angles(
        mesh_wp.points, mesh_wp.indices, face_normals=face_normals_wp
    )
    assert np.allclose(angles_wp.numpy(), angles_precomputed_wp.numpy(), rtol=1e-5, atol=1e-5)

    assert np.array_equal(adjacency_wp.numpy(), mesh_tm.face_adjacency)
    for result_wp in (angles_wp, angles_precomputed_wp, angles_normals_only_wp):
        assert np.allclose(result_wp.numpy(), angles_tm, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "torus_irregular_holes"])
def test_face_adjacency_angles_reads_the_normals_it_is_given(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: no reference takes face normals apart from the mesh they belong to.

    Supplied normals are random unit vectors, unrelated to the faces, so a path that formed its
    normals from the positions instead of reading ``face_normals`` fails here while matching every
    test that passes the mesh's own normals. The oracle is ``atan2(|a x b|, a . b)`` in float64
    over ``face_adjacency``'s rows, lower face first. Both the supplied-adjacency path and the
    derived one (the pairs off the sorted halfedge keys) are held to it, and to each other.
    ``torus_irregular_holes`` adds boundary edges, which own no row.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_faces = faces_wp.size // 3
    rng = np.random.default_rng(7)
    normals_np = rng.normal(size=(n_faces, 3))
    normals_np = (normals_np / np.linalg.norm(normals_np, axis=1, keepdims=True)).astype(np.float32)
    normals_wp = wp.array(normals_np, dtype=wp.vec3, device=faces_wp.device)

    adjacency_np = od.adjacency.face_adjacency(faces_wp).numpy()
    a_np = normals_np[adjacency_np[:, 0]].astype(np.float64)
    b_np = normals_np[adjacency_np[:, 1]].astype(np.float64)
    angles_np = np.arctan2(np.linalg.norm(np.cross(a_np, b_np), axis=1), (a_np * b_np).sum(axis=1))
    assert np.ptp(angles_np) > 1.0

    derived_wp = od.adjacency.face_adjacency_angles(vertices_wp, faces_wp, face_normals=normals_wp)
    tabled_wp = od.adjacency.face_adjacency_angles(
        vertices_wp,
        faces_wp,
        face_adjacency=od.adjacency.face_adjacency(faces_wp),
        face_normals=normals_wp,
    )
    assert np.allclose(derived_wp.numpy(), angles_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(tabled_wp.numpy(), angles_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(derived_wp.numpy(), tabled_wp.numpy(), rtol=1e-6, atol=1e-6)
    from_positions_np = od.adjacency.face_adjacency_angles(vertices_wp, faces_wp).numpy()
    assert not np.allclose(derived_wp.numpy(), from_positions_np, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_dihedral_tables_derive_the_adjacency_they_are_not_given(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: every derived-adjacency path equals the supplied-adjacency answer.

    The supplied path carries the trimesh oracle (``test_face_adjacency_angles``,
    ``test_face_adjacency_projections``, ``test_face_adjacency_convex``). With no adjacency the
    angles come straight off the sorted halfedge pairs (with or without supplied normals), and the
    projections and the convexity mask derive the ``(face_adjacency, face_adjacency_edges)`` pair
    themselves, either straight off the sorted pairs (nothing supplied) or through
    ``face_adjacency`` (only the normals supplied); each must return the supplied answer row for
    row, since all enumerate the pairs in ``face_adjacency``'s order.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    adjacency_wp, edges_wp = od.adjacency.face_adjacency(faces_wp, return_edges=True)
    face_normals_wp, _ = od.triangles.face_normals_and_areas(vertices_wp, faces_wp)

    angles_np = od.adjacency.face_adjacency_angles(
        vertices_wp, faces_wp, face_adjacency=adjacency_wp
    ).numpy()
    assert np.ptp(angles_np) > 1e-3
    derived_angles_np = od.adjacency.face_adjacency_angles(vertices_wp, faces_wp).numpy()
    normals_only_np = od.adjacency.face_adjacency_angles(
        vertices_wp, faces_wp, face_normals=face_normals_wp
    ).numpy()
    assert np.allclose(derived_angles_np, angles_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(normals_only_np, angles_np, rtol=1e-5, atol=1e-5)

    projections_np = od.adjacency.face_adjacency_projections(
        vertices_wp, faces_wp, face_adjacency=adjacency_wp, face_adjacency_edges=edges_wp
    ).numpy()
    assert np.ptp(projections_np) > 1e-6
    convex_np = od.adjacency.face_adjacency_convex(
        vertices_wp, faces_wp, face_adjacency=adjacency_wp, face_adjacency_edges=edges_wp
    ).numpy()
    for normals in (None, face_normals_wp):
        assert np.allclose(
            od.adjacency.face_adjacency_projections(
                vertices_wp, faces_wp, face_normals=normals
            ).numpy(),
            projections_np,
            rtol=1e-5,
            atol=1e-5,
        )
        assert np.array_equal(
            od.adjacency.face_adjacency_convex(vertices_wp, faces_wp, face_normals=normals).numpy(),
            convex_np,
        )


def test_dihedral_tables_of_a_lone_triangle_are_empty(device: str) -> None:
    """
    Not a library comparison: a face with no neighbour has no dihedral row to report.

    trimesh returns empty tables here too, but through an unrelated code path; the claim is ordito's
    early returns. A single triangle has faces but no adjacency, so every per-pair table is empty
    whether the adjacency is derived or supplied empty, and the shared-edge table matches.
    """
    vertices_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = wp.array([0, 1, 2], dtype=wp.int32, device=device)
    adjacency_wp, edges_wp = od.adjacency.face_adjacency(faces_wp, return_edges=True)
    assert adjacency_wp.shape == (0, 2)
    assert edges_wp.shape == (0, 2)
    assert od.adjacency.face_adjacency_angles(vertices_wp, faces_wp).shape == (0,)
    assert od.adjacency.face_adjacency_angles(
        vertices_wp, faces_wp, face_adjacency=adjacency_wp
    ).shape == (0,)
    normal_wp = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3, device=device)
    no_faces_wp = warp_empty(0, wp.int32, device)
    for faces in (faces_wp, no_faces_wp):
        angles_wp = od.adjacency.face_adjacency_angles(vertices_wp, faces, face_normals=normal_wp)
        assert angles_wp.shape == (0,)
        assert angles_wp.dtype == wp.float32
    for faces in (faces_wp, no_faces_wp):
        for normals in (None, normal_wp):
            projections_wp = od.adjacency.face_adjacency_projections(
                vertices_wp, faces, face_normals=normals
            )
            convex_wp = od.adjacency.face_adjacency_convex(vertices_wp, faces, face_normals=normals)
            assert projections_wp.shape == (0,)
            assert convex_wp.shape == (0,)
            assert convex_wp.dtype == wp.bool


@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow", "saddle_graded"])
@pytest.mark.parity(
    "face_adjacency_angles",
    "meshlib",
    benchmarked=False,
    reason="dihedralAngle answers one undirected edge per call, so a batched row "
    "would be a Python loop over the edge buffer and would price the loop rather "
    "than MeshLib -- the per-element rule. trimesh carries the timed "
    "row for this group. What MeshLib adds here is the sign, which no other "
    "reference for this group reports.",
)
def test_face_adjacency_angles_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B (an absolute value and an edge-to-pair mapping), and the sign is a second claim.

    ``dihedralAngle`` is **signed** -- negative where the two faces form a concave surface -- where
    ordito splits the quantity in two: ``face_adjacency_angles`` is the unsigned magnitude and
    [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex] carries the side. So the
    named transform is ``abs``, and the test then spends MeshLib's extra information on the *other*
    half
    of the pair, which trimesh cannot check: positive must mean convex, edge for edge.

    Measured on ``cave_cube``, whose 48 adjacency rows split 20 convex / 4 concave / 24 flat: the
    magnitudes agree to **0.0** and the sign agrees with ``face_adjacency_convex`` on every row,
    with the four concave rows at exactly -pi/2. The fixtures are chosen for that split --
    ``icosahedron`` is convex, so its every row is positive and the sign claim would test one
    branch.

    The mapping is by face *pair* rather than by index: MeshLib keys the angle by undirected edge,
    so the loop reads ``left(e)`` and ``right(e)`` and asserts every ordito row was found, which is
    what makes a missed pair a failure rather than a silently smaller comparison.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(
        mesh_wp.indices, return_edges=True, n_vertices=mesh_wp.points.size
    )
    angles_wp = od.adjacency.face_adjacency_angles(
        mesh_wp.points, mesh_wp.indices, face_adjacency=adjacency_wp
    ).numpy()
    convex_wp = od.adjacency.face_adjacency_convex(
        mesh_wp.points, mesh_wp.indices, adjacency_wp, adjacency_edges_wp
    ).numpy()

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    topology_ml, points_ml = mesh_ml.topology, mesh_ml.points
    signed_ml: dict[tuple[int, int], float] = {}
    for undirected in range(topology_ml.undirectedEdgeSize()):
        edge_ml = mm.EdgeId(2 * undirected)
        left_ml, right_ml = topology_ml.left(edge_ml), topology_ml.right(edge_ml)
        if not (left_ml.valid() and right_ml.valid()):
            continue  # a boundary edge has one face and MeshLib reports 0 for it
        pair = (int(left_ml), int(right_ml))
        signed_ml[min(pair), max(pair)] = mm.dihedralAngle(
            topology_ml, points_ml, mm.UndirectedEdgeId(undirected)
        )

    pairs_wp = [(min(map(int, row)), max(map(int, row))) for row in adjacency_wp.numpy()]
    assert len(signed_ml) == len(pairs_wp) > 0  # non-vacuity, and the mapping is a bijection
    dihedral_ml = np.array([signed_ml[pair] for pair in pairs_wp])

    assert np.allclose(angles_wp, np.abs(dihedral_ml), rtol=1e-5, atol=1e-5)
    # The sign, which is ordito's other function: positive dihedral <-> a locally convex pair --
    # where both definitions decide by a sign. ``face_adjacency_convex`` is trimesh's: convex when
    # the unshared vertex's *projection* is below ``TOLERANCE_MERGE``, an absolute length, so a
    # pair whose projection sits inside that band reads convex whatever its dihedral. The
    # projection is the dihedral times the unshared vertex's distance from the edge, which on
    # ``saddle_graded``'s needles is ~6.6e-6, so concave pairs of dihedral up to 9.4e-5 fall in the
    # band there (208 of 13 333 rows); outside it the two signs agree on every row of every fixture.
    projections_wp = od.adjacency.face_adjacency_projections(
        mesh_wp.points, mesh_wp.indices, adjacency_wp, adjacency_edges_wp
    ).numpy()
    decided = (np.abs(dihedral_ml) > 1e-6) & (np.abs(projections_wp) >= TOLERANCE_MERGE)
    assert np.array_equal((dihedral_ml > 0.0)[decided], convex_wp[decided])
    assert int((dihedral_ml < -1e-6).sum()) > 0  # both branches present, or the sign claim is one
    assert int((dihedral_ml > 1e-6).sum()) > 0


@pytest.mark.parity("face_adjacency_projections", "trimesh")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_face_adjacency_projections(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: one projection per adjacent face pair, row for row with trimesh.

    The value only means anything paired with its own row, so the adjacency tables are asserted
    equal first -- ``face_adjacency`` is trimesh's order -- which also fails if the two disagree
    about *which* pairs are adjacent.

    Ordito against ordito on the precomputed path as well: supplying ``face_adjacency_unshared`` and
    ``face_normals`` takes the same route as deriving them, and that result is compared against
    trimesh the same way.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    projections_tm = mesh_tm.face_adjacency_projections

    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(
        mesh_wp.indices, return_edges=True
    )
    projections_wp = od.adjacency.face_adjacency_projections(
        mesh_wp.points,
        mesh_wp.indices,
        face_adjacency=adjacency_wp,
        face_adjacency_edges=adjacency_edges_wp,
    )
    projections_precomputed_wp = od.adjacency.face_adjacency_projections(
        mesh_wp.points,
        mesh_wp.indices,
        face_adjacency=adjacency_wp,
        face_adjacency_edges=adjacency_edges_wp,
        face_adjacency_unshared=od.adjacency.face_adjacency_unshared(
            mesh_wp.indices, face_adjacency=adjacency_wp, face_adjacency_edges=adjacency_edges_wp
        ),
        face_normals=od.triangles.face_normals_and_areas(mesh_wp.points, mesh_wp.indices)[0],
    )
    assert np.allclose(
        projections_wp.numpy(), projections_precomputed_wp.numpy(), rtol=1e-5, atol=1e-5
    )

    assert np.array_equal(adjacency_wp.numpy(), mesh_tm.face_adjacency)
    for result_wp in (projections_wp, projections_precomputed_wp):
        assert np.allclose(result_wp.numpy(), projections_tm, rtol=1e-5, atol=1e-5)


def test_face_adjacency_projections_degenerate_second_face(device: str) -> None:
    """
    A degenerate second face's ``-1`` ``face_adjacency_unshared`` entry must not read out of bounds.

    ``vertices[-1]`` would otherwise be read; the row reports as ``+inf``
    instead, so it never registers as locally convex.
    """
    vertices_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = wp.array(np.array([0, 1, 2, 1, 2, 0], dtype=np.int32), dtype=wp.int32, device=device)
    adjacency_wp = odt.as_array2d(
        wp.array(np.array([[0, 1]], dtype=np.int32), device=device), wp.int32
    )
    adjacency_edges_wp = odt.as_array2d(
        wp.array(np.array([[1, 2]], dtype=np.int32), device=device), wp.int32
    )
    unshared_wp = odt.as_array2d(
        wp.array(np.array([[0, -1]], dtype=np.int32), device=device), wp.int32
    )
    projections_wp = od.adjacency.face_adjacency_projections(
        vertices_wp,
        faces_wp,
        face_adjacency=adjacency_wp,
        face_adjacency_edges=adjacency_edges_wp,
        face_adjacency_unshared=unshared_wp,
    )
    assert np.isposinf(projections_wp.numpy()[0])

    convex_wp = od.adjacency.face_adjacency_convex(
        vertices_wp,
        faces_wp,
        face_adjacency=adjacency_wp,
        face_adjacency_edges=adjacency_edges_wp,
        face_adjacency_unshared=unshared_wp,
    )
    assert not bool(convex_wp.numpy()[0])


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_adjacency_convex", "trimesh")
def test_face_adjacency_convex(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the per-pair convexity flag, row for row like the projections above.

    The adjacency tables are asserted equal first, as in [`test_face_adjacency_projections`].
    Non-vacuous by an
    assert on each fixture: both ``sphere_irregular``'s bumps and ``saddle_graded``'s saddle hold
    convex and concave pairs, so the boolean is exercised both ways on every case.

    Ordito against ordito on the precomputed path as well: supplying ``face_adjacency_unshared`` and
    ``face_normals`` gives the identical mask, which is compared against trimesh the same way.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    convex_tm = mesh_tm.face_adjacency_convex
    assert convex_tm.any()  # both answers present
    assert not convex_tm.all()

    adjacency_wp, adjacency_edges_wp = od.adjacency.face_adjacency(
        mesh_wp.indices, return_edges=True
    )
    convex_wp = od.adjacency.face_adjacency_convex(
        mesh_wp.points,
        mesh_wp.indices,
        face_adjacency=adjacency_wp,
        face_adjacency_edges=adjacency_edges_wp,
    )
    convex_precomputed_wp = od.adjacency.face_adjacency_convex(
        mesh_wp.points,
        mesh_wp.indices,
        face_adjacency=adjacency_wp,
        face_adjacency_edges=adjacency_edges_wp,
        face_adjacency_unshared=od.adjacency.face_adjacency_unshared(
            mesh_wp.indices, face_adjacency=adjacency_wp, face_adjacency_edges=adjacency_edges_wp
        ),
        face_normals=od.triangles.face_normals_and_areas(mesh_wp.points, mesh_wp.indices)[0],
    )
    assert np.array_equal(convex_wp.numpy(), convex_precomputed_wp.numpy())

    assert np.array_equal(adjacency_wp.numpy(), mesh_tm.face_adjacency)
    for result_wp in (convex_wp, convex_precomputed_wp):
        assert np.array_equal(result_wp.numpy(), convex_tm)


def _face_labels_np(faces_np: np.ndarray) -> np.ndarray:
    """
    Label the face dual graph with scipy: shared edges become entries, then a component pass.

    Written out rather than taken from a library because no reference builds the dual *and* labels
    it in one call except igl's ``facet_components`` -- which is another half of the comparison
    below, so reusing it would be comparing igl with itself. This is the same two-phase shape
    ordito's function has and the same one ``benchmarks/test_graph.py`` times on the scipy row.
    """
    edges_np = np.sort(
        np.concatenate((faces_np[:, [0, 1]], faces_np[:, [1, 2]], faces_np[:, [2, 0]])), axis=1
    )
    owner_np = np.tile(np.arange(faces_np.shape[0]), 3)
    order_np = np.lexsort((edges_np[:, 1], edges_np[:, 0]))
    edges_np, owner_np = edges_np[order_np], owner_np[order_np]
    shared_np = np.flatnonzero(np.all(edges_np[1:] == edges_np[:-1], axis=1))
    dual_np = sp.coo_matrix(
        (np.ones(shared_np.size, dtype=np.int8), (owner_np[shared_np], owner_np[shared_np + 1])),
        shape=(faces_np.shape[0], faces_np.shape[0]),
    ).tocsr()
    return sp.csgraph.connected_components(dual_np)[1]


def _face_labels_ml(components_ml: Iterable[mm.BitSet], n_faces: int) -> np.ndarray:
    """Decode MeshLib's vector of ``FaceBitSet`` components into a per-face label array."""
    labels_np = np.full(n_faces, -1, dtype=np.int64)
    for label, component_ml in enumerate(components_ml):
        labels_np[meshlib_bitset_to_numpy(component_ml, n_faces)] = label
    return labels_np


def _two_copies(mesh_tm: tm.Trimesh) -> tm.Trimesh:
    """``mesh_tm`` and a disjoint translated copy of it, as one mesh."""
    doubled_tm = tm.util.concatenate([mesh_tm, mesh_tm.copy().apply_translation([10.0, 0.0, 0.0])])
    assert isinstance(doubled_tm, tm.Trimesh)
    return doubled_tm


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_connected_component_labels", "igl", "meshlib", "pyvista")
@pytest.mark.parity("face_connected_component_labels_depth", "igl", "scipy")
def test_face_connected_component_labels_matches_igl_scipy_meshlib_and_pyvista(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, mesh_name: str
) -> None:
    """
    Class A against igl, scipy and pyvista (``od.equality.partitions_equal``), Class B on MeshLib.

    Every reference numbers components its own way, so each comparison is of partitions, up to the
    names of their labels (``od.equality.partitions_equal``). ordito's label propagation names
    each component after a representative face, so on a two-component mesh it returns e.g.
    ``{0, 12}``.

    - **igl**: ``igl.facet_components`` numbers ``0..k-1`` in its own traversal order and returns
      ``(n_components, labels)`` -- the count **first**, which is the unpacking trap here. Its
      traversal starts each component at its smallest unvisited face, so its label is exactly the
      **rank** of ordito's (the component's smallest face id) among the distinct labels: the
      named transform ``np.unique(..., return_inverse=True)``, asserted equal, not only the
      partition. A dense ``0..k-1`` output is therefore one scan away; measured on CUDA it adds a
      root-flag launch, an ``int32`` scan and a gather (1.9x the call at 328 k faces, host
      bound; 1.03x at 5.2 M), which is why the representative id stays the label.
    - **scipy** is a genuinely different decomposition of the work: it builds the dual graph
      explicitly (see [`_face_labels_np`]) and then labels it, where igl does both internally and
      ordito does both on the device. That is why the ``*_depth`` group -- whose benchmark rows are
      all build-included -- claims both libraries here.
    - **MeshLib**: ``getAllComponents`` with ``FaceIncidence.PerEdge``, ordito's rule (see
      [`test_face_connected_component_labels_is_per_edge`] for the input that separates it from
      ``PerVertex``). The result is a vector of ``FaceBitSet`` in MeshLib's own order, each padded
      to the face domain, its index taken as the label: decoding the bitsets is the Class B
      transform.
      Note the overload set -- a second form takes
      ``maxComponentCount`` and returns a ``(components, count)`` **tuple**, so the result's type is
      asserted by unpacking it as a plain sequence here.
    - **pyvista**: ``connectivity('all')`` writes a ``RegionId`` **cell** array numbered ``0..k-1``
      whose numbering is neither ordito's nor igl's -- measured on two disjoint spheres it labels
      the *first* component ``1``, so even a pack-by-first-appearance comparison fails and only the
      partition is shared (pyvista ships its own ``pack_labels`` for the same reason).

    Each fixture and its two-copy union are checked, because a labelling that collapsed everything
    into one component would pass on a single-component fixture alone (``cave_cube`` is two
    components already, its union four). On the union, ordito
    against ordito: compressing the pre-hooked forest changes no label.
    ``connected_components.ecl_compress`` runs between the pre-hook and the hook only from
    ``ECL_COMPRESS_FROM`` faces, which no fixture reaches, so the threshold is lowered to force it.
    """
    from ordito.kernels.algorithms import connected_components as kernel_cc

    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_wp = mesh_wp.indices
    faces_np = faces_wp.numpy().reshape(-1, 3).astype(np.int64)
    n_faces = faces_np.shape[0]

    n_components_igl, labels_igl = igl.facet_components(faces_np)
    components_ml = mm.getAllComponents(
        mm.MeshPart(trimesh_to_meshlib(mesh_tm)), mm.MeshComponents.FaceIncidence.PerEdge
    )
    labels_pv = np.asarray(trimesh_to_pyvista(mesh_tm).connectivity("all").cell_data["RegionId"])
    labels_wp = od.adjacency.face_connected_component_labels(faces_wp).numpy()

    assert n_components_igl == len(components_ml) == np.unique(labels_wp).size
    assert _partitions_equal(labels_wp, np.asarray(labels_igl).ravel(), faces_wp.device)
    # Stronger than the partition: igl's dense label is the rank of ordito's (smallest face id).
    assert np.array_equal(np.unique(labels_wp, return_inverse=True)[1], np.ravel(labels_igl))
    assert _partitions_equal(labels_wp, _face_labels_np(faces_np), faces_wp.device)
    assert _partitions_equal(labels_wp, _face_labels_ml(components_ml, n_faces), faces_wp.device)
    assert _partitions_equal(labels_wp, labels_pv, faces_wp.device)

    # Two disjoint copies: the labelling must split them, which a constant output would not.
    doubled_tm = _two_copies(mesh_tm)
    doubled_np = doubled_tm.faces.astype(np.int64)
    doubled_wp = wp.array(
        np.ascontiguousarray(doubled_np.reshape(-1), dtype=np.int32),
        dtype=wp.int32,
        device=faces_wp.device,
    )
    n_doubled_igl, labels_doubled_igl = igl.facet_components(doubled_np)
    doubled_ml = mm.getAllComponents(
        mm.MeshPart(trimesh_to_meshlib(doubled_tm)), mm.MeshComponents.FaceIncidence.PerEdge
    )
    labels_doubled_pv = np.asarray(
        trimesh_to_pyvista(doubled_tm).connectivity("all").cell_data["RegionId"]
    )
    labels_doubled_wp = od.adjacency.face_connected_component_labels(doubled_wp).numpy()

    assert n_doubled_igl == 2 * n_components_igl
    assert len(doubled_ml) == 2 * len(components_ml)
    assert np.unique(labels_doubled_pv).size == 2 * n_components_igl
    assert _partitions_equal(
        labels_doubled_wp, np.asarray(labels_doubled_igl).ravel(), faces_wp.device
    )
    assert np.array_equal(
        np.unique(labels_doubled_wp, return_inverse=True)[1], np.ravel(labels_doubled_igl)
    )
    assert _partitions_equal(labels_doubled_wp, _face_labels_np(doubled_np), faces_wp.device)
    assert _partitions_equal(
        labels_doubled_wp, _face_labels_ml(doubled_ml, 2 * n_faces), faces_wp.device
    )
    assert _partitions_equal(labels_doubled_wp, labels_doubled_pv, faces_wp.device)

    monkeypatch.setattr(kernel_cc, "ECL_COMPRESS_FROM", 0)
    compressed_wp = od.adjacency.face_connected_component_labels(doubled_wp).numpy()
    assert np.unique(labels_doubled_wp).size >= 2
    assert np.array_equal(compressed_wp, labels_doubled_wp)


@pytest.mark.parametrize("mesh_name", [*MESHES, "bowtie"])
@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parity("face_connected_component_labels", "open3d")
def test_face_connected_component_labels_matches_open3d(
    request: pytest.FixtureRequest, device: str, mesh_name: str, copies: int
) -> None:
    """
    Class A (``od.equality.partitions_equal``): ``cluster_connected_triangles``' cluster ids.

    open3d connects triangles that share an edge, ordito's rule: the bow-tie, two triangles meeting
    at one vertex, is two clusters on both sides. Its numbering is its own (``0..k-1``), so the
    partitions are compared, up to label names, and its per-cluster triangle counts against
    ordito's. Non-vacuous: the two-copy union and the bow-tie have two components each, asserted
    on the reference, so a labelling that collapsed everything would fail.
    """
    if mesh_name == "bowtie":
        mesh_tm = tm.Trimesh(
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0],
                ]
            ),
            np.array([[0, 1, 2], [0, 3, 4]]),
            process=False,
        )
    else:
        mesh_tm, _ = request.getfixturevalue(mesh_name)
    if copies == 2:
        mesh_tm = _two_copies(mesh_tm)
    faces_wp = wp.array(
        np.ascontiguousarray(mesh_tm.faces.reshape(-1), dtype=np.int32),
        dtype=wp.int32,
        device=device,
    )
    labels_wp = od.adjacency.face_connected_component_labels(faces_wp).numpy()
    labels_o3d, counts_o3d, _areas_o3d = trimesh_to_open3d(mesh_tm).cluster_connected_triangles()
    labels_o3d, counts_o3d = np.asarray(labels_o3d), np.asarray(counts_o3d)

    assert counts_o3d.size == (2 if mesh_name == "bowtie" else 1) * copies
    assert _partitions_equal(labels_wp, labels_o3d, device)
    assert np.array_equal(np.sort(np.unique(labels_wp, return_counts=True)[1]), np.sort(counts_o3d))


def _partitions_equal(
    labels_np: np.ndarray, reference_np: np.ndarray, device: wp.DeviceLike
) -> bool:
    """Whether two labellings, uploaded to ``device``, induce the same partition."""
    labels_a_wp, labels_b_wp = (
        wp.array(np.asarray(labels).astype(np.int32), dtype=wp.int32, device=device)
        for labels in (labels_np, reference_np)
    )
    return od.equality.partitions_equal(labels_a_wp, labels_b_wp)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow"])
def test_face_connected_component_labels_takes_precomputed_mates(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Ordito against ordito: given ``mates`` reproduce the labels derived here.

    The derived labels are pinned to the reference libraries above; this pins the ``mates``
    keyword to them, and its length check to a short table.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    faces_wp = mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, mesh_wp.points.size)
    derived_np = od.adjacency.face_connected_component_labels(faces_wp).numpy()
    supplied_np = od.adjacency.face_connected_component_labels(faces_wp, mates=mates_wp).numpy()
    assert np.unique(derived_np).size > 1  # not vacuous
    assert np.array_equal(supplied_np, derived_np)
    short_wp = wp.array(mates_wp.numpy()[:-3], dtype=wp.int32, device=faces_wp.device)
    with pytest.raises(ValueError, match="mates must have one entry per halfedge"):
        od.adjacency.face_connected_component_labels(faces_wp, mates=short_wp)


def test_face_connected_component_labels_is_per_edge(device: str) -> None:
    """
    Class B against MeshLib: the pair that pins *which* incidence rule ordito implements.

    ``getAllComponents`` takes a ``FaceIncidence`` and the two settings are different operations,
    not two tunings: ``PerEdge`` connects faces sharing an edge, which is ordito's rule, and
    ``PerVertex`` connects faces sharing a single vertex. On a bowtie -- two triangles meeting at
    one vertex -- they read **2** components and **1**, and ordito reads 2. No other reference in
    this module exposes that choice, so this is the only test that can fail if the convention ever
    drifts.
    """
    bowtie_vertices_np = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )
    bowtie_faces_np = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int32)
    bowtie_ml = mm.MeshPart(numpy_to_meshlib(bowtie_vertices_np, bowtie_faces_np))
    bowtie_wp = wp.array(
        np.ascontiguousarray(bowtie_faces_np.reshape(-1)), dtype=wp.int32, device=device
    )
    per_edge_ml = mm.getAllComponents(bowtie_ml, mm.MeshComponents.FaceIncidence.PerEdge)
    per_vertex_ml = mm.getAllComponents(bowtie_ml, mm.MeshComponents.FaceIncidence.PerVertex)
    assert (len(per_edge_ml), len(per_vertex_ml)) == (2, 1)
    labels_wp = od.adjacency.face_connected_component_labels(bowtie_wp).numpy()
    assert same_partition(labels_wp, _face_labels_ml(per_edge_ml, 2))
    assert np.unique(labels_wp).size == 2


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("bounded", [False, True])
def test_sorted_face_edge_keys(
    request: pytest.FixtureRequest, mesh_name: str, bounded: bool
) -> None:
    """
    Class A against ``numpy.argsort(kind="stable")`` of trimesh's sorted halfedge rows, packed.

    The bounded arm packs against the vertex count and sorts only the low bits that radix needs;
    the unbounded arm packs against the pair radix and sorts all 64. Both must give the stable
    order of the same rows, so the permutation is compared exactly, and the keys against the
    packing the radix implies.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    edges_np = np.sort(mesh_tm.edges, axis=1).astype(np.uint64)
    n_vertices = len(mesh_tm.vertices)
    radix = np.uint64(n_vertices) if bounded else np.uint64(1 << 32)
    keys_np = edges_np[:, 0] + edges_np[:, 1] * radix
    order_np = np.argsort(keys_np, kind="stable")
    assert np.unique(keys_np).size < keys_np.size

    sorted_wp, order_wp = od.adjacency.sorted_face_edge_keys(
        mesh_wp.indices, n_vertices=n_vertices if bounded else None
    )
    assert np.array_equal(order_wp.numpy(), order_np)
    assert np.array_equal(sorted_wp.numpy(), keys_np[order_np])


def _hub_faces(n_spokes: int) -> np.ndarray:
    """Return a closed fan's faces, their last vertex on every one."""
    rim_np = np.arange(n_spokes)
    return np.stack([np.full(n_spokes, n_spokes), rim_np, np.roll(rim_np, -1)], axis=1)


@pytest.mark.parametrize("case", ["scrambled", "degenerate", "hub", "out_of_range", "far"])
def test_sorted_face_edge_keys_by_buckets(
    monkeypatch: pytest.MonkeyPatch, device: str, case: str
) -> None:
    """
    Ordito against ordito: a large mesh's counting sort leaves the radix sort's keys and halfedges.

    ``test_sorted_face_edge_keys`` carries the oracle for the radix sort, which every fixture is
    small enough to take, so the size gate is forced each way. ``degenerate`` repeats faces and adds
    self-edges and unreferenced vertices, where only the halfedge tells equal keys apart. A hub, an
    index past the vertices, and a scrambled mesh past the cache are the radix sort's own.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the CPU keeps the radix sort")
    rng = np.random.default_rng(5)
    faces_np = np.asarray(tm.creation.icosphere(3).faces)
    n_vertices = int(faces_np.max()) + 1
    if case == "hub":
        faces_np = _hub_faces(300)
        n_vertices = 301
    elif case == "degenerate":
        faces_np = np.vstack([faces_np, faces_np[:200], [[0, 0, 1], [2, 2, 2], [1, 0, 0]]])
        n_vertices += 7
    if case != "hub":
        faces_np = rng.permutation(n_vertices)[faces_np][rng.permutation(len(faces_np))]
    if case == "out_of_range":
        faces_np[17, 1] = n_vertices
    faces_wp = wp.array(faces_np.astype(np.int32).ravel(), dtype=wp.int32, device=device)
    radix_keys_wp, radix_order_wp = od.adjacency.sorted_face_edge_keys(
        faces_wp, n_vertices=n_vertices
    )

    monkeypatch.setattr(_common, "EDGE_BUCKETS_FROM_HALFEDGES", 0)
    if case == "far":
        monkeypatch.setattr(_common, "_EDGE_BUCKETS_ORDERED_FROM_HALFEDGES", 0)
        faces_np = np.tile(faces_np, (4, 1))  # enough faces to sample a few
        faces_wp = wp.array(faces_np.astype(np.int32).ravel(), dtype=wp.int32, device=device)
    keys_wp, order_wp = _launch.sort_buffers(faces_wp.size, wp.uint64, device)
    bucketed = _common.bucket_sorted_edge_keys(faces_wp, n_vertices, keys_wp, order_wp)
    assert bucketed == (case in ("scrambled", "degenerate"))
    if case == "far":
        return
    # Whichever sort ran, the public answer is the same.
    keys_wp, order_wp = od.adjacency.sorted_face_edge_keys(faces_wp, n_vertices=n_vertices)
    assert np.array_equal(keys_wp.numpy(), radix_keys_wp.numpy())
    assert np.array_equal(order_wp.numpy(), radix_order_wp.numpy())
    if case != "out_of_range":
        edges_wp, inverse_wp = od.edges.edges_unique(faces_wp)
        edges_np = np.sort(faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        assert np.array_equal(edges_wp.numpy()[inverse_wp.numpy()], edges_np)


@pytest.mark.parametrize("case", ["irregular", "nonmanifold", "hub", "out_of_range", "scrambled"])
def test_unique_edges_by_buckets(monkeypatch: pytest.MonkeyPatch, device: str, case: str) -> None:
    """
    Ordito against ordito: the edges numbered in buckets are the sort's, for every table over them.

    ``test_edges_unique`` and ``test_face_adjacency`` hold the oracles for whichever build runs;
    this pins the two to each other bit for bit: the unique edges with their inverse and counts,
    their lengths, and the pairs of faces with their shared edges. ``nonmanifold`` repeats faces and
    adds self-edges and unreferenced vertices, so edges of one, two, three and more halfedges occur.
    A hub, an index past the vertices and a scrambled mesh past the cache are the sort's own.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the CPU keeps the radix sort")
    rng = np.random.default_rng(11)
    faces_np = np.asarray(tm.creation.icosphere(4 if case == "scrambled" else 3).faces)[:-40]
    n_vertices = int(faces_np.max()) + 1
    if case == "hub":
        faces_np, n_vertices = _hub_faces(300), 301
    elif case == "nonmanifold":
        faces_np = np.vstack([faces_np, faces_np[:200], faces_np[:50], [[0, 0, 1], [2, 2, 2]]])
        n_vertices += 7
    if case != "hub":
        faces_np = rng.permutation(n_vertices)[faces_np][rng.permutation(len(faces_np))]
    if case == "out_of_range":
        faces_np[17, 1] = 2_000_000_000  # an unchecked write there would fault
    if case == "scrambled":
        monkeypatch.setattr(_common, "_EDGE_BUCKETS_ORDERED_FROM_HALFEDGES", 0)
    faces_wp = wp.array(faces_np.astype(np.int32).ravel(), dtype=wp.int32, device=device)
    vertices_wp = wp.array(rng.random((n_vertices, 3)), dtype=wp.vec3, device=device)
    bucketed = _common.bucket_unique_edges(faces_wp, n_vertices) is not None
    assert bucketed == (case in ("irregular", "nonmanifold"))
    if case == "out_of_range":
        with pytest.raises(ValueError, match="n_vertices"):
            od.edges.edges_unique(faces_wp, n_vertices=n_vertices)
        return

    def tables() -> list[np.ndarray]:
        return [
            table.numpy()
            for table in (
                *od.edges.edges_unique(faces_wp, n_vertices=n_vertices, return_counts=True),
                od.edges.edges_unique_length(vertices_wp, faces_wp),
                *od.adjacency.face_adjacency(faces_wp, n_vertices=n_vertices, return_edges=True),
                *od.remesh._edges_unique(  # pyright: ignore[reportPrivateUsage]
                    faces_wp, n_vertices
                ),
                *od.edges.edges_unique(faces_wp, validate=False),
                od.adjacency.face_adjacency(faces_wp),
                od.adjacency.face_adjacency_unshared(faces_wp),
                od.adjacency.face_adjacency_angles(vertices_wp, faces_wp),
                od.adjacency.face_adjacency_projections(vertices_wp, faces_wp),
                od.validation.edge_winding_consistent_mask(faces_wp),
            )
        ]

    by_buckets = tables()
    for module in (od.edges, od.adjacency, od.remesh):
        monkeypatch.setattr(module, "bucket_unique_edges", lambda *_args, **_kwargs: None)
    by_sort = tables()
    assert len(by_sort[4]) > 0
    if case == "nonmanifold":
        assert {1, 2, 3, 4} <= set(by_sort[2].tolist())
    for bucket_np, sort_np in zip(by_buckets, by_sort, strict=True):
        assert np.array_equal(bucket_np, sort_np)
