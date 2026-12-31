"""Regression tests for ``ordito.graph`` against Trimesh (CPU reference)."""

from __future__ import annotations

import itertools

import igl
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import trimesh as tm
import warp as wp
import warp.sparse as wps
from meshlib import mrmeshpy as mm

import ordito as od
import ordito.typing as odt
from ordito import _common
from tests.comparisons import same_partition
from tests.conftest import MESHES
from tests.conversions import (
    meshlib_bitset_to_numpy,
    trimesh_to_meshlib,
    trimesh_to_pymeshlab,
    warp_empty,
)


@pytest.mark.parametrize("weighted", [False, True])
def test_edges_to_csr_of_a_large_table(
    weighted: bool, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The row-by-row build of a large edge table on CUDA, forced at a small size.

    Class A against ``scipy.sparse``, over edges that repeat both ways round, are loops, or name a
    vertex outside the graph. The weights are small integers, so a sum has one answer in any order.
    """
    monkeypatch.setattr(_common, "_CSR_BY_ROWS_FROM_ENTRIES", 1)
    rng = np.random.default_rng(23)
    edges_np = rng.integers(0, 200, (500, 2)).astype(np.int32)
    edges_np[100:130] = edges_np[:30, ::-1]
    edges_np[200:210, 1] = edges_np[200:210, 0]
    edges_np[300] = [-1, 4]
    edges_np[301] = [4, 200]
    weights_np = rng.integers(1, 9, 500).astype(np.float32) if weighted else np.ones(500)
    result_wp = od.graph.edges_to_csr(
        200,
        odt.as_array2d(wp.array(edges_np, dtype=wp.int32, device=device), wp.int32),
        wp.array(weights_np, dtype=wp.float32, device=device) if weighted else None,
    )
    kept = ((edges_np >= 0) & (edges_np < 200)).all(axis=1)
    both_np = np.concatenate([edges_np[kept], edges_np[kept][:, ::-1]])
    oracle = sp.coo_matrix(
        (np.tile(weights_np[kept], 2), (both_np[:, 0], both_np[:, 1])), shape=(200, 200)
    ).tocsr()
    oracle.sort_indices()
    n_entries = result_wp.nnz_sync()
    assert n_entries == oracle.nnz < both_np.shape[0]
    assert np.array_equal(result_wp.offsets.numpy(), oracle.indptr)
    assert np.array_equal(result_wp.columns.numpy()[:n_entries], oracle.indices)
    assert np.array_equal(result_wp.values.numpy()[:n_entries], oracle.data)


@pytest.mark.parity("edges_to_neighbor_lists", "igl")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_edges_to_neighbor_lists_matches_igl(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    Class B (a named transform): ``igl.adjacency_list`` is a list of lists, this is packed.

    igl returns one Python list per vertex, already ascending; ``edges_to_neighbor_lists`` returns
    ``(neighbors, offsets)`` with **arbitrary order within a row**, which is the documented
    difference and the whole reason it is cheaper than
    [`edges_to_csr`][ordito.graph.edges_to_csr]. Sorting each row is the transform; with
    ``sort_rows=True`` there is none, and the packed buffer is igl's lists concatenated (Class A).

    The fixtures span closed/open and curved/faceted, and every one of them is **irregular**: the
    assert below pins the maximum degree strictly above the minimum, because on a mesh where every
    row has the same width a misplaced row is invisible to a row-by-row compare. ``icosahedron`` is
    excluded for exactly that reason — all twelve of its vertices have degree 5.

    Two ordito-against-ordito claims ride on the same graph, with ``edges_to_csr`` carrying the
    oracle (igl here, and scipy through ``connected_component_labels``):

    - the default builder describes ``edges_to_csr``'s graph -- same offsets, same rows up to a
      permutation -- which is the claim every caller that switched between them relies on;
    - ``sort_rows=True`` is ``edges_to_csr``'s structure *bit for bit*, because that is what
      [`neighbors.geodesic_ball`][ordito.neighbors.geodesic_ball] relies on: it emits its BFS queue
      in visit order, so a permuted adjacency row permutes its result, and
      ``curvature.principal_curvature`` then moves at the near-flat vertices where its quadric fit
      is ill conditioned. Repeating the sorted call returns the identical buffer, the property the
      default ``sort_rows=False`` has only under the deterministic setting (on for every test):
      its atomic cursor hands the slots out in thread-arrival order, which the setting fixes.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_wp.points.size
    edges_wp, _ = od.edges.edges_unique(mesh_wp.indices, n_vertices=n_vertices)

    neighbors_wp, offsets_wp = od.graph.edges_to_neighbor_lists(n_vertices, edges_wp)
    neighbors, offsets = neighbors_wp.numpy(), offsets_wp.numpy()
    adjacency_igl = igl.adjacency_list(np.asarray(mesh_tm.faces, dtype=np.int64))

    assert offsets.shape == (n_vertices + 1,)
    assert int(offsets[0]) == 0
    assert int(offsets[-1]) == neighbors.size == 2 * int(edges_wp.shape[0])
    degrees = np.diff(offsets)
    # Not a regular fixture: a constant degree would make a row-swap invisible.
    assert int(degrees.max()) > int(degrees.min()) > 0

    for v in range(n_vertices):
        row = sorted(neighbors[int(offsets[v]) : int(offsets[v + 1])].tolist())
        assert row == sorted(int(x) for x in adjacency_igl[v]), f"vertex {v} row differs"

    adjacency = od.graph.edges_to_csr(n_vertices, edges_wp)
    columns = adjacency.columns.numpy()
    assert np.array_equal(offsets, adjacency.offsets.numpy())
    for v in range(n_vertices):
        lo, hi = int(offsets[v]), int(offsets[v + 1])
        assert sorted(neighbors[lo:hi].tolist()) == sorted(columns[lo:hi].tolist())

    sorted_wp, sorted_offsets_wp = od.graph.edges_to_neighbor_lists(
        n_vertices, edges_wp, sort_rows=True
    )
    sorted_np = sorted_wp.numpy()
    assert np.array_equal(sorted_offsets_wp.numpy(), adjacency.offsets.numpy())
    assert np.array_equal(sorted_np, columns)
    # Class A on the sorted form: igl's lists, concatenated, are its buffer exactly.
    assert np.array_equal(sorted_np, np.concatenate([np.asarray(row) for row in adjacency_igl]))
    for _ in range(4):
        repeat_wp, _ = od.graph.edges_to_neighbor_lists(n_vertices, edges_wp, sort_rows=True)
        assert np.array_equal(repeat_wp.numpy(), sorted_np)


@pytest.mark.parity("edges_to_neighbor_lists", "trimesh")
@pytest.mark.parametrize("mesh_name", MESHES)
def test_edges_to_neighbor_lists_matches_trimesh(
    mesh_name: str, request: pytest.FixtureRequest
) -> None:
    """
    Class B (rows sorted): ``trimesh.graph.neighbors`` of the same unique edges.

    trimesh gathers each node's neighbours into a ``set`` and returns one list per node, in set
    order, so the named transform sorts each row; ``sort_rows=True`` is that sorted form exactly,
    compared as the concatenated rows. On unique edges the set drops nothing, so the multisets are
    the same. Both sides take trimesh's own ``edges_unique``, so the input is not ordito's.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_wp.points.size
    edges_np = np.ascontiguousarray(mesh_tm.edges_unique, dtype=np.int32)
    neighbors_tm = tm.graph.neighbors(edges_np, max_index=n_vertices)
    edges_wp = odt.as_array2d(wp.array(edges_np, dtype=wp.int32, device=mesh_wp.device), wp.int32)

    sorted_wp, offsets_wp = od.graph.edges_to_neighbor_lists(n_vertices, edges_wp, sort_rows=True)
    degrees_tm = np.array([len(row) for row in neighbors_tm])
    assert int(degrees_tm.max()) > int(degrees_tm.min()) > 0  # non-vacuity: irregular rows
    assert np.array_equal(np.diff(offsets_wp.numpy()), degrees_tm)
    assert np.array_equal(
        sorted_wp.numpy(), np.concatenate([np.sort(np.asarray(row)) for row in neighbors_tm])
    )


@pytest.mark.parametrize("case", ["irregular", "nonmanifold", "wide", "hub", "no_faces"])
def test_face_neighbor_lists_are_the_unique_edges(device: str, case: str) -> None:
    """
    Not a library comparison: ``_common.face_neighbor_lists`` against each vertex's set in NumPy.

    ``test_edges_to_neighbor_lists_matches_igl`` holds the oracle for the lists over numbered edges,
    which the CPU and a mesh with a ``hub`` take; elsewhere on CUDA a vertex sorts what its corners
    name. ``irregular`` has a rim and unreferenced vertices, ``nonmanifold`` repeats faces and adds
    degenerate ones, whose self-edge lists a vertex twice, and ``wide`` holds a vertex of 13 corners
    and one of 64, more than the registers do.
    """
    rng = np.random.default_rng(7)
    faces_np = np.asarray(tm.creation.icosphere(3).faces)[:-40]
    n_vertices = int(faces_np.max()) + 4
    if case == "nonmanifold":
        faces_np = np.vstack([faces_np, faces_np[:200], faces_np[:50], [[0, 0, 1], [2, 2, 2]]])
    for spokes in {"wide": (13, 64), "hub": (65,)}.get(case, ()):
        rim_np = n_vertices + np.arange(spokes)
        fan_np = np.stack([np.full(spokes, n_vertices + spokes), rim_np, np.roll(rim_np, -1)], 1)
        faces_np = np.vstack([faces_np, fan_np])
        n_vertices += spokes + 1
    faces_np = rng.permutation(n_vertices)[faces_np][rng.permutation(len(faces_np))]
    if case == "no_faces":
        faces_np = faces_np[:0]
    neighbors_np: list[set[int]] = [set() for _ in range(n_vertices)]
    for a, b in faces_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).tolist():
        neighbors_np[a].add(b)
        neighbors_np[b].add(a)
    expected = [sorted([*row, v] if v in row else row) for v, row in enumerate(neighbors_np)]

    faces_wp = wp.array(faces_np.astype(np.int32).ravel(), dtype=wp.int32, device=device)
    neighbors_wp, offsets_wp = _common.face_neighbor_lists(faces_wp, n_vertices)
    offsets_np = offsets_wp.numpy()
    assert np.array_equal(offsets_np, np.cumsum([0, *map(len, expected)]))
    assert neighbors_wp.numpy().tolist() == [v for row in expected for v in row]
    if wp.get_device(device).is_cuda and case != "no_faces":
        by_corners = _common._corner_neighbor_lists(  # pyright: ignore[reportPrivateUsage]
            faces_wp, n_vertices
        )
        assert (by_corners is None) == (case == "hub")


def test_edges_to_neighbor_lists_rows_repeat_under_the_deterministic_setting(device: str) -> None:
    """
    Ordito against ordito: with the setting on, the default rows are the same on every call.

    Four hubs of 3 000 spokes each, listed in a shuffled edge order, plus random chords: a hub's
    row claims its slots through one atomic cursor, so in arrival order the row would come back
    permuted from one CUDA call to the next. The setting sorts each row there, so every repeat of
    both the counted and the uncounted form equals the first, and each hub row is its spokes
    ascending (repeated spokes included); on the CPU, whose threads claim in turn, it is its spokes
    in edge order. Non-vacuity: the hub rows really are wide, past the length at which
    CUDA sorts a row with a whole block.
    """
    rng = np.random.default_rng(23)
    n_nodes, n_hubs, spokes = 20_000, 4, 3_000
    hubs = np.repeat(np.arange(n_hubs, dtype=np.int32), spokes)
    rims = rng.integers(n_hubs, n_nodes, n_hubs * spokes, dtype=np.int32)
    chords = rng.integers(0, n_nodes, (20_000, 2), dtype=np.int32)
    edges_np = np.concatenate([np.stack([hubs, rims], axis=1), chords])
    edges_np = edges_np[rng.permutation(edges_np.shape[0])]
    edges_wp = _edges_wp(edges_np, device)
    counts_wp = wp.array(
        np.bincount(edges_np.ravel(), minlength=n_nodes).astype(np.int32), device=device
    )

    first_wp, offsets_wp = od.graph.edges_to_neighbor_lists(n_nodes, edges_wp)
    first, offsets = first_wp.numpy(), offsets_wp.numpy()
    assert int(np.diff(offsets).max()) >= spokes
    for v in range(n_hubs):
        # Each edge claims its first endpoint's slot, then its second's: the CPU's thread order.
        ends_np = np.where(edges_np[:, 0] == v, edges_np[:, 1], edges_np[:, 0])
        hub_np = ends_np[(edges_np == v).any(axis=1)]
        expected_np = np.sort(hub_np) if wp.get_device(device).is_cuda else hub_np
        assert np.array_equal(first[offsets[v] : offsets[v + 1]], expected_np)
    for _ in range(8):
        repeat_wp, _ = od.graph.edges_to_neighbor_lists(n_nodes, edges_wp)
        assert np.array_equal(repeat_wp.numpy(), first)
        counted_wp, _ = od.graph.edges_to_neighbor_lists_from_counts(edges_wp, counts_wp)
        assert np.array_equal(counted_wp.numpy(), first)


def test_edges_to_neighbor_lists_sorts_a_wide_row(device: str) -> None:
    """
    Ordito against ordito: the per-row sort is a shell sort, so its gap loop needs a wide row.

    Every mesh fixture has a vertex valence of a handful, where the gap sequence collapses to one
    pass and the kernel is a plain insertion sort -- so the fixtures above exercise none of the
    gapped passes. A star graph puts one row of 1 000 neighbours through all of them.
    """
    degree = 1000
    edges_np = np.stack(
        [np.zeros(degree, dtype=np.int32), np.arange(1, degree + 1, dtype=np.int32)], axis=1
    )
    edges_wp = _edges_wp(edges_np, device)

    neighbors_wp, offsets_wp = od.graph.edges_to_neighbor_lists(
        degree + 1, edges_wp, sort_rows=True
    )
    offsets = offsets_wp.numpy()
    assert int(offsets[1]) == degree  # the hub row is the wide one
    hub = neighbors_wp.numpy()[: int(offsets[1])]
    assert np.array_equal(hub, np.arange(1, degree + 1, dtype=np.int32))


def test_edges_to_neighbor_lists_empty_and_out_of_range(device: str) -> None:
    """
    No edges means every row is empty, and the offsets are still the ``n + 1`` CSR form.

    Through both the counting entry point and the from-counts one.

    An out-of-range endpoint raises: the guard that keeps an unchecked index off a raw
    ``degree[a]`` write.
    """
    with pytest.raises(ValueError, match="edge indices must lie in"):
        od.graph.edges_to_neighbor_lists(
            3, _edges_wp(np.array([[0, 1], [1, 5]], dtype=np.int32), device)
        )
    # With no node at all every endpoint is out of range, before any row is counted.
    with pytest.raises(ValueError, match="edge indices must lie in"):
        od.graph.edges_to_neighbor_lists(0, _edges_wp(np.array([[0, 1]], dtype=np.int32), device))
    edges_wp = odt.as_array2d(wp.zeros((0, 2), dtype=wp.int32, device=device), wp.int32)
    for neighbors_wp, offsets_wp in (
        od.graph.edges_to_neighbor_lists(4, edges_wp),
        od.graph.edges_to_neighbor_lists_from_counts(
            edges_wp, wp.zeros(4, dtype=wp.int32, device=device)
        ),
    ):
        assert neighbors_wp.size == 0
        assert np.array_equal(offsets_wp.numpy(), np.zeros(5, dtype=np.int32))


@pytest.mark.parametrize("sort_rows", [False, True])
def test_edges_to_neighbor_lists_from_counts_is_the_counted_form(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], sort_rows: bool
) -> None:
    """
    Ordito against ordito: the from-counts entry is the second half of the counted one.

    ``edges_to_neighbor_lists`` carries the oracle (igl, above); this pins that handing it the
    degrees counted on the host builds the same structure -- bit for bit with ``sort_rows``, the
    same row sets without -- and that the counts come back unmodified, as documented.
    """
    _, mesh_wp = sphere_irregular
    n_vertices = mesh_wp.points.size
    edges_wp, _ = od.edges.edges_unique(mesh_wp.indices, n_vertices=n_vertices)
    degrees_np = np.bincount(edges_wp.numpy().ravel(), minlength=n_vertices).astype(np.int32)
    assert int(degrees_np.max()) > int(degrees_np.min()) > 0
    counts_wp = wp.array(degrees_np, dtype=wp.int32, device=edges_wp.device)

    neighbors_wp, offsets_wp = od.graph.edges_to_neighbor_lists_from_counts(
        edges_wp, counts_wp, sort_rows=sort_rows
    )
    expected_wp, expected_offsets_wp = od.graph.edges_to_neighbor_lists(
        n_vertices, edges_wp, sort_rows=sort_rows
    )
    offsets_np, neighbors_np = offsets_wp.numpy(), neighbors_wp.numpy()
    expected_np = expected_wp.numpy()
    assert np.array_equal(offsets_np, expected_offsets_wp.numpy())
    if sort_rows:
        assert np.array_equal(neighbors_np, expected_np)
    for start, stop in itertools.pairwise(offsets_np):
        assert np.array_equal(np.sort(neighbors_np[start:stop]), np.sort(expected_np[start:stop]))
    assert np.array_equal(counts_wp.numpy(), degrees_np)


@pytest.mark.parametrize(("node_count", "n_edges"), [(64, 24), (2048, 2047)])
@pytest.mark.parity("connected_component_labels", "igl", "scipy")
@pytest.mark.parity("connected_component_labels_depth", "igl", "scipy")
@pytest.mark.parity("connected_component_labels_from_edges", "igl", "scipy")
@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_labels_matches_igl(device: str, node_count: int, n_edges: int) -> None:
    """
    Class A (``od.equality.partitions_equal``): igl's and scipy's connected-component partition.

    The reference worth having here because it takes the *same argument* ordito does -- a
    ``scipy.sparse`` adjacency matrix -- rather than a mesh, which is why
    ``benchmarks/test_graph.py`` used to say no second implementation existed for these two groups.
    It returns ``(n_components, labels, sizes)``, three values, and numbers components ``0..k-1`` in
    its own traversal order where ordito names each after a representative node, so the two are
    compared as partitions, up to the names of their labels, exactly as the
    ``scipy.sparse.csgraph.connected_components`` comparison is. igl's traversal starts each
    component at its smallest unvisited node, so its label also equals the rank of ordito's (the
    smallest node id) among the distinct labels, which is asserted too.

    Two shapes, and each carries a different half of the claim. The 64-node random graph is what
    exercises the *label packing*, so its edge count is chosen to fragment it: measured on this
    seed, 24 edges give **40** components, **12** of them non-trivial, the largest holding 6 nodes,
    where 200 random edges over 64 nodes give **1** component holding all 64 -- well past the
    giant-component threshold -- and with one component the numbering conventions coincide and the
    comparison could not tell partitions apart. The 2 048-node **path** is deliberately a single
    component: its diameter equals its node count, the most propagation rounds any graph needs,
    which is what the ``*_depth`` group exists to gate; an implementation that stopped propagating
    early would pass the first shape and fail this one, which a random graph of diameter ~4 cannot
    show.
    """
    if n_edges == node_count - 1:  # the path graph
        edges_np = np.stack(
            [np.arange(node_count - 1, dtype=np.int32), np.arange(1, node_count, dtype=np.int32)],
            axis=1,
        )
    else:
        rng = np.random.default_rng(7)
        edges_np = rng.integers(0, node_count, size=(n_edges, 2), dtype=np.int32)

    adjacency_np = sp.coo_matrix(
        (np.ones(len(edges_np), dtype=np.int8), (edges_np[:, 0], edges_np[:, 1])),
        shape=(node_count, node_count),
    ).tocsr()
    adjacency_np = adjacency_np + adjacency_np.T

    n_components_igl, labels_igl, sizes_igl = igl.connected_components(
        adjacency_np  # pyright: ignore[reportArgumentType]
    )
    labels_wp = od.graph.connected_component_labels_from_edges(
        _edges_wp(edges_np, device), node_count=node_count
    )

    assert int(n_components_igl) == np.unique(labels_wp.numpy()).size
    assert int(np.asarray(sizes_igl).sum()) == node_count  # every node landed in a component
    # Non-vacuous on the random shape: the path is one component by design, see the docstring.
    assert int(n_components_igl) > 1 or n_edges == node_count - 1
    assert _partitions_equal(labels_wp, np.asarray(labels_igl).ravel())
    # igl's dense label is the rank of ordito's (each component's smallest node id).
    assert np.array_equal(
        np.unique(labels_wp.numpy(), return_inverse=True)[1], np.ravel(labels_igl)
    )
    assert _partitions_equal(labels_wp, _scipy_component_labels(edges_np, node_count))


@pytest.mark.parametrize("shape", ["random", "path", "star", "loops_and_duplicates"])
def test_connected_component_labels_edge_list_matches_csr(
    device: str, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """
    Ordito against ordito: the edge-list entry point returns the CSR one's labels exactly.

    ``connected_component_labels_from_edges`` hooks straight off the edge list rather than building
    the adjacency matrix ``connected_component_labels`` walks, so the two no longer share a code
    path. Both label a component by its smallest node id, so the claim is equality of the label
    arrays, not merely of the partition. The CSR entry point carries the oracles (pymeshlab and
    meshlib, below); the edge-list one carries scipy and igl, above. The four shapes are a
    fragmented random graph, a path (diameter equal to its node count), a star whose hub is the
    *largest* id (every union lands on one root), and a graph with self-loops and repeated edges.

    Compressing the pre-hooked forest changes no label either: ``connected_components.
    ecl_compress`` runs between the pre-hook and the hook only from ``ECL_COMPRESS_FROM`` nodes,
    which no test graph reaches, so the threshold is lowered to force it. The path is the shape the
    compression exists for: a long descending chain after the pre-hook.
    """
    from ordito.kernels.algorithms import connected_components as kernel_cc

    rng = np.random.default_rng(11)
    node_count = 512
    if shape == "random":
        edges_np = rng.integers(0, node_count, size=(300, 2), dtype=np.int32)
    elif shape == "path":
        order = rng.permutation(node_count).astype(np.int32)
        edges_np = np.stack([order[:-1], order[1:]], axis=1)
    elif shape == "star":
        leaves = np.arange(node_count - 1, dtype=np.int32)
        edges_np = np.stack([np.full_like(leaves, node_count - 1), leaves], axis=1)
    else:
        base = rng.integers(0, node_count, size=(200, 2), dtype=np.int32)
        loops = np.repeat(rng.integers(0, node_count, size=(40, 1), dtype=np.int32), 2, axis=1)
        edges_np = np.concatenate([base, base[:50, ::-1], loops])
    edges_wp = _edges_wp(edges_np, device)

    labels_edges = od.graph.connected_component_labels_from_edges(edges_wp, node_count=node_count)
    labels_csr = od.graph.connected_component_labels(od.graph.edges_to_csr(node_count, edges_wp))

    assert np.array_equal(labels_edges.numpy(), labels_csr.numpy())
    # The smallest-id convention, checked directly rather than through the other entry point.
    labels_np = labels_edges.numpy()
    assert np.array_equal(labels_np[labels_np], labels_np)
    assert np.all(labels_np <= np.arange(node_count))
    assert np.unique(labels_np).size > 1 or shape in ("path", "star")

    monkeypatch.setattr(kernel_cc, "ECL_COMPRESS_FROM", 0)
    compressed = od.graph.connected_component_labels_from_edges(edges_wp, node_count=node_count)
    assert np.array_equal(compressed.numpy(), labels_np)


@pytest.mark.parametrize("face_ratio", [0.0, 0.1, 0.5])
@pytest.mark.parity("connected_component_labels", "pymeshlab")
def test_connected_component_labels_matches_pymeshlab(
    request: pytest.FixtureRequest, face_ratio: float
) -> None:
    """
    Class B: MeshLab has no filter that returns labels, so the labelling is observed through a mask.

    ``compute_selection_by_small_disconnected_components_per_face`` is the closest thing that runs
    the component pass without also splitting the mesh -- it labels every component, then selects
    the faces of every component holding fewer than ``nbfaceratio`` times the largest component's
    face count. So the named transform runs ordito's labels through exactly that rule: push the
    per-vertex labels onto faces (all three corners of a face share a component), count faces per
    label, and select where the count is below the threshold. Equality is then exact on the bool
    array.

    This does more than re-express the same thing twice: the *sizes* of all the components and their
    ranking have to agree, not just the partition, which is what a label array compared up to
    renumbering (the scipy oracle above) deliberately does not pin.

    Parametrized over three ratios that produce **different** answers on a 20 / 320 / 2 048-face
    three-component mesh -- 0, 20 and 340 faces selected -- so no constant mask can pass.
    """
    mesh_a_tm, _mesh_a_wp = request.getfixturevalue("sphere_irregular")
    mesh_b_tm, _mesh_b_wp = request.getfixturevalue("saddle_graded")
    mesh_c_tm, _mesh_c_wp = request.getfixturevalue("saddle_graded")
    combined_tm = tm.util.concatenate([mesh_a_tm, mesh_b_tm, mesh_c_tm])
    assert isinstance(combined_tm, tm.Trimesh)
    device = str(_mesh_a_wp.points.device)
    faces_wp = wp.array(
        np.ascontiguousarray(combined_tm.faces.reshape(-1), dtype=np.int32),
        dtype=wp.int32,
        device=device,
    )
    n_vertices = combined_tm.vertices.shape[0]

    meshset_pml = trimesh_to_pymeshlab(combined_tm)
    meshset_pml.compute_selection_by_small_disconnected_components_per_face(nbfaceratio=face_ratio)
    selection_pml = np.asarray(meshset_pml.current_mesh().face_selection_array())

    unique_edges_wp, _inverse_wp = od.edges.edges_unique(faces_wp, n_vertices=n_vertices)
    labels_np = od.graph.connected_component_labels(
        od.graph.edges_to_csr(n_vertices, unique_edges_wp)
    ).numpy()

    face_labels_np = labels_np[combined_tm.faces[:, 0]]
    _label, size_np = np.unique(face_labels_np, return_counts=True)
    threshold = face_ratio * size_np.max()
    sizes_by_face_np = size_np[np.searchsorted(_label, face_labels_np)]
    assert np.array_equal(sizes_by_face_np < threshold, selection_pml)


@pytest.mark.parity("connected_component_labels", "meshlib")
def test_connected_component_labels_matches_meshlib(request: pytest.FixtureRequest) -> None:
    """
    Class B (label packing): ``getAllComponentsVerts`` returns the components as *bitsets*.

    The transform is the one every component comparison in this package makes plus a decode:
    MeshLib hands back a vector of ``VertBitSet``, one per component in its own traversal order,
    so each is expanded to a bool array over the vertex domain and its index becomes the label,
    and only the *partition* is then shared -- ordito names a component after a representative
    vertex. Hence [`same_partition`][tests.comparisons.same_partition].

    Stronger than the scipy pairing in one respect and weaker in another, which is why both stay:
    the bitsets pin each component's *membership* directly rather than through a renumbering, but
    MeshLib takes a mesh where scipy takes an edge list, so it cannot reach the random-graph inputs
    at all.

    Non-vacuous: three disjoint fixtures, so the answer is neither one component nor as many as
    there are vertices, and the component *sizes* are asserted to be the fixtures' vertex counts
    before the partition is compared.
    """
    mesh_a_tm, mesh_a_wp = request.getfixturevalue("sphere_irregular")
    mesh_b_tm, _mesh_b_wp = request.getfixturevalue("saddle_graded")
    mesh_c_tm, _mesh_c_wp = request.getfixturevalue("saddle_graded")
    combined_tm = tm.util.concatenate([mesh_a_tm, mesh_b_tm, mesh_c_tm])
    assert isinstance(combined_tm, tm.Trimesh)
    n_vertices = combined_tm.vertices.shape[0]
    faces_wp = wp.array(
        np.ascontiguousarray(combined_tm.faces.reshape(-1), dtype=np.int32),
        dtype=wp.int32,
        device=mesh_a_wp.points.device,
    )

    components_ml = mm.getAllComponentsVerts(
        trimesh_to_meshlib(combined_tm),
        None,  # pyright: ignore[reportArgumentType]
    )
    labels_ml = np.full(n_vertices, -1, dtype=np.int64)
    for label, component_ml in enumerate(components_ml):
        labels_ml[meshlib_bitset_to_numpy(component_ml, n_vertices)] = label

    unique_edges_wp, _inverse_wp = od.edges.edges_unique(faces_wp, n_vertices=n_vertices)
    labels_wp = od.graph.connected_component_labels(
        od.graph.edges_to_csr(n_vertices, unique_edges_wp)
    )

    assert sorted(component_ml.count() for component_ml in components_ml) == sorted(
        mesh.vertices.shape[0] for mesh in (mesh_a_tm, mesh_b_tm, mesh_c_tm)
    )
    assert (labels_ml >= 0).all()  # every vertex landed in a component
    assert same_partition(labels_wp.numpy(), labels_ml)


@pytest.mark.parametrize("node_count", [10, 1, 0], ids=["isolated_nodes", "one_node", "zero_nodes"])
@pytest.mark.parametrize("entry", ["edges", "csr"])
def test_connected_component_labels_empty_edges(device: str, node_count: int, entry: str) -> None:
    """
    Class A: with no edges every node is its own component (scipy's answer), or none exist.

    Through both entry points: a lone node is its own component and no node has no label.
    """
    edges_wp = odt.empty_2d((0, 2), wp.int32, device=device)
    if entry == "edges":
        labels_wp = od.graph.connected_component_labels_from_edges(edges_wp, node_count=node_count)
    else:
        labels_wp = od.graph.connected_component_labels(od.graph.edges_to_csr(node_count, edges_wp))
    labels_exp = _scipy_component_labels(np.empty((0, 2), dtype=np.int32), node_count)
    assert labels_wp.shape == (node_count,)
    assert np.array_equal(labels_wp.numpy(), labels_exp)


def test_connected_component_labels_infers_the_node_count(device: str) -> None:
    """
    Class A (``od.equality.partitions_equal``): with ``node_count`` omitted, labels span the max.

    scipy is handed the same bound (largest index plus one), so a node count inferred too small or
    too large changes the label array's length; the edges leave several components and node 3 is
    isolated, so the inferred count must not stop at the last node an edge names in order.
    """
    edges_np = np.array([[0, 1], [1, 2], [4, 5], [7, 6]], dtype=np.int32)
    labels_wp = od.graph.connected_component_labels_from_edges(_edges_wp(edges_np, device))
    labels_exp = _scipy_component_labels(edges_np, 8)
    assert np.unique(labels_exp).shape[0] > 1
    assert labels_wp.shape == (8,)
    assert _partitions_equal(labels_wp, labels_exp)
    with pytest.raises(ValueError, match="node_count must be non-negative, got -1"):
        od.graph.connected_component_labels_from_edges(_edges_wp(edges_np, device), node_count=-1)


@pytest.mark.parametrize("bad_row", [[1, 9], [-1, 2]], ids=["past_the_end", "negative"])
def test_connected_component_labels_from_edges_rejects_an_out_of_range_endpoint(
    device: str, bad_row: list[int]
) -> None:
    """
    Not a library comparison: an endpoint outside ``[0, node_count)`` raises under ``validate``.

    The pre-hook and the hook both skip the row, so the forest stays in range while the flag waits
    for its read after the flatten; unchecked, either kernel would index the ``node_count``-entry
    forest by the raw endpoint (on the CPU device a host-heap write).
    """
    edges_np = np.array([[0, 1], bad_row, [2, 3]], dtype=np.int32)
    with pytest.raises(ValueError, match="edge indices must lie in"):
        od.graph.connected_component_labels_from_edges(_edges_wp(edges_np, device), node_count=5)


def test_connected_component_labels_rejects_a_malformed_adjacency(device: str) -> None:
    """
    Not a library comparison: a non-square or blocked matrix is not an adjacency, and raises.

    Both checks read the matrix's shape metadata only, before any launch.
    """
    non_square = wps.bsr_zeros(3, 4, wp.float32, device=device)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=r"adjacency must be square, got shape \(3, 4\)"):
        od.graph.connected_component_labels(
            non_square  # pyright: ignore[reportArgumentType]
        )
    blocked = wps.bsr_zeros(3, 3, wp.mat22, device=device)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=r"adjacency must use 1x1 blocks"):
        od.graph.connected_component_labels(
            blocked  # pyright: ignore[reportArgumentType]
        )


@pytest.mark.parametrize("stale_nnz", [0, 1000], ids=["undercounted", "overcounted"])
def test_connected_component_labels_ignores_a_stale_nnz(device: str, stale_nnz: int) -> None:
    """
    Class A (``od.equality.partitions_equal``): the labels follow the CSR rows, whatever ``nnz``.

    ``BsrMatrix.nnz`` is a cached capacity that only ``nnz_sync()`` repairs, so it can read ``0``
    on a matrix with entries or exceed the entry count of an empty one. Both are set by hand here;
    the first used to short-circuit to one component per node. The empty matrix under the
    overcount is the other arm, where every node must label itself.
    """
    edges_np = np.array([[0, 1], [1, 2], [3, 4]], dtype=np.int32)
    for edges in (edges_np, np.empty((0, 2), dtype=np.int32)):
        adjacency = od.graph.edges_to_csr(6, _edges_wp(edges, device))
        adjacency.nnz = stale_nnz
        labels_wp = od.graph.connected_component_labels(adjacency)
        assert _partitions_equal(labels_wp, _scipy_component_labels(edges, 6))


@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_parity_random(device: str) -> None:
    # Signs drawn from a hidden potential, so the constraints are consistent everywhere and the
    # returned parity must reproduce that potential up to a per-component flip.
    rng = np.random.default_rng(11)
    n = 4096
    potential_np = rng.integers(0, 2, size=n).astype(np.int32)
    a_np = rng.integers(0, n, size=12_000).astype(np.int32)
    b_np = rng.integers(0, n, size=12_000).astype(np.int32)
    edges_np = np.stack([a_np, b_np], axis=1)
    signs_np = (potential_np[a_np] ^ potential_np[b_np]).astype(np.int32)

    edges_wp = _edges_wp(edges_np, device)
    signs_wp = wp.array(signs_np, dtype=wp.int32, device=device)
    labels_wp, parity_wp = od.graph.connected_component_parity_from_edges(edges_wp, signs_wp, n)

    parity_np = parity_wp.numpy()
    assert np.array_equal(parity_np[a_np] ^ parity_np[b_np], signs_np)
    assert same_partition(labels_wp.numpy(), _scipy_component_labels(edges_np, n))
    # Each component representative anchors its own potential at 0.
    labels_np = labels_wp.numpy()
    assert np.array_equal(parity_np[np.unique(labels_np)], np.zeros(len(np.unique(labels_np))))


@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_parity_long_path(device: str) -> None:
    # A path is the worst case for edge-by-edge propagation (one level per node) and the case the
    # union-find is depth-independent on; the potential is then the running XOR of the signs.
    n = 20_001
    rng = np.random.default_rng(5)
    edges_np = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1).astype(np.int32)
    signs_np = rng.integers(0, 2, size=n - 1).astype(np.int32)
    edges_wp = _edges_wp(edges_np, device)
    signs_wp = wp.array(signs_np, dtype=wp.int32, device=device)

    labels_wp, parity_wp = od.graph.connected_component_parity_from_edges(edges_wp, signs_wp, n)
    parity_exp = np.concatenate([[0], np.cumsum(signs_np) % 2]).astype(np.int32)
    assert np.array_equal(parity_wp.numpy(), parity_exp)
    assert np.array_equal(labels_wp.numpy(), np.zeros(n, dtype=np.int32))


@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_parity_contradiction_terminates(device: str) -> None:
    # An odd-signed cycle admits no potential. The contract is best-effort, not an exception: the
    # call must still terminate and label the component, leaving some edge violated.
    n = 1025
    edges_np = np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1).astype(np.int32)
    signs_np = np.ones(n, dtype=np.int32)
    edges_wp = _edges_wp(edges_np, device)
    signs_wp = wp.array(signs_np, dtype=wp.int32, device=device)

    labels_wp, parity_wp = od.graph.connected_component_parity_from_edges(edges_wp, signs_wp, n)
    assert np.array_equal(labels_wp.numpy(), np.zeros(n, dtype=np.int32))
    parity_np = parity_wp.numpy()
    assert set(np.unique(parity_np).tolist()) <= {0, 1}
    violated = parity_np[edges_np[:, 0]] ^ parity_np[edges_np[:, 1]] != signs_np
    assert violated.sum() >= 1


@pytest.mark.parametrize("node_count", [7, 0], ids=["isolated_nodes", "zero_nodes"])
@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_parity_no_edges(device: str, node_count: int) -> None:
    """Not a library comparison: with no edge every node is its own even-parity component."""
    edges_wp = odt.as_array2d(wp.zeros((0, 2), dtype=wp.int32, device=device), wp.int32)
    signs_wp = wp.zeros(0, dtype=wp.int32, device=device)
    labels_wp, parity_wp = od.graph.connected_component_parity_from_edges(
        edges_wp, signs_wp, node_count
    )
    assert np.array_equal(labels_wp.numpy(), np.arange(node_count, dtype=np.int32))
    assert np.array_equal(parity_wp.numpy(), np.zeros(node_count, dtype=np.int32))


@pytest.mark.parametrize(
    ("edges", "n_signs", "node_count", "message"),
    [
        ([[0, 0]] * 4, 3, 4, "signs must have length 4"),
        ([[0, 10]], 1, 5, "edge indices must lie in"),
        ([[-1, 2]], 1, 5, "edge indices must lie in"),
        ([[0, 1]], 1, -1, "node_count must be non-negative, got -1"),
        ([[0, 1]], 1, 0, "edge indices must lie in"),
    ],
    ids=["signs_length", "endpoint_range", "endpoint_negative", "node_count_negative", "no_nodes"],
)
@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_parity_validates_its_input(
    device: str, edges: list[list[int]], n_signs: int, node_count: int, message: str
) -> None:
    """
    One sign per edge, and every endpoint inside ``[0, node_count)`` under the default check.

    Without the range check, ``ecl_hook_parity`` indexes a ``node_count``-element buffer by the raw
    endpoint -- an out-of-range value reads and writes out of bounds rather than raising.
    """
    edges_wp = _edges_wp(np.array(edges, dtype=np.int32), device)
    signs_wp = wp.zeros(n_signs, dtype=wp.int32, device=device)
    with pytest.raises(ValueError, match=message):
        od.graph.connected_component_parity_from_edges(edges_wp, signs_wp, node_count)


@pytest.mark.usefixtures("compressed_forest")
def test_connected_component_parity_validates_signs(device: str) -> None:
    """
    Not a parity assert: an out-of-range ``sign`` is rejected, and is bounded when unchecked.

    The hook packs the parity bit into the low bit of a word whose upper bits are a node id, so a
    sign outside ``{0, 1}`` lands in the *parent* half. Before the mask in ``ecl_hook_edge_parity``
    a sign of ``2`` made the union's compare-and-swap write back exactly what it expected, leaving
    the two endpoints in separate components with no error at all, and a negative sign wrote a
    parent of ``-1`` that the next find read out of bounds. Both arms are asserted: the checked
    path raises, and the unchecked path still joins the edge.
    """
    edges_wp = _edges_wp(np.array([[2, 3]], dtype=np.int32), device)
    for bad in (2, -1, 1 << 20):
        signs_wp = wp.array(np.array([bad], dtype=np.int32), dtype=wp.int32, device=device)
        with pytest.raises(ValueError, match="signs must be 0 or 1"):
            od.graph.connected_component_parity_from_edges(edges_wp, signs_wp, 6)
        labels_wp, parity_wp = od.graph.connected_component_parity_from_edges(
            edges_wp, signs_wp, 6, validate=False
        )
        labels_np = labels_wp.numpy()
        # The structure is what the mask protects: the edge still joins its endpoints, and only
        # the sign's low bit reaches the potential.
        assert labels_np[2] == labels_np[3]
        assert set(np.unique(parity_wp.numpy()).tolist()) <= {0, 1}
        assert int(parity_wp.numpy()[3]) == bad & 1

    # A valid sign is untouched by the mask.
    for good in (0, 1):
        signs_wp = wp.array(np.array([good], dtype=np.int32), dtype=wp.int32, device=device)
        labels_wp, parity_wp = od.graph.connected_component_parity_from_edges(edges_wp, signs_wp, 6)
        assert labels_wp.numpy()[2] == labels_wp.numpy()[3]
        assert int(parity_wp.numpy()[3]) == good


def test_face_connected_component_labels(request: pytest.FixtureRequest) -> None:
    """
    Class A (``od.equality.partitions_equal``): the face partition, scipy over trimesh's adjacency.

    The reference is built from trimesh's face adjacency as a dual graph, and the two are compared
    as partitions, up to the names of their labels. Three concatenated fixtures make the
    expected component count three, which is asserted so the comparison cannot pass on one
    blob.
    """
    mesh_a_tm, mesh_a_wp = request.getfixturevalue("sphere_irregular")
    mesh_b_tm, mesh_b_wp = request.getfixturevalue("saddle_graded")
    mesh_c_tm, mesh_c_wp = request.getfixturevalue("saddle_graded")

    concat_tm = tm.util.concatenate([mesh_a_tm, mesh_b_tm, mesh_c_tm])
    assert isinstance(concat_tm, tm.Trimesh)
    _, concat_faces_wp = od.combine.concatenate(
        [
            (mesh_a_wp.points, mesh_a_wp.indices),
            (mesh_b_wp.points, mesh_b_wp.indices),
            (mesh_c_wp.points, mesh_c_wp.indices),
        ]
    )
    face_labels_wp = od.adjacency.face_connected_component_labels(concat_faces_wp)
    n_faces = concat_tm.faces.shape[0]
    face_labels_tm = _scipy_component_labels(concat_tm.face_adjacency.astype(np.int32), n_faces)
    assert np.unique(face_labels_tm).shape[0] == 3
    assert _partitions_equal(face_labels_wp, face_labels_tm)


def _scipy_component_labels(edges: np.ndarray, node_count: int) -> np.ndarray:
    if node_count == 0:
        return np.array([], dtype=np.int32)
    if len(edges) == 0:
        return np.arange(node_count, dtype=np.int32)
    row = edges[:, 0]
    col = edges[:, 1]
    data = np.ones(len(edges), dtype=np.int8)
    matrix = sp.coo_matrix((data, (row, col)), shape=(node_count, node_count))
    matrix = matrix + matrix.T
    _n_comp, labels = csgraph.connected_components(matrix, directed=False)
    return labels.astype(np.int32)


# Cycle lengths straddling the powers of the pointer-jump widths (8 and 16), where the schedule
# adds a round or narrows its hop: an off-by-one in the round count or the window arithmetic shows
# up at exactly one of these.
JUMP_BOUNDARY_LENGTHS = [1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 255, 256, 257, 511, 512, 513, 4097]


@pytest.mark.parametrize("length", JUMP_BOUNDARY_LENGTHS)
def test_successor_cycles_ranks_across_jump_round_boundaries(device: str, length: int) -> None:
    """
    Not a library comparison: no reference ranks a successor graph, so the oracle is the walk.

    One cycle of ``length`` nodes over shuffled ids plus a chain of the same length: the cycle must
    come back from its smallest id in successor order, which a serial walk of the same table gives,
    and the chain must contribute nothing. The chain doubles the ranked-node count, so the
    schedule's round count is read off ``2 * length`` -- both sides of each power are reached.
    """
    rng = np.random.default_rng(length)
    ids = rng.permutation(3 * length).astype(np.int32)
    cycle = ids[:length]
    chain = ids[length : 2 * length + 1]
    rows = [(cycle[i], cycle[(i + 1) % length]) for i in range(length)]
    rows += [(chain[i], chain[i + 1]) for i in range(length)]
    edges_np = np.array(rows, dtype=np.int32)[rng.permutation(len(rows))]
    edges_wp = _edges_wp(edges_np, device)

    flat_wp, offsets_wp = od.graph.successor_cycles(edges_wp, 3 * length)

    start = int(np.argmin(cycle))
    assert np.array_equal(flat_wp.numpy(), np.roll(cycle, -start))
    assert np.array_equal(offsets_wp.numpy(), np.array([0, length], dtype=np.int32))


def test_successor_cycles_skips_out_of_range_rows(device: str) -> None:
    """
    Not a library comparison: the scatter never writes an out-of-range endpoint, checked or not.

    The range check is the scatter's own (``kernels/graph.scatter_successor_tails``): it indexes a
    ``node_count``-element table by the raw edge endpoint, so it skips a row with an endpoint
    outside ``[0, node_count)`` and raises a flag that comes back with the ranking's totals. On
    the CPU device a write past the table is a host-heap overwrite that aborts the process much
    later, so the guard is what both arms rest on: under ``validate`` the flag raises, and without
    it the row is absent while every in-range cycle is exact. The negative tail would land in the
    successor slot of node ``3`` if it were written, breaking the ``2 -> 3 -> 2`` cycle.
    """
    edges_wp = _edges_wp(
        np.array([[0, 1], [1, 0], [2, 3], [3, 2], [-1, 2]], dtype=np.int32), device
    )
    with pytest.raises(ValueError, match="edge indices must lie in"):
        od.graph.successor_cycles(edges_wp, 4)
    with pytest.raises(ValueError, match="edge indices must lie in"):
        od.graph.successor_cycles(edges_wp, 0)
    flat_wp, offsets_wp = od.graph.successor_cycles(edges_wp, 4, validate=False)
    assert np.array_equal(flat_wp.numpy(), np.array([0, 1, 2, 3], dtype=np.int32))
    assert np.array_equal(offsets_wp.numpy(), np.array([0, 2, 4], dtype=np.int32))


def test_successor_cycles_malformed_input_stays_in_range(device: str) -> None:
    """
    Two in-edges on one node (not a successor graph) must not return garbage.

    The documented behavior: ranks may collide and slots fall back to zero, but every value in
    the packed buffer stays a valid node index and the offsets still partition it.
    """
    edges_np = np.array([[0, 1], [1, 2], [2, 0], [3, 1]], dtype=np.int32)
    edges_wp = _edges_wp(edges_np, device)
    flat_wp, offsets_wp = od.graph.successor_cycles(edges_wp, 4)

    flat_np = flat_wp.numpy()
    assert flat_np.size == int(offsets_wp.numpy()[-1]) == 4
    assert np.all((flat_np >= 0) & (flat_np < 4))


@pytest.mark.parametrize(
    "edges", [pytest.param([], id="no_edges"), pytest.param([[5, 3], [3, 7]], id="chain")]
)
def test_successor_cycles_without_a_cycle(device: str, edges: list[list[int]]) -> None:
    """
    No edges, or a plain successor chain, give no cycles and the empty ``[0]`` offsets.

    The docstring promises a successor graph decomposes into cycles *and* chains, with only
    cycles returned. A chain's dead end (a node with no outgoing edge) used to be treated as a
    second rank-0 fixed point alongside the arbitrary cut at the component's smallest node, so
    the two collided and fabricated a bogus "cycle" out of the collision -- one that could even
    contain a node id that never appeared in the input at all.
    """
    edges_wp = _edges_wp(np.array(edges, dtype=np.int32).reshape(-1, 2), device)
    flat_wp, offsets_wp = od.graph.successor_cycles(edges_wp, 8)
    assert flat_wp.shape == (0,)
    assert np.array_equal(offsets_wp.numpy(), np.zeros(1, dtype=np.int32))


@pytest.mark.parametrize("compact", [False, True], ids=["table", "compacted"])
@pytest.mark.parametrize("length", [1, 17, 300])
def test_successor_cycles_from_table_matches_the_walk(
    device: str, monkeypatch: pytest.MonkeyPatch, length: int, compact: bool
) -> None:
    """
    Not a library comparison: no reference ranks a successor table, so the oracle is the walk.

    Cycles of one to ``length`` nodes and chains over shuffled ids, handed over as a table plus
    shuffled tails: each cycle must come back from its smallest node in successor order, the cycles
    in ascending order of it, the chains dropped -- the order the edge form returns too. With
    ``node_values`` every node is written as its value, in the same places. ``compacted`` forces
    the ranking over the listed nodes alone (a long table's), which no fixture reaches: a chain's
    last listed node points at an unlisted one, the case that must still end the chain.
    """
    if compact:
        monkeypatch.setattr(od.graph, "_COMPACT_SUCCESSORS_FROM", 0)
        monkeypatch.setattr(od.graph, "_COMPACT_SUCCESSORS_RATIO", 0)
    rng = np.random.default_rng(length)
    sizes = rng.integers(1, length + 1, size=12)
    ids = rng.permutation(2 * int(sizes.sum()) + 5).astype(np.int32)
    next_np = np.full(ids.size, -1, dtype=np.int32)
    cycles: list[np.ndarray] = []
    cursor = 0
    for k, size in enumerate(sizes.tolist()):
        part = ids[cursor : cursor + size]
        cursor += size
        if k % 3 == 2:
            next_np[part[:-1]] = part[1:]  # a chain: its last node has no successor
        else:
            next_np[part] = np.roll(part, -1)
            cycles.append(np.roll(part, -int(np.argmin(part))))
    cycles.sort(key=lambda cycle: int(cycle[0]))
    expected_np = np.concatenate(cycles)
    tails_np = rng.permutation(np.flatnonzero(next_np >= 0)).astype(np.int32)
    tails_wp = wp.array(tails_np, dtype=wp.int32, device=device)
    next_wp = wp.array(next_np, dtype=wp.int32, device=device)
    offsets_np = np.cumsum([0] + [cycle.size for cycle in cycles])

    flat_wp, offsets_wp = od.graph.successor_cycles_from_table(tails_wp, next_wp)
    assert np.array_equal(flat_wp.numpy(), expected_np)
    assert np.array_equal(offsets_wp.numpy(), offsets_np)

    edges_np = np.stack((tails_np, next_np[tails_np]), axis=1)
    flat_wp, offsets_wp = od.graph.successor_cycles(_edges_wp(edges_np, device), ids.size)
    assert np.array_equal(flat_wp.numpy(), expected_np)
    assert np.array_equal(offsets_wp.numpy(), offsets_np)

    values_np = rng.permutation(ids.size).astype(np.int32)
    values_wp = wp.array(values_np, dtype=wp.int32, device=device)
    flat_wp, offsets_wp = od.graph.successor_cycles_from_table(
        tails_wp, next_wp, node_values=values_wp
    )
    assert np.array_equal(flat_wp.numpy(), values_np[expected_np])
    assert np.array_equal(offsets_wp.numpy(), offsets_np)


@pytest.mark.parametrize("empty", ["tails", "table"])
def test_successor_cycles_from_table_without_nodes(device: str, empty: str) -> None:
    """Not a library comparison: no tails or no table give no cycles and the one-entry offsets."""
    tails_wp = wp.array([0, 1] if empty == "table" else [], dtype=wp.int32, device=device)
    next_wp = wp.array([1, 0] if empty == "tails" else [], dtype=wp.int32, device=device)
    flat_wp, offsets_wp = od.graph.successor_cycles_from_table(tails_wp, next_wp)
    assert flat_wp.numpy().tolist() == []
    assert offsets_wp.numpy().tolist() == [0]


def test_successor_cycles_from_table_paired_keeps_one_mirror(device: str) -> None:
    """
    Not a library comparison: the paired mode is ordito's own dart encoding, so the oracle is built.

    Every undirected cycle over vertices becomes two dart cycles, forward over the even darts
    ``2 * v`` and backward over the odd darts ``2 * v + 1``. The paired mode must return each
    undirected cycle once, as vertices, in the forward direction from its smallest vertex.
    """
    rng = np.random.default_rng(5)
    vertex_ids = rng.permutation(40).astype(np.int32)
    loops = [vertex_ids[:3], vertex_ids[3:20], vertex_ids[20:39]]
    next_np = np.full(2 * vertex_ids.size, -1, dtype=np.int32)
    for loop in loops:
        next_np[2 * loop] = 2 * np.roll(loop, -1)
        next_np[2 * loop + 1] = 2 * np.roll(loop, 1) + 1
    tails_np = rng.permutation(np.flatnonzero(next_np >= 0)).astype(np.int32)
    loops.sort(key=lambda loop: int(loop.min()))
    expected_np = np.concatenate([np.roll(loop, -int(np.argmin(loop))) for loop in loops])

    flat_wp, offsets_wp = od.graph.successor_cycles_from_table(
        wp.array(tails_np, dtype=wp.int32, device=device),
        wp.array(next_np, dtype=wp.int32, device=device),
        paired=True,
    )
    assert np.array_equal(flat_wp.numpy(), expected_np)
    assert np.array_equal(offsets_wp.numpy(), np.cumsum([0] + [loop.size for loop in loops]))


def _mesh_vertex_edges(mesh_wp: wp.Mesh) -> tuple[odt.Array2dInt32, int]:
    """Return the unique undirected vertex edges and vertex count for a Warp mesh."""
    n = mesh_wp.points.size
    unique_edges, _ = od.edges.edges_unique(mesh_wp.indices, n_vertices=n)
    return unique_edges, n


# ---------------------------------------------------------------------------
# shortest_path_envelope
# ---------------------------------------------------------------------------


def _length_weighted_csr(mesh_wp: wp.Mesh, threshold: float = 1.0) -> odt.BsrMatrix[wp.float32]:
    """
    Build the mesh edge graph with Euclidean lengths as weights, divided by ``threshold``.

    That division is MeshLab's ``gradientthr``: its cap is ``|p_i - p_j| / gradientthr``, and
    ``shortest_path_envelope`` takes no threshold because the weights carry it.
    """
    edges, n_vertices = _mesh_vertex_edges(mesh_wp)
    lengths = od.edges.edges_unique_length(mesh_wp.points, mesh_wp.indices, edges)
    if threshold != 1.0:
        scaled = warp_empty(lengths.size, wp.float32, mesh_wp.device)
        wp.map(wp.div, lengths, wp.float32(threshold), out=scaled)
        lengths = scaled
    return od.graph.edges_to_csr(n_vertices, edges, lengths)


def _spike_field(n_vertices: int) -> np.ndarray:
    """Build a delta at vertex 0: the field with the steepest possible gradient."""
    values_np = np.zeros(n_vertices, dtype=np.float64)
    values_np[0] = 10.0
    return values_np


@pytest.mark.parametrize("threshold", [0.5, 3.0])
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parity("shortest_path_envelope", "pymeshlab")
def test_shortest_path_envelope_matches_pymeshlab(
    request: pytest.FixtureRequest, mesh_name: str, threshold: float
) -> None:
    """
    Class A against ``apply_scalar_saturation_per_vertex``, the Lipschitz-cap reading.

    The named transform is the weights: MeshLab's ``gradientthr`` divides the edge length, so the
    adjacency carries ``length / threshold`` and the envelope needs no threshold of its own. The
    sweep is over that parameter because it is the only one the reference has.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    values_np = _spike_field(mesh_tm.vertices.shape[0])

    meshset_pml = trimesh_to_pymeshlab(mesh_tm, values_np)
    meshset_pml.apply_scalar_saturation_per_vertex(gradientthr=threshold)

    values_wp = wp.array(values_np.astype(np.float32), dtype=wp.float32, device=mesh_wp.device)
    saturated_wp = od.graph.shortest_path_envelope(
        _length_weighted_csr(mesh_wp, threshold), values_wp
    )
    # Anti-vacuity: the spike must have been lowered, or a no-op would pass. It is the *peak* that
    # moves and not the field around it -- the zeros are already minimal and nothing is ever raised.
    assert 0.0 < float(saturated_wp.numpy()[0]) < 10.0
    assert np.allclose(
        saturated_wp.numpy(), meshset_pml.current_mesh().vertex_scalar_array(), rtol=1e-5, atol=1e-5
    )


def test_shortest_path_envelope_is_the_edge_graph_distance(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A against ``scipy.sparse.csgraph.dijkstra``: seeded with zeros, this *is* the distance.

    The envelope ``min_u (values[u] + d(u, v))`` reduces to the weighted multi-source shortest-path
    distance when ``values`` is zero on the sources and large elsewhere — the reading the function
    is named for, and why the package needs no second shortest-path implementation. Both sides take
    the same graph, so the only difference is float32 against float64: measured 7.1e-07.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_vertices = mesh_tm.vertices.shape[0]
    sources_np = np.arange(3)

    seeded_np = np.full(n_vertices, 1e6, dtype=np.float32)
    seeded_np[sources_np] = 0.0
    envelope_wp = od.graph.shortest_path_envelope(
        _length_weighted_csr(mesh_wp), wp.array(seeded_np, dtype=wp.float32, device=mesh_wp.device)
    )

    edges_np = mesh_tm.edges_unique
    lengths_np = np.linalg.norm(
        mesh_tm.vertices[edges_np[:, 0]] - mesh_tm.vertices[edges_np[:, 1]], axis=1
    )
    both_np = np.concatenate([edges_np, edges_np[:, ::-1]])
    graph_sp = sp.coo_matrix(
        (np.concatenate([lengths_np, lengths_np]), (both_np[:, 0], both_np[:, 1])),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    distance_sp = csgraph.dijkstra(graph_sp, indices=sources_np, min_only=True)

    # Anti-vacuity: the field has to have propagated, not stayed at its 1e6 seed.
    assert distance_sp.max() > 0.5
    assert envelope_wp.numpy().max() < 1e5
    assert np.allclose(envelope_wp.numpy(), distance_sp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
@pytest.mark.parity("shortest_path_envelope", "igl")
def test_shortest_path_envelope_matches_igl_dijkstra(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A against ``igl.dijkstra``: the single-source edge-graph distance.

    ``igl.dijkstra(V, VV, source, targets)`` walks the adjacency lists ``VV`` with Euclidean edge
    lengths from ``V`` and, with no targets, settles every vertex. Seeded with zero at the source
    and a large value elsewhere, the envelope over the same length-weighted graph is that
    distance. igl reads the ``float32``-rounded coordinates ordito reads, so the only difference
    is ``float32`` against ``float64`` accumulation along the paths.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_tm.vertices.shape[0]
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float32).astype(np.float64)
    adjacency_igl = igl.adjacency_list(np.asarray(mesh_tm.faces, dtype=np.int64))
    distance_igl = np.asarray(igl.dijkstra(vertices_np, adjacency_igl, 0, set())[0])

    seeded_np = np.full(n_vertices, 1e6, dtype=np.float32)
    seeded_np[0] = 0.0
    envelope_wp = od.graph.shortest_path_envelope(
        _length_weighted_csr(mesh_wp), wp.array(seeded_np, dtype=wp.float32, device=mesh_wp.device)
    )

    assert np.isfinite(distance_igl).all()  # non-vacuity: every vertex reached ...
    assert distance_igl.max() > 0.5  # ... and the field propagated
    assert np.allclose(envelope_wp.numpy(), distance_igl, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("order", ["none", "hilbert", "shuffled"])
@pytest.mark.parametrize("field", ["source", "random"])
@pytest.mark.parametrize("mesh_name", MESHES)
def test_shortest_path_envelope_in_place_matches_the_capped_passes(
    request: pytest.FixtureRequest, mesh_name: str, field: str, order: str
) -> None:
    """
    Ordito against ordito: the uncapped forms and the capped passes agree bit for bit.

    Uncapped, a CUDA pass relaxes in place (``kernels/graph.shortest_path_envelope_pass``) and the
    CPU device sweeps and then runs Dijkstra (``shortest_path_envelope_dijkstra``); with
    ``max_iterations`` each pass reads the last pass's labels alone. All fall to one fixpoint, so a
    cap that does not bind must give the same bits, and a cap that binds a coarser answer. A
    distance from one source needs many passes, a random field few, which sends the CPU device
    down both of its branches. A node ``order`` (a Hilbert order of the vertices, or any
    permutation) changes only the schedule of the CUDA passes, so the bits stay. The distance
    oracle is ``test_shortest_path_envelope_is_the_edge_graph_distance``.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = mesh_tm.vertices.shape[0]
    if field == "source":
        seeded_np = np.full(n_vertices, 1e6, dtype=np.float32)
        seeded_np[0] = 0.0
    else:
        seeded_np = np.random.default_rng(7).random(n_vertices).astype(np.float32)
    adjacency = _length_weighted_csr(mesh_wp)
    values_wp = wp.array(seeded_np, dtype=wp.float32, device=mesh_wp.device)

    order_wp = None
    if order == "hilbert":
        order_wp = od.points.space_filling_order(mesh_wp.points)
    elif order == "shuffled":
        order_wp = wp.array(
            np.random.default_rng(3).permutation(n_vertices).astype(np.int32),
            dtype=wp.int32,
            device=mesh_wp.device,
        )
    in_place_np = od.graph.shortest_path_envelope(adjacency, values_wp, order=order_wp).numpy()
    capped_np = od.graph.shortest_path_envelope(
        adjacency, values_wp, max_iterations=n_vertices
    ).numpy()
    binding_np = od.graph.shortest_path_envelope(adjacency, values_wp, max_iterations=2).numpy()

    # Anti-vacuity: the field moved, and (from a source) two passes do not reach the fixpoint.
    assert np.any(in_place_np < seeded_np)
    if field == "source":
        assert in_place_np.max() < 1e5
        assert binding_np.max() == 1e6
    assert np.array_equal(in_place_np.view(np.int32), capped_np.view(np.int32))
    assert np.all(binding_np >= in_place_np)
    assert np.array_equal(values_wp.numpy(), seeded_np)


@pytest.mark.parametrize("field", ["source", "random"])
@pytest.mark.parametrize("numbering", ["own", "shuffled"])
@pytest.mark.parametrize("directed", [False, True])
def test_shortest_path_envelope_listed_blocks_match_the_capped_passes(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    numbering: str,
    directed: bool,
) -> None:
    """
    Ordito against ordito: the large-graph CUDA form and the capped passes agree bit for bit.

    ``kernels/graph.envelope_listed_blocks_pass`` is taken from a node count no fixture has, so
    the gate is lowered to 0. It lists a fallen node's neighbours through the node's own row, which
    a directed adjacency (here the lower triangle) does not answer for: the plain passes after it
    must finish that one. An ``order`` given is unused by it.
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_vertices = mesh_tm.vertices.shape[0]
    rng = np.random.default_rng(11)
    edges_np = mesh_tm.edges_unique
    weights_np = mesh_tm.edges_unique_length
    renumber_np = rng.permutation(n_vertices) if numbering == "shuffled" else np.arange(n_vertices)
    cols_np, rows_np = np.sort(renumber_np[edges_np], axis=1).T
    matrix_sp = sp.coo_matrix((weights_np, (rows_np, cols_np)), shape=(n_vertices, n_vertices))
    adjacency_sp = matrix_sp.tocsr() if directed else (matrix_sp + matrix_sp.T).tocsr()
    adjacency = od.array.bsr_from_csr(
        n_vertices,
        n_vertices,
        wp.array(adjacency_sp.indptr, dtype=wp.int32, device=mesh_wp.device),
        wp.array(adjacency_sp.indices, dtype=wp.int32, device=mesh_wp.device),
        wp.array(adjacency_sp.data, dtype=wp.float32, device=mesh_wp.device),
    )
    if field == "source":
        seeded_np = np.full(n_vertices, 1e6, dtype=np.float32)
        seeded_np[0] = 0.0
    else:
        seeded_np = rng.random(n_vertices).astype(np.float32)
    values_wp = wp.array(seeded_np, dtype=wp.float32, device=mesh_wp.device)
    order_wp = wp.array(rng.permutation(n_vertices).astype(np.int32), device=mesh_wp.device)

    monkeypatch.setattr(od.graph, "_ENVELOPE_LISTED_FROM", 0)
    listed_np = od.graph.shortest_path_envelope(adjacency, values_wp).numpy()
    ordered_np = od.graph.shortest_path_envelope(adjacency, values_wp, order=order_wp).numpy()
    capped_np = od.graph.shortest_path_envelope(
        adjacency, values_wp, max_iterations=n_vertices
    ).numpy()

    assert np.any(listed_np < seeded_np)
    assert np.array_equal(listed_np.view(np.int32), capped_np.view(np.int32))
    assert np.array_equal(ordered_np.view(np.int32), capped_np.view(np.int32))


def test_shortest_path_envelope_of_an_empty_graph(device: str) -> None:
    """Not a library comparison: a graph with no node has no value to cap."""
    adjacency = od.graph.edges_to_csr(0, odt.empty_2d((0, 2), wp.int32, device=device))
    capped_wp = od.graph.shortest_path_envelope(adjacency, warp_empty(0, wp.float32, device))
    assert capped_wp.numpy().tolist() == []


def test_shortest_path_envelope_invalid(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    The argument checks, and the guard on a negative edge weight.

    A negative weight makes the relaxation decrease without bound instead of converging. Without
    its guard the loop returns a plausible-looking array that keeps getting smaller as
    ``max_iterations`` grows -- silently wrong rather than raising, exactly what the docstring's
    "not admissible" note warns about.
    """
    mesh_tm, mesh_wp = sphere_irregular
    adjacency = _length_weighted_csr(mesh_wp)
    values_wp = wp.zeros(mesh_tm.vertices.shape[0], dtype=wp.float32, device=mesh_wp.device)
    with pytest.raises(ValueError, match="max_iterations must be non-negative"):
        od.graph.shortest_path_envelope(adjacency, values_wp, max_iterations=-1)
    with pytest.raises(ValueError, match="one entry per node"):
        od.graph.shortest_path_envelope(adjacency, odt.as_dense(values_wp[:3]))
    with pytest.raises(ValueError, match="order must list every node once"):
        od.graph.shortest_path_envelope(
            adjacency, values_wp, order=wp.zeros(3, dtype=wp.int32, device=mesh_wp.device)
        )
    edges, n_vertices = _mesh_vertex_edges(mesh_wp)
    with pytest.raises(ValueError, match="one entry per edge"):
        od.graph.edges_to_csr(n_vertices, edges, values_wp)

    device = mesh_wp.device
    weights_wp = wp.array(np.array([-1.0], dtype=np.float32), dtype=wp.float32, device=device)
    negative = od.graph.edges_to_csr(
        2, _edges_wp(np.array([[0, 1]], dtype=np.int32), device), weights_wp
    )
    two_values_wp = wp.array(
        np.array([0.0, 1000.0], dtype=np.float32), dtype=wp.float32, device=device
    )
    with pytest.raises(ValueError, match="non-negative"):
        od.graph.shortest_path_envelope(negative, two_values_wp, max_iterations=5)
    with pytest.raises(ValueError, match="non-negative"):
        od.graph.shortest_path_envelope(negative, two_values_wp)


def _edges_wp(edges_np: np.ndarray, device: wp.DeviceLike) -> odt.Array2dInt32:
    """Upload an ``(m, 2)`` edge list as a rank-2 ``int32`` array on ``device``."""
    return odt.as_array2d(
        wp.array(np.ascontiguousarray(edges_np, dtype=np.int32), dtype=wp.int32, device=device),
        wp.int32,
    )


def _partitions_equal(labels_wp: wp.array[wp.int32], labels_np: np.ndarray) -> bool:
    """Whether ``labels_wp`` and the reference's ``labels_np`` induce the same partition."""
    reference_wp = wp.array(labels_np.astype(np.int32), dtype=wp.int32, device=labels_wp.device)
    return od.equality.partitions_equal(labels_wp, reference_wp)
