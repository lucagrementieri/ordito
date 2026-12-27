"""
Benchmarks for ``ordito.halfedge``: edge twins and counter-clockwise vertex one-rings.

Two axes, and they measure different things:

* **scale** -- ``halfedge_twins`` is a hash, a radix sort and a pair-up pass, so its cost is the
  pure ``N`` one and this axis is the whole story for it.
* **valence** -- ``sphere_med`` against ``fan_hub``, with ``V`` and ``F`` pinned and the maximum
  vertex valence going 6 -> 40 960. ``vertex_one_rings`` gives one thread the rotation around each
  vertex, a linked walk of ``k`` dependent steps at a valence-``k`` hub, so the *widest* ring would
  set the launch's critical path however small the mesh is: a 40 960-halfedge serial walk in a
  single thread is the shape that made ``igl.principal_curvature`` take 110 s on this same mesh.
  On CUDA a ring that long is ranked by a block instead (rulers, segment walks and pointer jumping,
  ``kernels/halfedge.rank_long_rings``): ``fan_hub`` 0.054x its serial walk, about 4x
  ``sphere_med``'s call (2026-11-08). This is the group to watch for that path; the CPU device
  still walks.

``halfedge_twins`` sits on the suite's host-side floor over most of the scale axis, so that axis is
reporting launch overhead until the largest mesh, while ``vertex_one_rings`` still spreads on the
valence axis at pinned ``V`` and ``F``: the block ranking a hub scans every halfedge for its
rulers and walks segments of its ring, a floor a fixed share of a ring's length above a short
ring's walk.

``vertex_one_rings_scale`` re-times the same walk with twins precomputed over uniform valence-6
meshes, and is flat and launch-bound across a 64x face-count range. With the valence group that is
the whole cost model here -- ring width matters, mesh size does not.

Both are pure connectivity, so the vertex positions never enter ordito's rows.

References
----------
**libigl**'s ``igl.triangle_triangle_adjacency`` is ``halfedge_twins`` in another layout: its
``(n_faces, 3)`` ``TT``/``TTi`` pair names, per halfedge, the twin's face and corner.

**meshlib** holds a halfedge structure, ``MeshTopology``, so building a mesh pairs the twins and
orders every vertex's ring at once. ``mn.meshFromFacesVerts`` is what both its rows time: an upper
bound for ``halfedge_twins``, and the like-for-like of ``vertex_one_rings`` from faces alone. It has
no row in ``vertex_one_rings_scale``, whose ordito call is handed the twins.

**trimesh**'s ``vertex_neighbors`` and ``igl.vertex_triangle_adjacency`` group the neighbours of a
vertex without ordering them, which is the easier half of a ring, so neither is timed.
**potpourri3d** builds geometry-central's halfedge mesh inside its solvers and does not expose it.
"""

from __future__ import annotations

import igl
import pytest

import ordito as od
from conftest import BenchCase


@pytest.mark.benchmark(group="halfedge_twins")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito", "igl", "meshlib")
def test_halfedge_twins(bench_case: BenchCase) -> None:
    """
    Pair the halfedges of every edge: the ``N``-driven half of this module.

    igl builds its per-face ``TT``/``TTi`` tables; meshlib builds a whole halfedge mesh, rings and
    a vertex buffer included, so its row is an upper bound.
    """
    if bench_case.kind == "igl":
        faces_np = bench_case.faces_np
        neighbors_igl, _ = bench_case.run(lambda: igl.triangle_triangle_adjacency(faces_np))
        assert neighbors_igl.shape == (bench_case.n_faces, 3)
        return
    if bench_case.kind == "meshlib":
        assert bench_case.run(bench_case.new_mesh_ml).topology.numValidFaces() == bench_case.n_faces
        return
    faces, n_vertices = bench_case.faces_wp, bench_case.n_vertices
    twins = bench_case.run(lambda: od.halfedge.halfedge_twins(faces, n_vertices=n_vertices))
    assert twins.shape == (faces.size,)


@pytest.mark.benchmark(group="require_matching_twins")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_require_matching_twins(bench_case: BenchCase) -> None:
    """
    Validating a caller-supplied twin table: one check launch and the readback that raises on it.

    At ``halfedge_twins``'s points, so the two read side by side as what a caller supplying
    ``twins=`` pays to have it checked against building it. Ordito only: no reference exposes a
    caller-supplied twin table.
    """
    faces, n_vertices = bench_case.faces_wp, bench_case.n_vertices
    twins = od.halfedge.halfedge_twins(faces, n_vertices=n_vertices)
    bench_case.run(lambda: od.halfedge.require_matching_twins(faces, twins))
    assert twins.shape == (faces.size,)


@pytest.mark.benchmark(group="vertex_one_rings")
@pytest.mark.benchaxis("valence")
@pytest.mark.benchlibs("ordito", "meshlib")
def test_vertex_one_rings(bench_case: BenchCase) -> None:
    """
    Every vertex's ordered ring from faces alone: on the valence axis the widest ring dominates.

    meshlib's counterpart is the construction of its halfedge mesh, whose ``next`` pointers are the
    rings.
    """
    if bench_case.kind == "meshlib":
        assert bench_case.run(bench_case.new_mesh_ml).topology.numValidFaces() == bench_case.n_faces
        return
    faces, n_vertices = bench_case.faces_wp, bench_case.n_vertices
    ring, offsets, _ = bench_case.run(
        lambda: od.halfedge.vertex_one_rings(faces, n_vertices=n_vertices)
    )
    assert offsets.shape == (n_vertices + 1,)
    assert ring.shape == (faces.size,)


@pytest.mark.benchmark(group="vertex_one_rings_scale")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_vertex_one_rings_scale(bench_case: BenchCase) -> None:
    """The same walk over uniform valence-6 meshes, for the ``N`` slope without the hub."""
    faces, n_vertices = bench_case.faces_wp, bench_case.n_vertices
    twins = od.halfedge.halfedge_twins(faces, n_vertices=n_vertices)
    _, offsets, _ = bench_case.run(
        lambda: od.halfedge.vertex_one_rings(faces, twins=twins, n_vertices=n_vertices)
    )
    assert offsets.shape == (n_vertices + 1,)


@pytest.mark.benchmark(group="halfedge_mates")
@pytest.mark.benchaxis("scale")
@pytest.mark.benchlibs("ordito")
def test_halfedge_mates(bench_case: BenchCase) -> None:
    """
    The mate code of every halfedge, with the vertex count passed (bucketed on a large CUDA mesh).

    The pairing ``halfedge_twins`` is built on, at its points, so the two read side by side.
    Ordito only: the test oracle is a NumPy grouping of the halfedge rows.
    """
    faces, n_vertices = bench_case.faces_wp, bench_case.n_vertices
    mates = bench_case.run(lambda: od.halfedge.halfedge_mates(faces, n_vertices))
    assert mates.shape == (faces.size,)
