"""
Tests for ``ordito._serial_mesh``: the host half-edge editing behind ``method="meshlib"``.

The public options it serves (``holes.fill_smooth``, ``stitch_smooth``, ``refill_region``,
``bridge_edges_smooth``, ``smoothing.smooth_region_boundary``) are compared with MeshLib in their
own modules; this file pins the one step whose input sizes those comparisons do not reach, the
builder's numbering of large triangle lists.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh as tm
import warp as wp
from meshlib import mrmeshpy as mm

from ordito import _serial_mesh
from tests.conversions import meshlib_topology_to_numpy, numpy_to_meshlib_triangulation


def _icosphere_faces(subdivisions: int) -> np.ndarray:
    return np.asarray(tm.creation.icosphere(subdivisions).faces, dtype=np.int64)


def _with_fin(faces_np: np.ndarray) -> np.ndarray:
    """Add a third triangle on the first face's first edge, to a new vertex: non-manifold."""
    fin = [faces_np[0, 0], faces_np[0, 1], faces_np.max() + 1]
    return np.vstack([faces_np, fin])


def _open(faces_np: np.ndarray) -> np.ndarray:
    """Delete 20 scattered faces, and make one face degenerate: rims, and a face to skip."""
    rng = np.random.default_rng(3)
    opened = np.delete(faces_np, rng.choice(faces_np.shape[0], 20, replace=False), axis=0)
    opened[5, 2] = opened[5, 0]
    return opened


def _pinched(faces_np: np.ndarray) -> np.ndarray:
    """Delete 20 scattered faces and two that face each other across a vertex: a two-fan vertex."""
    rng = np.random.default_rng(3)
    star = np.flatnonzero((faces_np == 700).any(axis=1))
    first = star[0]
    shared = [np.isin(faces_np[f], faces_np[first]).sum() for f in star]
    across = star[int(np.argmin(shared))]
    scattered = rng.choice(faces_np.shape[0], 20, replace=False)
    return np.delete(faces_np, np.union1d(scattered, [first, across]), axis=0)


def _touching(faces_np: np.ndarray) -> np.ndarray:
    """Join two copies at vertex 700, which two closed fans then share."""
    copy = faces_np + faces_np.max() + 1
    return np.vstack([faces_np, np.where(faces_np == 700, 700, copy)])


def _shuffled(faces_np: np.ndarray) -> np.ndarray:
    return faces_np[np.random.default_rng(7).permutation(faces_np.shape[0])]


def _fan_faces(n_rim: int) -> np.ndarray:
    """Return a closed fan of ``n_rim`` triangles about vertex ``n_rim``, a hub of that valence."""
    ring = np.arange(n_rim, dtype=np.int64)
    return np.stack([np.full(n_rim, n_rim), ring, np.roll(ring, -1)], axis=1)


def _with_twin_edge(faces_np: np.ndarray) -> np.ndarray:
    """Add a triangle using the first face's first edge the same way, which both builders skip."""
    return np.vstack([faces_np, [faces_np[0, 0], faces_np[0, 1], faces_np.max() + 1]])


# The builder's three forms, by size and manifoldness: under 8 192 triangles, face at a time; from
# there a manifold list numbered by corners (closed, and open with a skipped degenerate face); a
# non-manifold one face at a time again, in one part below 32 768 triangles and by vertex-range
# parts joined above it (in mesh order and shuffled, so the parts' border triangles interleave).
@pytest.mark.parametrize(
    "faces_np",
    [
        pytest.param(_icosphere_faces(4), id="face-by-face"),
        pytest.param(_icosphere_faces(5), id="corners-closed"),
        pytest.param(_open(_icosphere_faces(5)), id="corners-open"),
        pytest.param(_pinched(_icosphere_faces(5)), id="corners-pinched"),
        pytest.param(_shuffled(_pinched(_icosphere_faces(5))), id="corners-pinched-shuffled"),
        pytest.param(_with_fin(_icosphere_faces(5)), id="non-manifold"),
        pytest.param(_with_fin(_icosphere_faces(6)), id="partitioned"),
        pytest.param(_shuffled(_with_fin(_icosphere_faces(6))), id="partitioned-shuffled"),
        pytest.param(_fan_faces(1024), id="hub"),
        pytest.param(_shuffled(_fan_faces(1024)), id="hub-shuffled"),
        pytest.param(_with_twin_edge(_fan_faces(1024)), id="hub-twin-edge"),
    ],
)
def test_build_numbers_edges_as_meshlib(device: str, faces_np: np.ndarray) -> None:
    """
    Class A against ``topologyFromTriangles``: every half-edge record, equal by id.

    Every tie the ``method="meshlib"`` options break (a split queue's, a band search's) reads
    edge ids, so the builder must number edges, link rings and pick each vertex's and face's edge
    exactly as MeshLib does, for each of its builders. The non-manifold fin is left out by both.
    The hubs take the face-at-a-time builder's edge index (``_INDEXED_BUILD_VALENCE``); on the
    twin edge it finds the edge already faced that way, and both skip the triangle.
    """
    topology_ml = mm.topologyFromTriangles(numpy_to_meshlib_triangulation(faces_np))
    records_ml = meshlib_topology_to_numpy(topology_ml)
    topology = _serial_mesh.build(faces_np, int(faces_np.max()) + 1, device)
    # Non-vacuity: MeshLib linked every face but the fin or the degenerate one.
    assert np.count_nonzero(records_ml["edge_per_face"] >= 0) >= faces_np.shape[0] - 1
    for name, record_ml in records_ml.items():
        assert np.array_equal(topology.array(name), record_ml), name


@pytest.mark.parametrize(
    ("faces_np", "taken"),
    [
        pytest.param(_icosphere_faces(5), True, id="closed"),
        pytest.param(_shuffled(_pinched(_icosphere_faces(5))), True, id="pinched"),
        pytest.param(_with_fin(_icosphere_faces(5)), False, id="fin"),
        pytest.param(_with_twin_edge(_icosphere_faces(5)), False, id="twin-edge"),
        pytest.param(_open(_icosphere_faces(5)), False, id="degenerate"),
        pytest.param(_shuffled(_icosphere_faces(6))[:40_000], False, id="three-fans"),
        pytest.param(_touching(_icosphere_faces(5)), False, id="two-closed-fans"),
        pytest.param(_fan_faces(1024), False, id="hub"),
    ],
)
def test_device_build_takes_manifold_lists_alone(
    device: str, faces_np: np.ndarray, taken: bool
) -> None:
    """
    Ordito against ordito: the device build equals the host's corner build, or refuses the list.

    The comparison above goes through whichever build took the list, so this pins which one did: a
    device build refusing everything, or taking a list the corner build does not, fails here.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the device build runs on CUDA alone")
    tris = faces_np.astype(np.int32)
    n_vertices = int(tris.max()) + 1
    built = _serial_mesh._build_on_device(tris, n_vertices, device)  # pyright: ignore[reportPrivateUsage]
    assert (built is not None) == taken
    if built is None:
        return
    host = _serial_mesh._build_by_corners(tris, n_vertices)  # pyright: ignore[reportPrivateUsage]
    assert host is not None
    for name in ("nxt", "prv", "org", "lft", "edge_per_vertex", "edge_per_face"):
        assert np.array_equal(built.array(name), host.array(name)), name
