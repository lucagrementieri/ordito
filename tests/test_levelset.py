"""
Regression tests for ``ordito.levelset``.

The level-set offset against pymeshlab's uniform resampler and MeshLib's ``offsetMesh``, both of
which march the same kind of field -- plus the invariant that is stronger than either comparison:
every output vertex must sit at the requested signed distance from the input.
"""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import igl
import manifold3d as m3
import numpy as np
import pymeshlab as ml
import pytest
import pyvista as pv
import torch
import trimesh as tm
import warp as wp
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
from pytorch3d.ops.marching_cubes import marching_cubes as p3d_marching_cubes
from scipy.spatial import cKDTree
from warp.geometry import IsoSurfaceMarchingCubes

import ordito as od
import ordito.typing as odt
from ordito import _common
from ordito.constants import ALLCLOSE_ATOL, ALLCLOSE_RTOL
from ordito.kernels import levelset as kernel_levelset
from tests import level_set_functions
from tests.comparisons import (
    assert_nearest_bijection,
    assert_same_as_manifold3d,
    assert_unordered_rows_equal,
    euler_characteristic,
    hausdorff_two_sided,
    open_edge_count,
    symmetric_surface_distance,
)
from tests.conftest import BOUNDARY_MESHES, CLOSED_MESHES
from tests.conversions import (
    mesh_igl,
    meshlib_to_trimesh,
    numpy_to_warp,
    points_to_warp,
    trimesh_to_meshlib,
    trimesh_to_pymeshlab,
    warp_empty,
    warp_to_trimesh,
)

# One spacing for every comparison here, passed to both sides so neither is resampled finer than
# the other. 0.05 on a unit sphere is ~70 samples across, which is what the automatic default lands
# on and coarse enough to keep the reference rows quick.
_VOXEL = 0.05


def _sphere_field(resolution: int, radius: float) -> np.ndarray:
    """Build an analytic SDF of a sphere on a ``[-1, 1]`` lattice: the exact-answer fixture."""
    axis_np = np.linspace(-1.0, 1.0, resolution)
    x_np, y_np, z_np = np.meshgrid(axis_np, axis_np, axis_np, indexing="ij")
    return (np.sqrt(x_np**2 + y_np**2 + z_np**2) - radius).astype(np.float32)


@pytest.mark.parity("marching_cubes", "igl", "pyvista")
def test_marching_cubes_matches_igl_and_pyvista(device: str) -> None:
    """
    Class A: the same vertices and the same triangles, once each lattice convention is applied.

    Three implementations of one case table, and they agree **exactly** rather than closely -- on a
    24^3 unit-sphere SDF over ``[-1.5, 1.5]^3``, all three return **1 128** vertices, **2 252**
    faces and a mean radius of **0.999226** to six digits. That is what makes this group the
    best-referenced function in the package; the fourth implementation (meshlib) is the test above.

    The whole content of the comparison is the lattice convention, and the two references disagree
    with each other about it, which is the reason both are here:

    * **igl** takes the sample *positions* explicitly as ``GV`` and wants them in **Fortran** order,
      with ``nx, ny, nz`` separately. It returns **three** values -- a 2-tuple unpack raises
      ``ValueError: too many values to unpack``.
    * **pyvista**'s ``ImageData`` addresses samples on grid **nodes**, so its ``origin`` is
      ordito's ``bounds`` lower corner *directly* -- the exact opposite of MeshLib's
      voxel-*centre* origin, which the test above shifts by half a voxel. Its ``point_data`` wants
      Fortran order too.

    Getting either convention wrong shifts the marched surface by up to a voxel rather than raising,
    so the mean-radius assert is the guard: at this resolution a half-voxel shift moves it by 0.065,
    five hundred times the 1e-04 tolerance below.

    **Bug class excluded:** a case table that emits the right count of the wrong triangles, or
    winds them the wrong way. The meshes are compared up to vertex numbering, face order and each
    face's starting corner ([`meshes_allclose`][ordito.equality.meshes_allclose]), since nothing
    pins the three libraries to one emission order, with each triangle's winding kept: igl's are
    ordito's exactly, VTK's are ordito's with every triangle reversed (its contour filter's own
    winding, the one transform here), measured on both devices.
    """
    resolution, half, radius = 24, 1.5, 1.0
    axis_np = np.linspace(-half, half, resolution)
    x_np, y_np, z_np = np.meshgrid(axis_np, axis_np, axis_np, indexing="ij")
    field_np = np.sqrt(x_np**2 + y_np**2 + z_np**2) - radius

    field_wp = wp.array(
        np.ascontiguousarray(field_np, dtype=np.float32), dtype=wp.float32, device=device
    )
    bounds = (wp.vec3(-half, -half, -half), wp.vec3(half, half, half))
    vertices_wp, faces_wp = od.levelset.marching_cubes(
        odt.as_array3d(field_wp, wp.float32), 0.0, bounds=bounds
    )
    vertices_np = vertices_wp.numpy().astype(np.float64)

    lattice_igl = np.ascontiguousarray(
        np.stack([x_np.ravel(order="F"), y_np.ravel(order="F"), z_np.ravel(order="F")], axis=1),
        dtype=np.float64,
    )
    vertices_igl, faces_igl, _info_igl = igl.marching_cubes(
        np.ascontiguousarray(field_np.ravel(order="F"), dtype=np.float64),
        lattice_igl,
        resolution,
        resolution,
        resolution,
        0.0,
    )

    spacing = 2.0 * half / (resolution - 1)
    grid_pv = pv.ImageData(
        dimensions=(resolution, resolution, resolution),
        origin=(-half, -half, -half),
        spacing=(spacing, spacing, spacing),
    )
    grid_pv.point_data["field"] = field_np.ravel(order="F")
    contour_pv = grid_pv.contour([0.0], scalars="field")
    vertices_pv = np.asarray(contour_pv.points, dtype=np.float64)

    assert len(vertices_np) > 0  # non-vacuity: there is a surface to compare
    faces_np = faces_wp.numpy().reshape(-1, 3)
    for reference_np, reference_faces_np in (
        (np.asarray(vertices_igl, dtype=np.float64), np.asarray(faces_igl)),
        # VTK's contour filter winds every triangle the other way round.
        (vertices_pv, contour_pv.regular_faces[:, ::-1]),
    ):
        assert reference_np.shape[0] == len(vertices_np)
        assert reference_faces_np.shape[0] == faces_np.shape[0]
        # The same triangles with the same winding, up to vertex numbering and face order.
        reference_vertices_wp, reference_faces_wp = numpy_to_warp(
            reference_np, reference_faces_np, device
        )
        assert od.equality.meshes_allclose(
            vertices_wp, faces_wp, reference_vertices_wp, reference_faces_wp, rtol=0.0, atol=1e-5
        )
        # A half-voxel origin error moves this by 0.065; the tolerance is 1e-04.
        assert np.isclose(
            np.linalg.norm(reference_np, axis=1).mean(),
            np.linalg.norm(vertices_np, axis=1).mean(),
            rtol=0.0,
            atol=1e-4,
        )
        # The vertex sets match as sets: no library promises an emission order.
        residual_np, matched_np = map(np.asarray, cKDTree(vertices_np).query(reference_np))
        assert residual_np.max() < 1e-5
        assert np.unique(matched_np).size == reference_np.shape[0]


@pytest.mark.parametrize("method", ["igl", "pyvista"])
def test_marching_cubes_library_names_are_classic(
    device: str, method: Literal["igl", "pyvista"]
) -> None:
    """
    Ordito against ordito: each library name is the default ``"classic"``, bit for bit.

    The aliases name libraries the default reproduces, which are its oracles
    (``test_marching_cubes_matches_igl_and_pyvista``).
    """
    axis_np = np.linspace(-1.5, 1.5, 16)
    x_np, y_np, z_np = np.meshgrid(axis_np, axis_np, axis_np, indexing="ij")
    field_np = np.sqrt(x_np**2 + y_np**2 + z_np**2) - 1.0
    field_wp = odt.as_array3d(
        wp.array(np.ascontiguousarray(field_np, dtype=np.float32), dtype=wp.float32, device=device),
        wp.float32,
    )
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp)
    alias_vertices_wp, alias_faces_wp = od.levelset.marching_cubes(field_wp, method=method)
    assert faces_wp.size > 0  # non-vacuity: there is a surface
    assert np.array_equal(alias_vertices_wp.numpy(), vertices_wp.numpy())
    assert np.array_equal(alias_faces_wp.numpy(), faces_wp.numpy())


@pytest.mark.parity("marching_cubes", "meshlib")
def test_marching_cubes_matches_meshlib(device: str) -> None:
    """
    Class A (``od.equality.meshes_allclose``), once ``params.origin`` is shifted half a voxel.

    MeshLib's ``marchingCubes`` marches the same lattice with the same case table, so given the
    identical field the two return the *same mesh* -- 3 744 vertices and 7 484 faces on both sides
    here, agreeing to a two-sided Hausdorff of **1.2e-07**, which is the float32 floor
    ``getNumpyVerts`` bottoms out at. ``params.origin`` addresses the voxel **centre**, and that
    input convention is the whole content of the comparison and load-bearing: where ordito's
    ``bounds`` lower corner is the position of sample ``[0, 0, 0]``, ``params.origin`` is that
    sample's *cell* corner, so passing the same number to both leaves the surfaces a rigid
    half-voxel apart -- measured at 0.0369, exactly the half diagonal ``sqrt(3) * spacing / 2``, and
    3e5 times the agreement the shift buys.


    ``lessInside=True`` is the other convention, and it is the winding rather than the geometry:
    with it the extracted volume is ``+0.902`` against ordito's ``+0.902`` (8e-08 relative), and
    with ``lessInside=False`` it is exactly the negation. True is the value that matches ordito's
    outside-positive field convention.

    The comparison is the triangulation, not the point set: the two meshes are equal up to vertex
    numbering, face order and each face's starting corner, with every vertex matched one to one
    (at 1.2e-07) and each triangle's winding kept. Beside it, both meshes are closed (no boundary
    edge) with Euler characteristic 2.
    """
    resolution, radius = 48, 0.6
    field_np = _sphere_field(resolution, radius)
    spacing = 2.0 / (resolution - 1)
    field_wp = wp.array(field_np, dtype=wp.float32, device=device)
    vertices_wp, faces_wp = od.levelset.marching_cubes(
        odt.as_array3d(field_wp, wp.float32),
        bounds=(wp.vec3(-1.0, -1.0, -1.0), wp.vec3(1.0, 1.0, 1.0)),
    )
    vertices_np, faces_od_np = vertices_wp.numpy(), faces_wp.numpy().reshape(-1, 3)

    def march_ml(origin: float) -> tuple[np.ndarray, np.ndarray]:
        """March the identical field with the lower corner at ``origin`` on every axis."""
        # The stub names the parameter ``3DvoxelsArray``, which is not an identifier.
        volume_ml = mn.simpleVolumeFrom3Darray(field_np)  # pyright: ignore[reportCallIssue]
        volume_ml.voxelSize = mm.Vector3f(spacing, spacing, spacing)
        params_ml = mm.MarchingCubesParams()
        params_ml.iso = 0.0
        params_ml.lessInside = True
        params_ml.origin = mm.Vector3f(origin, origin, origin)
        mesh_ml = mm.marchingCubes(volume_ml, params_ml)
        return np.asarray(mn.getNumpyVerts(mesh_ml)), np.asarray(mn.getNumpyFaces(mesh_ml.topology))

    vertices_ml_np, faces_ml_np = march_ml(-1.0 - spacing / 2)
    assert faces_ml_np.shape[0] > 0
    assert vertices_ml_np.shape[0] == len(vertices_np)
    assert faces_ml_np.shape[0] == faces_od_np.shape[0]
    # The same triangles with the same winding, through a vertex bijection at the float32 floor.
    vertices_ml_wp, faces_ml_wp = numpy_to_warp(vertices_ml_np, faces_ml_np, device)
    assert od.equality.meshes_allclose(
        vertices_wp, faces_wp, vertices_ml_wp, faces_ml_wp, rtol=0.0, atol=1e-5
    )

    # The transform is the claim, so show the un-shifted call fails by the half diagonal.
    unshifted_np = march_ml(-1.0)[0]
    assert hausdorff_two_sided(vertices_np, unshifted_np) == pytest.approx(
        math.sqrt(3.0) * spacing / 2.0, rel=1e-3
    )

    # Invariants a point-set match cannot see: both are closed spheres, and both wind outward.
    for mesh_faces_np in (faces_od_np, faces_ml_np):
        assert open_edge_count(mesh_faces_np) == 0
        assert euler_characteristic(mesh_faces_np) == 2
    volume_od = tm.Trimesh(vertices_np, faces_od_np, process=False).volume
    volume_ml = tm.Trimesh(vertices_ml_np, faces_ml_np, process=False).volume
    assert volume_od > 0.0
    assert volume_ml == pytest.approx(volume_od, rel=1e-5)


@pytest.mark.parity("marching_cubes", "pytorch3d")
def test_marching_cubes_matches_pytorch3d(device: str) -> None:
    """
    Class B: the same vertices and, cell by cell, the same polygon, after one named axis transform.

    ``return_local_coords=False`` makes pytorch3d emit lattice indices, which is what
    ``marching_cubes`` returns without ``bounds`` -- but pytorch3d reads its volume as
    ``(D, H, W)`` and writes each vertex as ``(x, y, z) = (w, h, d)``, the **reverse** of ordito's
    ``(i, j, k)`` index order. That is the named transform: reverse pytorch3d's coordinate columns,
    and reverse its triangles' winding, since an axis reversal is a reflection. The field is an
    off-centre tilted ellipsoid on purpose. The radial field this test used before is symmetric
    under the reversal: it matched the vertices with no transform at all and, read untransformed,
    gave the "324 of 956 triangles shared" this row was once declined on. Here the untransformed
    match misses by whole lattice cells, which is the assert that keeps the transform load-bearing.

    Measured on the 20^3 ellipsoid at ``iso = 0.9``: **704** vertices and **1 400** faces from
    both, the transformed coordinates agree to one ``float32`` ulp, and every one of the **704**
    occupied cells holds the same directed rim polygon. What the two do not share is how a cell's
    polygon is triangulated: **1 256** of the 1 400 triangles coincide (824 of 956 on the radial
    field, 4 684 of 5 910 on a trigonometric one), and the other diagonal choice moves area and
    volume by 1.5e-7 and 3.7e-5 (up to 1.9e-5 and 6.9e-5 on the trigonometric field), so the
    surfaces are compared polygon by polygon rather than triangle by triangle or by a 1e-5 volume.

    One ulp, not ``0.0``: pytorch3d interpolates ``p1 * (1 - ratio) + p2 * ratio``, which a compiler
    targeting FMA contracts to ``fma(p2, ratio, p1 * (1 - ratio))``, one rounding instead of two.
    pytorch3d is compiled from source, so its last bit follows the build: GCC 13 at its default
    target matched ordito at ``0.0``, and CI's Ubuntu 26.04 build (2026-11-17) moved 129 of 702
    vertices by exactly one ulp (``1.907e-06`` at coordinates 16-19), as that formula evaluated
    with and without FMA reproduces. A wrong interpolation misses by a fraction of a cell.

    Note the import: ``marching_cubes`` is **not** re-exported from ``pytorch3d.ops``, only from
    ``pytorch3d.ops.marching_cubes``, so ``p3d_ops.marching_cubes`` is an ``AttributeError``.
    """
    resolution, extent, iso = 20, 1.5, 0.9
    axis_np = np.linspace(-extent, extent, resolution)
    x_np, y_np, z_np = np.meshgrid(axis_np, axis_np, axis_np, indexing="ij")
    field_np = (
        (x_np - 0.13) ** 2 + 1.7 * (y_np + 0.07) ** 2 + 0.6 * z_np**2 + 0.3 * x_np * y_np
    ).astype(np.float32)

    vertices_p3d, faces_p3d = p3d_marching_cubes(
        torch.as_tensor(field_np, device=device)[None], isolevel=iso, return_local_coords=False
    )
    vertices_p3d = vertices_p3d[0].cpu().numpy()
    faces_p3d = faces_p3d[0].cpu().numpy()

    field_wp = wp.array(field_np, dtype=wp.float32, device=device)
    vertices_wp, faces_wp = od.levelset.marching_cubes(odt.as_array3d(field_wp, wp.float32), iso)
    vertices_np, faces_od_np = vertices_wp.numpy(), faces_wp.numpy().reshape(-1, 3)

    assert vertices_p3d.shape[0] > 0
    assert faces_od_np.shape[0] == faces_p3d.shape[0]
    # The transform is load-bearing: untransformed, the vertex sets miss by whole cells.
    assert np.max(cKDTree(vertices_p3d).query(vertices_np)[0]) > 1.0
    # One ulp at the largest lattice coordinate, the most an FMA-contracted reference build moves
    # a vertex along its edge (strict bound: 1.5 ulp passes one, fails two).
    one_ulp = float(np.spacing(np.float32(resolution - 1)))
    matched_np = assert_nearest_bijection(
        np.ascontiguousarray(vertices_p3d[:, ::-1]), vertices_np, 1.5 * one_ulp
    )
    faces_p3d_np = matched_np[faces_p3d[:, ::-1]]

    rims_od = _cell_rims(faces_od_np, vertices_np)
    rims_p3d = _cell_rims(faces_p3d_np, vertices_np)
    assert len(rims_od) > 100  # non-vacuity: many occupied cells
    assert rims_od == rims_p3d
    # And the triangulations genuinely differ, which is why the comparison is per polygon.
    shared = {tuple(np.roll(row, -np.argmin(row))) for row in faces_od_np} & {
        tuple(np.roll(row, -np.argmin(row))) for row in faces_p3d_np
    }
    assert len(shared) < faces_od_np.shape[0]

    for mesh_faces_np in (faces_od_np, faces_p3d_np):
        assert open_edge_count(mesh_faces_np) == 0
        assert euler_characteristic(mesh_faces_np) == 2
        assert tm.Trimesh(vertices_np, mesh_faces_np, process=False).volume > 0.0


def _cell_rims(
    faces_np: np.ndarray, vertices_np: np.ndarray
) -> dict[tuple[int, ...], frozenset[tuple[int, int]]]:
    """
    Map each lattice cell to the directed rim of the triangles marching cubes emitted in it.

    A triangle's cell is the floor of its centroid (its corners lie on that cell's edges), and the
    rim is the set of directed edges whose reverse no triangle of the same cell carries: the
    polygon the case table chose, independent of how it was triangulated.
    """
    cells_np = np.floor(vertices_np[faces_np].mean(axis=1)).astype(np.int64)
    edges: dict[tuple[int, ...], set[tuple[int, int]]] = {}
    for cell_np, (a, b, c) in zip(cells_np, faces_np.tolist(), strict=True):
        edges.setdefault(tuple(cell_np.tolist()), set()).update(((a, b), (b, c), (c, a)))
    return {
        cell: frozenset(edge for edge in directed if (edge[1], edge[0]) not in directed)
        for cell, directed in edges.items()
    }


@pytest.mark.parametrize("active", [False, True], ids=["every-node", "active-nodes"])
@pytest.mark.parametrize("case", ["anisotropic", "ties", "nan"])
def test_marching_cubes_is_warps_extraction_bit_for_bit(
    device: str, case: str, active: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A: byte-identical to ``warp.geometry.IsoSurfaceMarchingCubes.extract``, buffer order too.

    ``marching_cubes`` ports Warp's dense extraction with its own bookkeeping, and promises the same
    vertex numbering, triangle order and interpolation arithmetic. The arms reach what a port gets
    wrong: an anisotropic lattice with world bounds (the per-axis spacing), values quantized onto
    ``iso`` (the ``>=`` side of every comparison), and NaN and infinite samples. There the one
    documented departure is checked instead: Warp's case code reads NaN as below ``iso`` while its
    edge test never crosses, so a cell with a NaN corner names edges with no vertex (``-1``);
    ordito emits no triangle for such a cell, so its faces are Warp's with those cells' triangles
    removed (Class B: equal after that named filter), and every index names a vertex.

    Both counting forms are forced: a count a node, and the large-lattice form that counts only
    the active nodes of a bitmask (``_MARCHING_CUBES_ACTIVE_FROM``), whose owner lookups go
    through the bits' ranks.
    """
    monkeypatch.setattr(od.levelset, "_MARCHING_CUBES_ACTIVE_FROM", 0 if active else 1 << 62)
    rng = np.random.default_rng(7)
    bounds = None
    iso = 0.0
    if case == "anisotropic":
        field_np = rng.standard_normal((17, 23, 31))
        bounds = (wp.vec3(0.3, -2.0, 5.0), wp.vec3(1.7, 4.0, 5.5))
    elif case == "ties":
        field_np = np.round(rng.standard_normal((20, 20, 20)) * 2.0) / 2.0
        iso = 0.5
    else:
        field_np = rng.standard_normal((16, 16, 16))
        field_np[3:5, 4, 7] = np.nan
        field_np[10, 10, 10] = np.inf
    field_wp = odt.as_array3d(
        wp.array(field_np.astype(np.float32), dtype=wp.float32, device=device), wp.float32
    )
    lower, upper = bounds if bounds is not None else (None, None)
    # Warp annotates the field ``wp.array3d``, a static helper no runtime array is typed as.
    vertices_warp, faces_warp = IsoSurfaceMarchingCubes.extract(
        cast("wp.array3d[wp.float32]", field_wp), iso, lower=lower, upper=upper
    )
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp, iso, bounds=bounds)
    assert faces_warp.size > 0
    assert np.array_equal(
        vertices_wp.numpy().view(np.uint32), vertices_warp.numpy().view(np.uint32)
    )
    if case != "nan":
        assert np.array_equal(faces_wp.numpy(), faces_warp.numpy())
        return
    kept_np = _cells_without_nan_triangles(field_np.astype(np.float32), iso)
    assert (faces_warp.numpy() == -1).any(), "the NaN arm never reached an edge with no vertex"
    assert not kept_np.all(), "the NaN arm dropped no triangle"
    assert np.array_equal(
        faces_wp.numpy().reshape(-1, 3), faces_warp.numpy().reshape(-1, 3)[kept_np]
    )
    assert faces_wp.numpy().min() >= 0
    assert faces_wp.numpy().max() < vertices_wp.size


def _cells_without_nan_triangles(field_np: np.ndarray, iso: float) -> np.ndarray:
    """Mask over Warp's triangles: ``True`` for those of a cell with no NaN corner."""
    cells = tuple(n - 1 for n in field_np.shape)
    codes_np = np.zeros(cells, dtype=np.int64)
    nan_cell_np = np.zeros(cells, dtype=bool)
    for bit, (di, dj, dk) in enumerate(IsoSurfaceMarchingCubes.CUBE_CORNER_OFFSETS):
        corner_np = field_np[di : di + cells[0], dj : dj + cells[1], dk : dk + cells[2]]
        codes_np |= (corner_np >= iso).astype(np.int64) << bit
        nan_cell_np |= np.isnan(corner_np)
    ranges_np = np.asarray(IsoSurfaceMarchingCubes.CASE_TO_TRI_RANGE, dtype=np.int64)
    triangles_np = (ranges_np[codes_np + 1] - ranges_np[codes_np]) // 3
    return np.repeat(~nan_cell_np.ravel(), triangles_np.ravel())


def test_marching_cubes_emits_no_triangle_in_a_cell_with_a_nan_corner(device: str) -> None:
    """
    Not a library comparison: Warp's extraction is the reference and returns ``-1`` faces here.

    One cell with a NaN corner and its other seven corners above ``iso``: Warp's case code reads
    the NaN as below and emits a triangle over the corner's three edges, none of which crosses, so
    its faces are all ``-1``. Here the cell emits nothing, so the result is empty -- and the face
    buffer, sized by the triangle count, must not be returned unwritten. Then a corner of that
    cell drops below ``iso`` and a finite cell wholly above it is stacked on: the corner's three
    crossing edges belong only to the NaN cell, so their vertices are kept, Warp's bit for bit,
    with no face naming them (a vertex count but no face count). ``method="lewiner"`` makes a
    vertex only for an edge a triangulated cell shares, so on that stack it returns nothing at all.
    """
    field_np = np.ones((2, 2, 2), dtype=np.float32)
    field_np[0, 0, 0] = np.nan
    field_wp = odt.as_array3d(wp.array(field_np, dtype=wp.float32, device=device), wp.float32)
    _vertices_warp, faces_warp = IsoSurfaceMarchingCubes.extract(
        cast("wp.array3d[wp.float32]", field_wp), 0.0
    )
    assert np.array_equal(faces_warp.numpy(), [-1, -1, -1])
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp)
    assert vertices_wp.size == 0
    assert faces_wp.size == 0

    field_np = np.ones((2, 2, 3), dtype=np.float32)
    field_np[0, 0, 0] = np.nan
    field_np[1, 1, 0] = -1.0
    field_wp = odt.as_array3d(wp.array(field_np, dtype=wp.float32, device=device), wp.float32)
    vertices_warp, faces_warp = IsoSurfaceMarchingCubes.extract(
        cast("wp.array3d[wp.float32]", field_wp), 0.0
    )
    assert faces_warp.size > 0
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp)
    assert faces_wp.size == 0
    assert vertices_wp.size == 3
    assert np.array_equal(vertices_wp.numpy(), vertices_warp.numpy())
    lewiner_vertices_wp, lewiner_faces_wp = od.levelset.marching_cubes(field_wp, method="lewiner")
    assert lewiner_vertices_wp.size == 0
    assert lewiner_faces_wp.size == 0


def test_marching_cubes_edge_margin_removes_degenerate_triangles(device: str) -> None:
    """
    Not a library comparison: ``edge_margin`` keeps vertices off nodes without touching topology.

    A sphere SDF quantized to sixteenths puts hundreds of lattice nodes exactly on ``iso``, where
    every incident edge's vertex lands on the node and the triangles around it have zero area
    (asserted, so the arm is not vacuous). A margin removes every degenerate triangle, leaves the
    face buffer unchanged -- it moves vertices, it does not re-triangulate -- and moves no vertex
    more than ``edge_margin`` lattice spacings.
    """
    axis_np = np.linspace(-1.0, 1.0, 33)
    x_np, y_np, z_np = np.meshgrid(axis_np, axis_np, axis_np, indexing="ij")
    sdf_np = np.sqrt(x_np**2 + y_np**2 + z_np**2) - 0.7
    field_wp = odt.as_array3d(
        wp.array(
            (np.round(sdf_np * 16.0) / 16.0).astype(np.float32), dtype=wp.float32, device=device
        ),
        wp.float32,
    )
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp)
    margin_vertices_wp, margin_faces_wp = od.levelset.marching_cubes(field_wp, edge_margin=1e-3)

    assert not np.all(od.triangles.face_nondegenerate_mask(vertices_wp, faces_wp).numpy())
    assert np.all(od.triangles.face_nondegenerate_mask(margin_vertices_wp, margin_faces_wp).numpy())
    assert np.array_equal(margin_faces_wp.numpy(), faces_wp.numpy())
    # Index space: the lattice spacing is one, and a coordinate up to 32 rounds to a float32 ulp
    # of 32 on each side of the difference.
    slack = 2.0 * float(np.spacing(np.float32(32.0)))
    assert np.abs(margin_vertices_wp.numpy() - vertices_wp.numpy()).max() <= 1e-3 + slack


def test_marching_cubes_of_a_field_that_never_crosses_is_empty(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a library comparison: a field that never crosses is empty, in both counting forms."""
    field_wp = wp.array(np.full((8, 8, 8), 1.0, dtype=np.float32), dtype=wp.float32, device=device)
    for active_from in (1 << 62, 0):
        monkeypatch.setattr(od.levelset, "_MARCHING_CUBES_ACTIVE_FROM", active_from)
        vertices_wp, faces_wp = od.levelset.marching_cubes(odt.as_array3d(field_wp, wp.float32))
        assert vertices_wp.size == 0
        assert faces_wp.size == 0


def test_marching_cubes_refuses_what_int32_cannot_index(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the ``int32`` guards, at a lowered limit no real field reaches.

    A field of ``2**31`` nodes or a surface of ``2**31 / 3`` triangles does not fit a test, so the
    limit is lowered to fall between a noise field's node count (1 000) and three times its
    triangle count: the node guard must let it through and the face guard stop it, and a limit
    under the node count must stop it before any launch.
    """
    rng = np.random.default_rng(3)
    field_wp = odt.as_array3d(
        wp.array(
            rng.standard_normal((10, 10, 10)).astype(np.float32), dtype=wp.float32, device=device
        ),
        wp.float32,
    )
    _vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp)
    assert faces_wp.size > 2000, "the face guard has a surface to stop"
    monkeypatch.setattr(od.levelset, "_INT32_MAX", 2000)
    with pytest.raises(ValueError, match="int32 indices"):
        od.levelset.marching_cubes(field_wp)
    monkeypatch.setattr(od.levelset, "_INT32_MAX", 999)
    with pytest.raises(ValueError, match="int32 limit"):
        od.levelset.marching_cubes(field_wp)


@pytest.mark.parametrize(("above", "below", "n_components"), [(2.0, -1.0, 1), (1.0, -2.0, 2)])
def test_marching_cubes_lewiner_resolves_an_ambiguous_face_by_the_field(
    device: str, above: float, below: float, n_components: int
) -> None:
    """
    Not a library comparison: no reference among the nine extracts Lewiner's MC33 from a lattice.

    (``resample_uniform(method="meshlab")`` is this extraction of MeshLab's field and is Class A
    against pymeshlab end to end, ambiguous cells included.) One cell, two diagonal corners of its
    ``z = 0`` face above the level and every other corner below: the corners' signs alone cannot
    say whether the two pieces join across the face. The bilinear field there decides -- joined
    (one piece, four triangles) when the corners above outweigh those below, ``above**2 >
    below**2``, apart otherwise -- where the classic table gives two pieces whatever the values.
    """
    field_np = np.full((2, 2, 2), -1.0, dtype=np.float32)
    field_np[0, 0, 0] = field_np[1, 1, 0] = above
    field_np[1, 0, 0] = field_np[0, 1, 0] = below
    field_wp = wp.array(field_np, dtype=wp.float32, device=device)

    cases: tuple[tuple[Literal["classic", "lewiner"], int], ...] = (
        ("lewiner", n_components),
        ("classic", 2),
    )
    for method, expected in cases:
        _vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp, method=method)
        labels_np = od.adjacency.face_connected_component_labels(faces_wp).numpy()
        assert np.unique(labels_np).shape[0] == expected


def test_marching_cubes_lewiner_matches_classic_where_nothing_is_ambiguous(device: str) -> None:
    """
    Ordito against ordito: on a sphere SDF the two triangulations cross the same edges.

    No cell of a smooth convex field is ambiguous, so ``method="lewiner"`` places a vertex on
    exactly the edges the classic extraction does (in ``float64`` where the classic one forms them
    in ``float32``), with as many triangles, and adds no cell vertex. A ``float64`` field gives the
    ``float32`` one's buffers bit for bit, the extraction widening every value before using it.
    """
    field_np = _sphere_field(33, 0.7)
    field_wp = wp.array(field_np, dtype=wp.float32, device=device)
    classic_vertices_wp, classic_faces_wp = od.levelset.marching_cubes(field_wp)
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp, method="lewiner")

    assert faces_wp.size == classic_faces_wp.size
    assert od.equality.points_allclose(vertices_wp, classic_vertices_wp)
    assert od.validation.is_watertight(vertices_wp, faces_wp)

    wide_wp = wp.array(
        field_np.astype(np.float32).astype(np.float64), dtype=wp.float64, device=device
    )
    wide_vertices_wp, wide_faces_wp = od.levelset.marching_cubes(wide_wp, method="lewiner")
    assert np.array_equal(wide_vertices_wp.numpy(), vertices_wp.numpy())
    assert np.array_equal(wide_faces_wp.numpy(), faces_wp.numpy())


def test_marching_cubes_float64_field_interpolates_in_float64(device: str) -> None:
    """
    Not a library comparison: no reference marches a ``float64`` field with Warp's tables.

    The oracle is NumPy: one vertex per crossing edge, in Warp's order (row-major by the edge's
    lower node, then by axis), at the ``float64`` crossing of the edge's two node positions,
    rounded to ``float32``. The faces equal the ``float32`` extraction's of the same field rounded,
    which has the same sides of ``iso`` at every node (asserted), so ``float64`` changes only
    where a vertex sits on its edge. The bound is half a ``float32`` ulp at the coordinates' scale
    of 1, 6e-8. Measured: 3.0e-8 worst (CPU bit-equal to the rounded oracle, CUDA on 97 % of the
    vertices, its fused multiply-adds rounding the rest once less), where the ``float32``
    extraction of the same field, interpolated in ``float32`` on ``float32`` corners, is 1.9e-7
    off and fails it.
    """
    rng = np.random.default_rng(11)
    shape = (17, 15, 13)
    lower_np = np.array([-1.1, -0.9, -1.05])
    upper_np = np.array([1.05, 1.2, 0.95])
    axes_np = [np.linspace(lower_np[a], upper_np[a], shape[a]) for a in range(3)]
    x_np, y_np, z_np = np.meshgrid(*axes_np, indexing="ij")
    field_np = np.sqrt(x_np**2 + y_np**2 + z_np**2) - 0.7 + 1e-3 * rng.standard_normal(shape)
    iso = 0.0123456789
    bounds = (wp.vec3d(*lower_np.tolist()), wp.vec3d(*upper_np.tolist()))

    vertices_wp, faces_wp = od.levelset.marching_cubes(
        wp.array(field_np, dtype=wp.float64, device=device), iso, bounds=bounds
    )
    narrow_vertices_wp, narrow_faces_wp = od.levelset.marching_cubes(
        wp.array(field_np, dtype=wp.float32, device=device), iso, bounds=bounds
    )

    above_np = field_np >= iso
    assert np.array_equal(above_np, field_np.astype(np.float32) >= np.float32(iso))
    step_np = (upper_np - lower_np) / (np.array(shape) - 1)
    expected_np = []
    for node in np.ndindex(*shape):
        for axis in range(3):
            other = list(node)
            other[axis] += 1
            if other[axis] >= shape[axis] or above_np[node] == above_np[tuple(other)]:
                continue
            here, there = field_np[node], field_np[tuple(other)]
            t = (iso - here) / (there - here)
            here_pos = lower_np + np.array(node) * step_np
            there_pos = lower_np + np.array(other) * step_np
            expected_np.append(here_pos + t * (there_pos - here_pos))
    expected_np = np.array(expected_np)

    assert expected_np.shape[0] > 400
    assert np.allclose(vertices_wp.numpy(), expected_np, rtol=0.0, atol=6e-8)
    assert not np.allclose(narrow_vertices_wp.numpy(), expected_np, rtol=0.0, atol=6e-8)
    assert np.array_equal(faces_wp.numpy(), narrow_faces_wp.numpy())


def _openvdb_mesh_ml(field_np: np.ndarray, iso: float) -> tuple[np.ndarray, np.ndarray, int]:
    """
    MeshLib's ``gridToMesh`` (OpenVDB's ``volumeToMesh``) of a dense field, in index space.

    The field is loaded as a dense grid whose voxel ``(i, j, k)`` is ``field_np[i, j, k]`` and
    tagged a level set, which is what gives OpenVDB's quads the outward winding of a field negative
    inside (an untagged grid inverts them). Returns the vertices, the ``(n, 3)`` faces and the
    count of faces MeshLib's mesh builder kept.
    """
    # The stub names the parameter ``3DvoxelsArray``, not an identifier, so no call matches it.
    volume_ml = mn.simpleVolumeFrom3Darray(np.ascontiguousarray(field_np, dtype=np.float32))  # pyright: ignore[reportCallIssue]
    grid_ml = mm.simpleVolumeToDenseGrid(volume_ml, background=float(field_np.max()))
    mm.setLevelSetType(grid_ml)
    settings_ml = mm.GridToMeshSettings()
    settings_ml.voxelSize = mm.Vector3f(1.0, 1.0, 1.0)
    settings_ml.isoValue = iso
    mesh_ml = mm.gridToMesh(grid_ml, settings_ml)
    return (
        np.asarray(mn.getNumpyVerts(mesh_ml), dtype=np.float32),
        np.asarray(mn.getNumpyFaces(mesh_ml.topology), dtype=np.int32),
        mesh_ml.topology.numValidFaces(),
    )


def _torus_field(resolution: int) -> np.ndarray:
    """Sample a torus's signed distance (radii 0.6 and 0.25) on a ``[-1, 1]`` lattice."""
    axis_np = np.linspace(-1.0, 1.0, resolution)
    x_np, y_np, z_np = np.meshgrid(axis_np, axis_np, axis_np, indexing="ij")
    radial_np = np.sqrt(x_np**2 + y_np**2) - 0.6
    return (np.sqrt(radial_np**2 + z_np**2) - 0.25).astype(np.float32)


def _noise_field(seed: int, shape: tuple[int, int, int]) -> np.ndarray:
    """Draw a ``float32`` white-noise lattice with its outer layer at 5, keeping levels inside."""
    field_np = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    field_np[[0, -1]] = 5.0
    field_np[:, [0, -1]] = 5.0
    field_np[:, :, [0, -1]] = 5.0
    return field_np


@pytest.mark.parity("marching_cubes_openvdb", "meshlib")
@pytest.mark.parametrize(
    ("field_name", "iso"), [("torus", 0.0), ("torus", 0.07), ("noise", 0.0), ("noise", 0.3)]
)
def test_marching_cubes_openvdb_matches_meshlib(device: str, field_name: str, iso: float) -> None:
    """
    Class A: ``method="openvdb"`` is OpenVDB's ``volumeToMesh``, bit for bit up to numbering.

    MeshLib's ``gridToMesh`` runs OpenVDB 12's dual marching cubes at adaptivity 0 on the same
    dense field; ``od.equality.meshes_allclose`` at zero tolerance finds the same vertex positions
    exactly and the same faces, winding included, on both devices (ordito numbers cells
    row-major, OpenVDB in its tree's order). The torus is a smooth closed level; white
    noise makes cells of every sign pattern, several vertices in a cell (asserted: more vertices
    than crossed cells) and the ambiguous faces whose sign correction couples neighbouring cells.
    MeshLib keeps every face (its builder drops one it cannot add; none here).

    **Mutation probe, measured:** without the ambiguous-face correction the noise field at
    ``iso = 0.3`` loses 92 of 12 126 vertices; the quads wound the other way change every face.
    """
    if field_name == "torus":
        field_np = _torus_field(48)
    else:
        field_np = _noise_field(3, (20, 22, 24))
    vertices_ml, faces_ml, kept_ml = _openvdb_mesh_ml(field_np, iso)
    assert faces_ml.shape[0] > 1000  # non-vacuity
    assert kept_ml == faces_ml.shape[0]

    field_wp = wp.array(field_np, dtype=wp.float32, device=device)
    vertices_wp, faces_wp = od.levelset.marching_cubes(field_wp, iso, method="openvdb")
    vertices_ml_wp, faces_ml_wp = numpy_to_warp(vertices_ml, faces_ml, device)
    assert od.equality.meshes_allclose(
        vertices_wp, faces_wp, vertices_ml_wp, faces_ml_wp, rtol=0.0, atol=0.0
    )
    if field_name == "noise":
        crossed = (field_np[:-1, :-1, :-1] < iso).astype(np.int32)
        for di, dj, dk in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]:
            crossed += field_np[di : di - 1 or None, dj : dj - 1 or None, dk : dk - 1 or None] < iso
        crossed += field_np[1:, 1:, 1:] < iso
        n_crossed = int(((crossed > 0) & (crossed < 8)).sum())
        assert vertices_ml.shape[0] > n_crossed


def test_marching_cubes_openvdb_places_vertices_in_bounds_and_takes_float64(device: str) -> None:
    """
    Ordito against ordito: ``bounds`` maps the index-space surface; a ``float64`` field equals it.

    MeshLib only takes ``float32`` grids, so this pins the two parts the comparison above cannot:
    with ``bounds`` every vertex is ``lower + p * spacing`` of the index-space vertex ``p`` (the
    faces unchanged), and a ``float64`` field holding the same values extracts the same surface
    bit for bit at a level both precisions hold exactly (the crossings are ``float64`` either way;
    ``iso`` is rounded to the field's precision first, so a level like 0.1 moves vertices by an
    ulp, measured 1.9e-6 at index scale).
    """
    field_np = _torus_field(40)
    field_wp = wp.array(field_np, dtype=wp.float32, device=device)
    index_vertices_wp, index_faces_wp = od.levelset.marching_cubes(
        field_wp, 0.125, method="openvdb"
    )
    assert index_faces_wp.size > 1000

    lower_np = np.array([-1.5, 0.25, 2.0], dtype=np.float32)
    spacing_np = np.array([0.5, 0.25, 0.125], dtype=np.float32)
    upper_np = lower_np + spacing_np * np.float32(39.0)
    bounds = (wp.vec3(*lower_np.tolist()), wp.vec3(*upper_np.tolist()))
    placed_vertices_wp, placed_faces_wp = od.levelset.marching_cubes(
        field_wp, 0.125, bounds=bounds, method="openvdb"
    )
    assert np.array_equal(placed_faces_wp.numpy(), index_faces_wp.numpy())
    assert np.allclose(
        placed_vertices_wp.numpy(),
        lower_np + index_vertices_wp.numpy() * spacing_np,
        rtol=ALLCLOSE_RTOL,
        atol=ALLCLOSE_ATOL,
    )

    wide_vertices_wp, wide_faces_wp = od.levelset.marching_cubes(
        wp.array(field_np.astype(np.float64), dtype=wp.float64, device=device),
        0.125,
        method="openvdb",
    )
    assert np.array_equal(wide_vertices_wp.numpy(), index_vertices_wp.numpy())
    assert np.array_equal(wide_faces_wp.numpy(), index_faces_wp.numpy())


@pytest.mark.parametrize(
    ("shape", "dtype", "options", "error", "match"),
    [
        pytest.param(
            (9, 9, 9),
            np.float32,
            {"method": "flying_edges"},
            ValueError,
            "'lewiner' or 'openvdb'",
            id="unknown-method",
        ),
        pytest.param(
            (9, 9, 9),
            np.float32,
            {"edge_margin": 0.1, "method": "lewiner"},
            ValueError,
            "no edge_margin",
            id="lewiner-edge-margin",
        ),
        pytest.param(
            (9, 9, 9),
            np.float32,
            {"edge_margin": 0.1, "method": "openvdb"},
            ValueError,
            "no edge_margin",
            id="openvdb-edge-margin",
        ),
        pytest.param(
            (9, 9, 9), np.float32, {"edge_margin": -0.1}, ValueError, "edge_margin", id="margin-neg"
        ),
        pytest.param(
            (9, 9, 9), np.float32, {"edge_margin": 0.5}, ValueError, "edge_margin", id="margin-half"
        ),
        pytest.param((9, 9, 9), np.int32, {}, TypeError, "float32 or float64", id="classic-int32"),
        pytest.param(
            (9, 9, 9),
            np.int32,
            {"method": "lewiner"},
            TypeError,
            "float32 or float64",
            id="lewiner-int32",
        ),
        pytest.param(
            (9, 9, 9),
            np.int32,
            {"method": "openvdb"},
            TypeError,
            "float32 or float64",
            id="openvdb-int32",
        ),
        pytest.param(
            (1, 9, 9), np.float32, {"method": "openvdb"}, ValueError, "at least 2", id="openvdb-1w"
        ),
        pytest.param((1, 9, 9), np.float32, {}, ValueError, "at least 2 wide", id="one-wide"),
        pytest.param(
            (1, 9, 9),
            np.float32,
            {"method": "lewiner"},
            ValueError,
            "at least 2 wide",
            id="lewiner-one-wide",
        ),
    ],
)
def test_marching_cubes_rejects_invalid_arguments(
    device: str,
    shape: tuple[int, int, int],
    dtype: type[np.generic],
    options: dict[str, object],
    error: type[Exception],
    match: str | None,
) -> None:
    """
    Not a library comparison: the method menu, what each method takes, and the lattice's extent.

    ``edge_margin`` must lie in ``[0, 0.5)``; both methods take a ``float32`` or ``float64``
    field; a lattice must be at least two nodes wide on every axis.
    """
    field_np = np.zeros(shape) if shape[0] < 2 else _sphere_field(shape[0], 0.7)
    field_wp = wp.array(field_np.astype(dtype), dtype=wp.dtype_from_numpy(dtype), device=device)
    with pytest.raises(error, match=match):
        od.levelset.marching_cubes(field_wp, **options)  # pyright: ignore[reportArgumentType]


def _signed_distance_to(
    mesh_wp: tuple[wp.array[wp.vec3], wp.array[wp.int32]], points_np: np.ndarray
) -> np.ndarray:
    """Signed distance from every row of ``points_np`` to the mesh, by winding sign."""
    vertices_wp, faces_wp = mesh_wp
    points_wp = points_to_warp(points_np, vertices_wp.device)
    return od.proximity.signed_distance_on_mesh(
        vertices_wp, faces_wp, points_wp, sign_mode="winding"
    ).numpy()


@pytest.mark.parametrize("distance", [0.2, -0.2])
@pytest.mark.parity("offset_mesh", "meshlib")
def test_offset_mesh_lands_at_the_distance_and_matches_meshlib(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], distance: float
) -> None:
    """
    The defining property, then Class C against MeshLib's ``offsetMesh`` at a matched voxel size.

    Not a library comparison, first: every output vertex is at signed distance ``distance``. This
    is the check that actually constrains the function, and it is stronger than any comparison
    against another implementation -- an offset surface *is* a level set of the distance field, so
    measuring the field at the output is measuring the answer. It is measured with
    ``signed_distance_on_mesh``, which is not the code under test's own field sampler applied twice:
    the offset marches a **lattice** and this queries the **vertices** it produced. The tolerance is
    the lattice's: a marching-cubes vertex is linearly interpolated inside a cell, so it lands
    within a fraction of ``_VOXEL`` of the true level set rather than within a whole cell. On
    ``sphere_irregular`` the median vertex is on the level set to under 1e-5; the worst are where
    the offset surface creases (over concave bumps outward, at the medial axis inward), which no
    linear interpolation in a cell follows: 0.0150 / 0.0144 at a 0.05 spacing (MeshLib's own
    offset of the same mesh: 0.0211 / 0.0345). So the median is held to 0.01 of a cell, which an
    offset 10 % off (0.02) fails by 40x, and the maximum to half a cell. The sign of the volume
    change is asserted too, which no distance check would catch: an outward offset must enclose
    more and an inward one less.

    Class C against MeshLib: no correspondence exists between the two triangulations -- both march
    their own field on their own lattice -- so the comparison is the symmetric surface distance,
    plus the vertex counts as a check on the resolution actually used: measured 0.02 % / 0.34 %
    apart, held to 1 % (2.9x the worse); a lattice one cell off in size moves the count by ~6 %.
    ``OffsetParameters.voxelSize`` is set explicitly rather than left at its default, which is the
    parameter that would otherwise decide the comparison. The *mean* carries the claim, not the
    maximum: both extractions err most at the offset's creases (MeshLib by up to 0.035), so a
    maximum cannot separate a right offset from a wrong one there.

    **Mutation probe**: the bug class is an offset applied at the wrong *distance*, so the probe
    re-runs MeshLib at a wrong one. Measured mean distance 0.00076 / 0.00115 at ``distance =
    +-0.2`` (identical on both devices); MeshLib 5 % out gives 0.0100 / 0.0099 and 10 % out
    0.0201 / 0.0200. The bound is ``0.07 * _VOXEL`` (0.0035): 3.0x the worse agreement, and 2.9x
    under the 5 % error. The worst point is held to one cell (measured 0.0140 / 0.0198).
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    offset_vertices_wp, offset_faces_wp = od.levelset.offset_mesh(
        vertices_wp, faces_wp, distance, _VOXEL
    )
    assert offset_faces_wp.size > 0

    signed_np = _signed_distance_to((vertices_wp, faces_wp), offset_vertices_wp.numpy())
    deviation_np = np.abs(signed_np - distance)
    assert np.median(deviation_np) < 0.01 * _VOXEL
    assert deviation_np.max() < 0.5 * _VOXEL

    volume_before = float(od.measures.volume(vertices_wp, faces_wp))
    volume_after = float(od.measures.volume(offset_vertices_wp, offset_faces_wp))
    assert (volume_after > volume_before) is (distance > 0.0)
    assert od.validation.is_watertight(offset_vertices_wp, offset_faces_wp)

    parameters_ml = mm.OffsetParameters()
    parameters_ml.voxelSize = _VOXEL
    offset_ml = meshlib_to_trimesh(
        mm.offsetMesh(mm.MeshPart(trimesh_to_meshlib(mesh_tm)), distance, parameters_ml)
    )
    assert offset_ml.faces.shape[0] > 0  # non-vacuity: the reference produced a surface

    count_wp = offset_vertices_wp.size
    count_ml = offset_ml.vertices.shape[0]
    assert abs(count_wp - count_ml) < 0.01 * count_ml

    mean, worst = symmetric_surface_distance(
        warp_to_trimesh(offset_vertices_wp, offset_faces_wp), offset_ml
    )
    assert mean < 0.07 * _VOXEL
    assert worst < _VOXEL


@pytest.mark.parity("offset_mesh", "pymeshlab")
def test_offset_mesh_matches_pymeshlab(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class C: MeshLab's uniform resampler at a matched cell size and the same absolute offset.

    ``generate_resampled_uniform_mesh`` is MeshLab's offset, and its two length parameters are the
    trap: both take a wrapper type, and its ``offset`` as a ``PercentageValue`` runs from *full
    erosion* at 0 % to full dilation at 100 %, so its own 50 % default is the **zero** offset.
    ``PureValue`` is therefore mandatory here, and it is the same number ordito gets.

    Compared on the surfaces and on the same distance invariant the test above applies to ordito:
    MeshLab's own output sits at mean signed distance **+0.1999** with a spread of 0.0002 from the
    input, so the two implementations are measuring the same quantity rather than two things that
    happen to look alike.

    The *mean* symmetric surface distance carries the claim, as in the MeshLib pairing, and not a
    two-sided Hausdorff: that maximum sits on the offset's creases, measured **0.0108** at the right
    offset against 0.0194 / 0.0213 at 5 % out either way, so no bound on it separates a right
    offset from a wrong one with any margin (the 0.25-cell bar it used to carry had 1.16x
    headroom). **Mutation probe**, re-running pymeshlab at a wrong offset: the mean is
    **0.000348** at 0.2, the same on both devices, against 0.0100 at 0.19 / 0.21 (5 % out) and
    0.0200 at 0.18 / 0.22. The bound is ``0.025 * _VOXEL`` (0.00125): 3.6x the agreement and 8x
    under the 5 % error. The worst point is held to one cell (measured 0.0156).
    """
    distance = 0.2
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    offset_vertices_wp, offset_faces_wp = od.levelset.offset_mesh(
        vertices_wp, faces_wp, distance, _VOXEL
    )

    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.generate_resampled_uniform_mesh(
        cellsize=ml.PureValue(_VOXEL), offset=ml.PureValue(distance), mergeclosevert=True
    )
    mesh_pml = meshset_pml.current_mesh()
    offset_pml = tm.Trimesh(mesh_pml.vertex_matrix(), mesh_pml.face_matrix(), process=False)
    assert offset_pml.faces.shape[0] > 0

    signed_pml = _signed_distance_to((vertices_wp, faces_wp), np.asarray(offset_pml.vertices))
    assert np.abs(signed_pml.mean() - distance) < 0.1 * _VOXEL  # same quantity, not just a shape

    mean, worst = symmetric_surface_distance(
        warp_to_trimesh(offset_vertices_wp, offset_faces_wp), offset_pml
    )
    assert mean < 0.025 * _VOXEL
    assert worst < _VOXEL


@pytest.mark.parity("offset_mesh_meshlab", "pymeshlab")
@pytest.mark.parametrize("distance", [0.2, -0.2])
def test_offset_mesh_meshlab_method_matches_pymeshlab(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], distance: float
) -> None:
    """
    Class A: ``method="meshlab"`` is MeshLab's offset, mesh for mesh, in both directions.

    MeshLab offsets through its uniform resampler, ``generate_resampled_uniform_mesh`` with an
    absolute ``offset`` (a ``PureValue``: a percentage runs from full erosion at 0 % to full
    dilation, its 50 % default the zero offset), at its default ``mergeclosevert=False``. That is
    [`resample_uniform`][ordito.reconstruction.resample_uniform]'s ``method="meshlab"``, which this
    method is; compared with ``meshes_allclose``. ``mergeclosevert=True`` merges about 1.2 % of
    the vertices afterwards (35 540 -> 35 112 here) and is not reproduced.
    """
    mesh_tm, mesh_wp = sphere_irregular
    meshset_pml = trimesh_to_pymeshlab(mesh_tm)
    meshset_pml.generate_resampled_uniform_mesh(
        cellsize=ml.PureValue(_VOXEL), offset=ml.PureValue(distance)
    )
    mesh_pml = meshset_pml.current_mesh()
    assert mesh_pml.face_number() > 1000  # non-vacuity

    offset_vertices_wp, offset_faces_wp = od.levelset.offset_mesh(
        mesh_wp.points, mesh_wp.indices, distance, _VOXEL, method="meshlab"
    )
    reference_vertices_wp, reference_faces_wp = numpy_to_warp(
        mesh_pml.vertex_matrix(), mesh_pml.face_matrix(), mesh_wp.device
    )
    assert offset_vertices_wp.size == mesh_pml.vertex_number()
    assert offset_faces_wp.size == 3 * mesh_pml.face_number()
    assert od.equality.meshes_allclose(
        offset_vertices_wp, offset_faces_wp, reference_vertices_wp, reference_faces_wp
    )


@pytest.mark.parity("offset_mesh_meshlib", "meshlib")
@pytest.mark.parametrize(("distance", "bound"), [(0.2, 0.5), (-0.2, 0.3)])
def test_offset_mesh_meshlib_method_matches_meshlib(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], distance: float, bound: float
) -> None:
    """
    Class C (a vertex-set agreement): ``method="meshlib"`` extracts as MeshLib, a nearer field.

    MeshLib's ``offsetMesh`` samples OpenVDB's narrow-band level set on the index lattice of
    ``voxelSize`` and extracts it with OpenVDB's dual marching cubes. ``method="meshlib"``
    extracts the same level on the same lattice with the same extraction, bit for bit on a shared
    field (``test_marching_cubes_openvdb_matches_meshlib``), but of the exact signed distance:
    OpenVDB's band distances are not exact (a voxel takes the nearest of the triangles its
    neighbours recorded, about a fifth of the band off by up to 0.4 voxel), and no port of that
    approximation exists, so a vertex whose cell's corners all match lands on MeshLib's to
    rounding and one near a differing corner does not. Asserted on both sides' nearest-vertex
    distances: the fraction under 1e-5 (measured 0.72 / 0.47 at ``+-0.2``, both devices; the
    bound 0.5 / 0.3), the vertex counts within 0.5 % (0.16 % / 0.11 %), and the mean under
    ``0.03 * _VOXEL`` (4.8e-4 / 9.6e-4).

    **Bug class excluded:** a lattice anchored or scaled differently, an extraction
    other than OpenVDB's, and an offset at the wrong distance. **Mutation probes, measured:** the
    default method on the same call shares no vertex within 1e-5 (fraction 0.000, mean 2.0e-2);
    MeshLib at 5 % off the distance either way also 0.000, mean 1.3e-2 to 1.4e-2.
    """
    mesh_tm, mesh_wp = sphere_irregular
    parameters_ml = mm.OffsetParameters()
    parameters_ml.voxelSize = _VOXEL
    offset_ml = mm.offsetMesh(mm.MeshPart(trimesh_to_meshlib(mesh_tm)), distance, parameters_ml)
    vertices_ml = np.asarray(mn.getNumpyVerts(offset_ml), dtype=np.float64)
    assert offset_ml.topology.numValidFaces() > 1000  # non-vacuity

    offset_vertices_wp, offset_faces_wp = od.levelset.offset_mesh(
        mesh_wp.points, mesh_wp.indices, distance, _VOXEL, method="meshlib"
    )
    vertices_np = np.asarray(offset_vertices_wp.numpy(), dtype=np.float64)
    assert od.validation.is_watertight(offset_vertices_wp, offset_faces_wp)
    assert abs(vertices_np.shape[0] - vertices_ml.shape[0]) < 0.005 * vertices_ml.shape[0]
    gaps = np.concatenate(
        [cKDTree(vertices_ml).query(vertices_np)[0], cKDTree(vertices_np).query(vertices_ml)[0]]
    )
    assert (gaps < 1e-5).mean() > bound
    assert gaps.mean() < 0.03 * _VOXEL


def test_offset_mesh_resolves_what_survives_a_large_inward_offset(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the automatic ``voxel_size``'s resolution **floor**, and its absence.

    Tying the spacing to the offset distance alone -- the obvious rule, and the first one written
    -- resolves the band the level set sits in and not what is left of the object. An inward offset
    of 0.9 of the mesh's inradius leaves a thin region around its deepest points, which at a spacing
    of a third of the distance is thinner than a cell: the call returned **empty** for a level set
    that plainly exists. A floor of 64 samples across the mesh fixes it, and this is the case that
    would fail without it. The inradius (1.007 on ``sphere_irregular``) is the deepest lattice node
    of igl's signed distance; the survivors sit at the offset distance (median -0.906).

    The genuinely empty case is asserted beside it, since the two must stay distinguishable: at
    1.5 inradii there is no point at that distance inside the mesh and an empty answer is correct.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    axes = [np.linspace(vertices_np[:, i].min(), vertices_np[:, i].max(), 48) for i in range(3)]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inradius = -float(
        np.asarray(
            igl.signed_distance(lattice, *mesh_igl(mesh_tm), igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[
                0
            ]
        ).min()
    )
    assert inradius > 0.5

    survivor_vertices_wp, survivor_faces_wp = od.levelset.offset_mesh(
        vertices_wp, faces_wp, -0.9 * inradius
    )
    assert survivor_faces_wp.size > 0
    survivors_np = survivor_vertices_wp.numpy().astype(np.float64)
    depth = np.asarray(
        igl.signed_distance(
            survivors_np, *mesh_igl(mesh_tm), igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )[0]
    )
    assert abs(float(np.median(depth)) + 0.9 * inradius) < 0.02 * inradius  # not a stray cell

    _empty_vertices_wp, empty_faces_wp = od.levelset.offset_mesh(
        vertices_wp, faces_wp, -1.5 * inradius
    )
    assert empty_faces_wp.size == 0


def test_offset_mesh_keeps_its_vertices_off_the_lattice_nodes(device: str) -> None:
    """
    Not a library comparison: an offset level on lattice nodes gives no degenerate triangles.

    A unit box grown by 0.1 on a 0.02 lattice puts whole planes of nodes on the offset level (the
    lattice starts a whole number of cells below the box), where an unmargined extraction lands
    vertices on nodes and leaves zero-area slivers -- asserted on the same lattice with
    ``edge_margin=0``, so the arm is not vacuous. ``offset_mesh`` keeps the margin: no face is
    degenerate, the surface stays watertight, and the triangulation is the unmargined one, the
    margin only moving vertices.
    """
    vertices_wp, faces_wp = od.creation.box(device=device)
    distance, spacing = 0.1, 0.02
    offset_vertices_wp, offset_faces_wp = od.levelset.offset_mesh(
        vertices_wp, faces_wp, distance, spacing
    )
    shape, bounds = od.proximity.signed_distance_lattice(
        vertices_wp,
        spacing,
        bounds=od.bounds.aabb(vertices_wp),
        pad=2 + math.ceil(distance / spacing),
    )
    bare_vertices_wp, bare_faces_wp = od.levelset.signed_distance_level_set(
        vertices_wp, faces_wp, distance, shape, bounds=bounds
    )

    def areas_np(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]) -> np.ndarray:
        corners_np = vertices.numpy()[faces.numpy().reshape(-1, 3)]
        edges_np = np.cross(
            corners_np[:, 1] - corners_np[:, 0], corners_np[:, 2] - corners_np[:, 0]
        )
        return 0.5 * np.linalg.norm(edges_np, axis=1)

    assert (areas_np(bare_vertices_wp, bare_faces_wp) < 1e-10).sum() > 100
    assert areas_np(offset_vertices_wp, offset_faces_wp).min() > 1e-10
    assert od.triangles.face_nondegenerate_mask(offset_vertices_wp, offset_faces_wp).numpy().all()
    assert od.validation.is_watertight(offset_vertices_wp, offset_faces_wp)
    assert np.array_equal(offset_faces_wp.numpy(), bare_faces_wp.numpy())


def test_offset_mesh_guards(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Not a library comparison: the documented value guards, the method menu, its bounds."""
    _mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    with pytest.raises(ValueError, match="non-zero"):
        od.levelset.offset_mesh(vertices_wp, faces_wp, 0.0)
    with pytest.raises(ValueError, match="voxel_size must be positive"):
        od.levelset.offset_mesh(vertices_wp, faces_wp, 0.1, -1.0)
    with pytest.raises(ValueError, match="at least one face"):
        od.levelset.offset_mesh(vertices_wp, warp_empty(0, wp.int32, mesh_wp.device), 0.1)
    with pytest.raises(ValueError, match="'padded', 'meshlib' or 'meshlab'"):
        od.levelset.offset_mesh(vertices_wp, faces_wp, 0.1, method="openvdb")  # pyright: ignore[reportArgumentType]
    # An inward offset of a box of zero extent leaves no spacing to derive (an outward one has its
    # padding); a spacing too fine for int32 lattice indices is refused before allocating.
    with pytest.raises(ValueError, match="zero extent"):
        od.levelset.offset_mesh(
            wp.zeros(3, dtype=wp.vec3, device=mesh_wp.device),
            wp.array([0, 1, 2], dtype=wp.int32, device=mesh_wp.device),
            -0.1,
        )
    with pytest.raises(ValueError, match="more nodes than int32 indices address"):
        od.levelset.offset_mesh(vertices_wp, faces_wp, 0.1, 1e-5, method="meshlib")
    box = od.bounds.aabb(vertices_wp)
    for method in ("meshlib", "meshlab"):
        with pytest.raises(ValueError, match="takes no bounds"):
            od.levelset.offset_mesh(vertices_wp, faces_wp, 0.1, bounds=box, method=method)


@pytest.mark.parametrize("iso", [0.0, 0.05, -0.05])
def test_signed_distance_level_set_is_the_dense_field_on_an_anisotropic_lattice(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch, iso: float
) -> None:
    """
    Ordito against ordito: both extractions equal ``marching_cubes`` of the sampled field.

    The dense path is checked against composing the public parts by hand (sample the lattice with
    ``grid_points``, sign it with ``signed_distance_on_mesh``, march it), bit for bit, and the
    sparse path -- forced by lowering its node gate and closing the winding lattice's -- against the
    dense one, on a lattice whose spacing differs
    per axis, the shape ``reconstruction.resample_uniform`` builds. The two meshes are compared up
    to vertex numbering, face order and starting corner
    ([`meshes_allclose`][ordito.equality.meshes_allclose]), with their winding.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    shape = (41, 29, 53)
    bounds = (wp.vec3(-1.3, -1.25, -1.35), wp.vec3(1.3, 1.25, 1.35))

    samples_wp = od.voxels.grid_points(shape, bounds=bounds, device=mesh_wp.device)
    field_wp = od.proximity.signed_distance_on_mesh(
        vertices_wp, faces_wp, samples_wp, sign_mode="winding"
    )
    composed_vertices_wp, composed_faces_wp = od.levelset.marching_cubes(
        odt.as_array3d(field_wp.reshape(shape), wp.float32), iso, bounds=bounds
    )
    dense_vertices_wp, dense_faces_wp = od.levelset.signed_distance_level_set(
        vertices_wp, faces_wp, iso, shape, bounds=bounds
    )
    assert np.array_equal(dense_vertices_wp.numpy(), composed_vertices_wp.numpy())
    assert np.array_equal(dense_faces_wp.numpy(), composed_faces_wp.numpy())

    monkeypatch.setattr(od.levelset, "_LATTICE_WINDING_BELOW_NODES", 0)
    monkeypatch.setattr(od.levelset, "_SPARSE_LEVEL_SET_FROM_NODES", 0)
    sparse_vertices_wp, sparse_faces_wp = od.levelset.signed_distance_level_set(
        vertices_wp, faces_wp, iso, shape, bounds=bounds
    )
    assert dense_vertices_wp.size > 100, "the level set has a surface to compare"
    assert sparse_vertices_wp.size == dense_vertices_wp.size
    assert od.equality.meshes_allclose(
        sparse_vertices_wp, sparse_faces_wp, dense_vertices_wp, dense_faces_wp, rtol=0.0, atol=1e-5
    )


@pytest.mark.parity(
    "signed_distance_level_set",
    "igl",
    benchmarked=False,
    reason="The group times ordito alone, on the lattice offset_mesh picks; igl.offset_surface "
    "chooses its own lattice from a cell count, so a timed row would price two different grids. "
    "Its timed rows are in the resample_uniform group.",
)
@pytest.mark.parametrize(
    ("iso", "precision"),
    [
        *((iso, "float32") for iso in (0.0, -0.05, 0.05)),
        *((iso, "float64") for iso in (0.0, -0.05, 0.05, 0.1)),
    ],
)
def test_signed_distance_level_set_matches_igl_offset_surface(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh], iso: float, precision: str
) -> None:
    """
    Class A (up to numbering): ``igl.offset_surface``'s mesh, extracted on igl's own lattice.

    ``offset_surface(V, F, iso, s, PSEUDONORMAL)`` is ``voxel_grid(V, iso, s, 1)`` -- ``s`` nodes on
    the longest axis, one node of padding a side, the box grown by ``iso`` -- sampled with the
    pseudonormal signed distance and marched at ``iso``. Handed that lattice's ``side`` and corner
    nodes as ``shape`` and ``bounds``, ``signed_distance_level_set`` samples the same nodes, and the
    two extractions are the same mesh: the same vertex and face counts, each vertex within
    [`meshes_allclose`][ordito.equality.meshes_allclose]'s tolerance of its match, and the same
    oriented faces under that match ([`faces_equal`][ordito.equality.faces_equal]).

    Vertices are matched by the lattice edge each lies on (``_lattice_edge_matching``), not by
    nearest neighbour: marching cubes puts one vertex on each crossed edge, so the edge *is* the
    vertex's identity in both extractions. A nearest-vertex map is not a bijection at ``0.05``,
    where two crossings sit 5e-6 of a cell from one node and so nearer each other than the
    tolerance (6 faces mapped wrongly).

    ``bounds`` are handed at both precisions. As ``wp.vec3`` corners (the lattice rounded to
    ``float32``) the worst vertex over both devices measured 1.9e-05 at ``0``, 8.9e-06 at
    ``-0.05``, 2.6e-05 at ``0.05`` (CUDA; 1.9e-05 CPU), against a tolerance of at least 1.7e-06 +
    1e-5 of the vertex's distance from the origin. ``0.1`` is out of reach there: one vertex lands
    4.8e-05 away, on a lattice edge whose two nodes both lie within 1.8e-4 of the level (a
    near-tangent edge), so the crossing moves about 225 times as far as the ``float32`` field and
    lattice do. As igl's own ``float64`` corners (the ``float64`` band) the worst vertex is
    1.7e-07 to 2.4e-07 at every level, ``0.1`` included, on both devices: the output's rounding to
    ``float32``. That arm also holds the vertices within 1e-6 of igl's, about 4x the measured
    worst.

    Non-vacuity is the surface itself. Mutation probe: ordito's lattice shifted half a cell along
    ``x`` fails the vertex count at every level. A whole node does not: the padded lattice samples
    the same interior nodes and extracts the same mesh at ``0`` and ``-0.05``. Mutation probe of
    the ``float64`` band, measured: no node refined (a reach of 0, so the ``float32`` values on
    ``float64`` nodes) fails the 1e-6 bound at every level (8.6e-06 to 4.9e-05) and the tolerance
    at ``0.1``. A reach of half an edge does not (worst 3.0e-07): it misses only nodes far along
    their edge from the crossing, whose error moves a vertex least.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_igl, faces_igl = mesh_igl(mesh_tm)
    extent = float((vertices_igl.max(axis=0) - vertices_igl.min(axis=0)).max())
    cells = round(extent / 0.06)
    offset_igl = igl.offset_surface(
        vertices_igl, faces_igl, iso, cells, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
    )
    offset_vertices_igl = np.asarray(offset_igl[0])
    offset_faces_igl = np.asarray(offset_igl[1])
    grid_igl = igl.voxel_grid(vertices_igl, iso, cells, 1)
    lattice_igl, side_igl = np.asarray(grid_igl[0]), grid_igl[1]
    shape = cast("tuple[int, int, int]", tuple(int(n) for n in np.asarray(side_igl).ravel()))
    lower_np, upper_np = lattice_igl.min(axis=0).tolist(), lattice_igl.max(axis=0).tolist()
    bounds = (
        (wp.vec3d(*lower_np), wp.vec3d(*upper_np))
        if precision == "float64"
        else (wp.vec3(*lower_np), wp.vec3(*upper_np))
    )

    level_vertices_wp, level_faces_wp = od.levelset.signed_distance_level_set(
        mesh_wp.points, mesh_wp.indices, iso, shape, bounds=bounds
    )

    assert offset_faces_igl.shape[0] > 1000
    level_vertices_np = level_vertices_wp.numpy().astype(np.float64)
    to_igl = _lattice_edge_matching(level_vertices_np, offset_vertices_igl, lattice_igl, shape)
    matched_igl = offset_vertices_igl[to_igl]
    distances = np.linalg.norm(level_vertices_np - matched_igl, axis=1)
    bound = ALLCLOSE_ATOL + ALLCLOSE_RTOL * np.linalg.norm(matched_igl, axis=1)
    assert np.all(distances <= bound)
    if precision == "float64":
        assert distances.max() < 1e-6
    faces_wp = wp.array(to_igl[level_faces_wp.numpy()].astype(np.int32), device=device)
    reference_faces_wp = wp.array(offset_faces_igl.ravel().astype(np.int32), device=device)
    assert od.equality.faces_equal(
        faces_wp, reference_faces_wp, n_vertices=offset_vertices_igl.shape[0]
    )


def _lattice_edge_matching(
    vertices_a: np.ndarray, vertices_b: np.ndarray, lattice: np.ndarray, shape: tuple[int, int, int]
) -> np.ndarray:
    """
    ``(n_vertices,)`` index of the ``vertices_b`` vertex on each ``vertices_a`` vertex's edge.

    A marching-cubes vertex lies on one lattice edge: two of its lattice coordinates are whole and
    the third falls between two nodes. The edge is keyed by its lower node and its axis, the axis
    being the coordinate farthest from a whole number. Asserts both meshes cross the same edges,
    each once, so the result is a bijection.
    """
    origin = lattice.min(axis=0)
    step = (lattice.max(axis=0) - origin) / (np.asarray(shape) - 1)

    def edge_keys(vertices: np.ndarray) -> np.ndarray:
        coordinates = (vertices - origin) / step
        rows = np.arange(coordinates.shape[0])
        axis = np.argmax(np.abs(coordinates - np.round(coordinates)), axis=1)
        node = np.round(coordinates).astype(np.int64)
        node[rows, axis] = np.floor(coordinates[rows, axis]).astype(np.int64)
        return np.column_stack([node, axis])

    keys_a = edge_keys(vertices_a)
    keys_b = edge_keys(vertices_b)
    order_a = np.lexsort(keys_a.T[::-1])
    order_b = np.lexsort(keys_b.T[::-1])
    assert keys_a.shape == keys_b.shape
    assert np.array_equal(keys_a[order_a], keys_b[order_b])
    assert np.unique(keys_a, axis=0).shape[0] == keys_a.shape[0]
    matching = np.empty(keys_a.shape[0], dtype=np.int64)
    matching[order_a] = order_b
    return matching


@pytest.mark.parametrize(
    ("mesh_name", "sparse_expected", "distance", "rotate"),
    [
        # ``cave_cube`` is rotated off the lattice planes its faces would otherwise lie on.
        *(("sphere_irregular_hollow", True, distance, True) for distance in (0.08, -0.04)),
        # The open arms pin only that the gate keeps the dense lattice, which one distance shows.
        *((name, False, 0.08, False) for name in ("boy_surface", "saddle_graded")),
    ],
)
def test_signed_distance_level_set_sparse_extraction_matches_the_dense_lattice(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    sparse_expected: bool,
    distance: float,
    rotate: bool,
) -> None:
    """
    Ordito against ordito: the sparse extraction is the dense lattice's surface, and only it runs.

    ``test_offset_mesh_lands_at_the_distance_and_matches_meshlib`` and the pymeshlab comparison
    carry the oracle on the dense path; this pins the sparse path to it, on the lattice
    ``offset_mesh`` builds but without its ``edge_margin`` (which Warp's sparse extractor lacks,
    so a margin keeps the dense path), by lowering the node gate
    to zero (every fixture here is far below the shipped one) and closing the winding lattice's,
    which would otherwise take every winding-signed lattice this size. On a closed, consistently
    wound input the two must agree vertex for vertex and face for face with the same winding, up
    to the order of the buffers ([`meshes_allclose`][ordito.equality.meshes_allclose]). On an open
    or non-orientable input the gate must keep the dense lattice, whose winding-signed field jumps
    away from the surface: the sparse extraction measured a fifth of a hemisphere's offset faces
    missing there.

    ``cave_cube`` is turned by a generic rotation first. Axis-aligned, its offset level runs
    exactly through lattice nodes, and a node whose distance rounds onto the level lands on
    different sides in the two extractions (they place the same node one rounding apart), which
    picks different, equally valid triangulations there -- a tie, not the defect under test.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    if rotate:
        rotation_np = np.asarray(tm.transformations.rotation_matrix(0.3, [1.0, 2.0, 3.0]))[:3, :3]
        vertices_wp = points_to_warp(np.asarray(mesh_tm.vertices) @ rotation_np.T, mesh_wp.device)
    # A spacing of its own, coarser than the derived one: the open arms run the dense lattice twice.
    voxel_size = float(mesh_tm.scale) / 48.0
    shape, bounds = od.proximity.signed_distance_lattice(
        vertices_wp,
        voxel_size,
        bounds=od.bounds.aabb(vertices_wp),
        pad=2 + max(math.ceil(distance / voxel_size), 0),
    )
    dense_vertices_wp, dense_faces_wp = od.levelset.signed_distance_level_set(
        vertices_wp, faces_wp, distance, shape, bounds=bounds
    )

    calls: list[int] = []
    sparse = od.levelset.sparse_marching_cubes

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return sparse(*args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(od.levelset, "_LATTICE_WINDING_BELOW_NODES", 0)
    monkeypatch.setattr(od.levelset, "_SPARSE_LEVEL_SET_FROM_NODES", 0)
    monkeypatch.setattr(od.levelset, "sparse_marching_cubes", counted)
    sparse_vertices_wp, sparse_faces_wp = od.levelset.signed_distance_level_set(
        vertices_wp, faces_wp, distance, shape, bounds=bounds
    )
    assert len(calls) == int(sparse_expected)

    assert dense_vertices_wp.size > 100, "the offset has a surface to compare"
    assert sparse_vertices_wp.size == dense_vertices_wp.size
    assert od.equality.meshes_allclose(
        sparse_vertices_wp,
        sparse_faces_wp,
        dense_vertices_wp,
        dense_faces_wp,
        rtol=0.0,
        atol=1e-5 * float(mesh_tm.scale),
    )


def test_signed_distance_level_set_guards(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the three documented value guards.

    ``edge_margin`` is checked before any field is built: the winding lattice is replaced by a
    function that fails if reached.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    bounds = (wp.vec3(-1.5, -1.5, -1.5), wp.vec3(1.5, 1.5, 1.5))
    with pytest.raises(ValueError, match="at least one face"):
        od.levelset.signed_distance_level_set(
            vertices_wp, warp_empty(0, wp.int32, mesh_wp.device), 0.0, (8, 8, 8), bounds=bounds
        )
    with pytest.raises(ValueError, match="at least 2"):
        od.levelset.signed_distance_level_set(vertices_wp, faces_wp, 0.0, (8, 1, 8), bounds=bounds)

    def unreachable(*_args: object) -> None:
        raise AssertionError("the field was built before edge_margin was validated")

    monkeypatch.setattr(od.levelset, "_winding_band_field", unreachable)
    for margin in (-0.1, 0.5):
        with pytest.raises(ValueError, match="edge_margin"):
            od.levelset.signed_distance_level_set(
                vertices_wp, faces_wp, 0.0, (8, 8, 8), bounds=bounds, edge_margin=margin
            )


# Every topology the winding lattice treats differently: closed and curved, with a cavity
# (``sphere_irregular_hollow``), closed with flat faces lying on lattice planes (``unit_box``: the
# lattice starts ``pad`` cells below its box), open with one rim and with two (``half_torus`` is
# cut on a lattice plane), non-orientable closed and with a boundary, and closed but
# self-intersecting. The one-rim arm is ``hemisphere``, a cap: ``saddle_graded`` is a nearly flat
# sheet whose levels below this test's two cells hold no surface, so it would compare one level.
_WINDING_LATTICE_MESHES = [
    "unit_box",
    "sphere_irregular_hollow",
    "sphere_irregular_cap",
    "sphere_irregular_band",
    "boy_surface",
    "mobius",
    "bohemian_dome",
]


def _sampled_level_set(
    monkeypatch: pytest.MonkeyPatch,
    vertices_wp: wp.array[wp.vec3],
    faces_wp: wp.array[wp.int32],
    iso: float,
    shape: tuple[int, int, int],
    bounds: tuple[wp.vec3, wp.vec3],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Extract the level set by sampling every lattice node, the winding lattice switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(od.levelset, "_LATTICE_WINDING_BELOW_NODES", 0)
        patch.setattr(od.levelset, "_SPARSE_LEVEL_SET_FROM_NODES", 1 << 62)
        return od.levelset.signed_distance_level_set(
            vertices_wp, faces_wp, iso, shape, bounds=bounds
        )


_WINDING_LATTICE_SETTLES = [
    ("shipped", None, None),
    # Every node in doubt goes straight to Warp's own sign, building its solid-angle BVH.
    ("warp_sign", "_EXACT_WINDING_CAPACITY", 0),
    # A margin of nearly 1/2 puts most of the lattice in doubt, through both settling stages.
    ("wide_margin", "_WINDING_UNDECIDED_DELTA", 0.45),
    # The cone components walked by group, one group of them all here.
    ("grouped", "_CONE_GROUPS_FROM", 1),
]
# No room for any cone: the input falls back to sampling every node, so this arm compares the
# sampled lattice with itself and only proves the fallback runs -- on the inputs with a boundary.
_WINDING_LATTICE_NO_CONES = ("no_cones", "_MAX_CONE_WORK", -1)


@pytest.mark.parametrize(
    ("mesh_name", "settle", "constant", "value"),
    [
        *(
            pytest.param(mesh_name, *settle, id=f"{mesh_name}-{settle[0]}")
            for mesh_name in _WINDING_LATTICE_MESHES
            for settle in _WINDING_LATTICE_SETTLES
        ),
        *(
            pytest.param(mesh_name, *_WINDING_LATTICE_NO_CONES, id=f"{mesh_name}-no_cones")
            for mesh_name in ("sphere_irregular_cap", "sphere_irregular_band", "mobius")
        ),
    ],
)
def test_signed_distance_level_set_winding_lattice_is_the_sampled_lattice(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    settle: str,
    constant: str | None,
    value: float | None,
) -> None:
    """
    Ordito against ordito: the winding lattice extracts the sampled lattice's surface, bit for bit.

    The sampled path (``grid_points`` signed by ``signed_distance_on_mesh(sign_mode="winding")``,
    marched; pinned to composing those parts by hand in
    ``test_signed_distance_level_set_is_the_dense_field_on_an_anisotropic_lattice``) carries the
    oracle, ``offset_mesh``'s meshlib and pymeshlab comparisons above. Here the winding lattice --
    a band-capped closest-point search signed by the exact winding number counted along lattice
    columns, Warp's own sign only where the two could differ -- must reproduce it exactly: the
    same vertex and face buffers, at an outward, a zero and an inward level, on every topology the
    method treats differently, and with each settling stage forced in turn. Both search the same
    tree here, a ``wp.Mesh``'s: over the one the lattice builds for itself on CUDA, two faces
    equally near a node (``mobius``) are an ulp apart.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    monkeypatch.setattr(
        od.levelset,
        "searched_mesh",
        lambda _vertices, _faces, _mesh, n: (mesh_wp, _common.point_tree(mesh_wp, n)),
    )
    if constant is not None:
        monkeypatch.setattr(od.levelset, constant, value)
    spacing = float(mesh_tm.scale) / 40.0
    compared = 0
    for cells in (2.0, 0.0, -1.0):
        iso = cells * spacing
        pad = 2 + max(math.ceil(cells), 0)
        shape, bounds = od.proximity.signed_distance_lattice(
            vertices_wp, spacing, bounds=od.bounds.aabb(vertices_wp), pad=pad
        )
        lattice_vertices_wp, lattice_faces_wp = od.levelset.signed_distance_level_set(
            vertices_wp, faces_wp, iso, shape, bounds=bounds
        )
        sampled_vertices_wp, sampled_faces_wp = _sampled_level_set(
            monkeypatch, vertices_wp, faces_wp, iso, shape, bounds
        )
        assert np.array_equal(lattice_vertices_wp.numpy(), sampled_vertices_wp.numpy()), (
            settle,
            cells,
        )
        assert np.array_equal(lattice_faces_wp.numpy(), sampled_faces_wp.numpy()), (settle, cells)
        compared += int(sampled_faces_wp.size > 0)
    assert compared >= 2, "the comparison has surfaces to compare"


@pytest.mark.parametrize("groups_from", [1, 1 << 30])
def test_signed_distance_level_set_winding_lattice_with_many_holes_is_the_sampled_lattice(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch, groups_from: int
) -> None:
    """
    Ordito against ordito: many holes, their cones walked by group or flat, face for face.

    Removing faces that share no vertex leaves one boundary component per face, past
    ``CONE_GROUP_SIZE`` several times over, so the grouped walk bounds some groups whole and walks
    others, and refines its bounds before a fallback; the flat walk is the reference it must
    match, both against sampling every node. The vertices agree to rounding: the two forms search
    different trees, which name another of two equally near faces at times (three coordinates move,
    by an ulp), where a wrong sign moves a vertex by about a cell, 0.18.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = np.asarray(mesh_tm.faces)
    used = np.zeros(len(mesh_tm.vertices), dtype=bool)
    removed = []
    for f in range(0, len(faces_np), 7):
        if not used[faces_np[f]].any():
            used[faces_np[f]] = True
            removed.append(f)
    assert len(removed) > 2 * kernel_levelset.CONE_GROUP_SIZE, len(removed)
    kept_np = np.delete(faces_np, removed, axis=0).astype(np.int32).ravel()
    vertices_wp = mesh_wp.points
    faces_wp = wp.array(kept_np, dtype=wp.int32, device=vertices_wp.device)
    monkeypatch.setattr(od.levelset, "_CONE_GROUPS_FROM", groups_from)
    spacing = float(mesh_tm.scale) / 40.0
    compared = 0
    for cells in (2.0, 0.0, -1.0):
        iso = cells * spacing
        pad = 2 + max(math.ceil(cells), 0)
        shape, bounds = od.proximity.signed_distance_lattice(
            vertices_wp, spacing, bounds=od.bounds.aabb(vertices_wp), pad=pad
        )
        lattice_vertices_wp, lattice_faces_wp = od.levelset.signed_distance_level_set(
            vertices_wp, faces_wp, iso, shape, bounds=bounds
        )
        sampled_vertices_wp, sampled_faces_wp = _sampled_level_set(
            monkeypatch, vertices_wp, faces_wp, iso, shape, bounds
        )
        assert np.array_equal(lattice_faces_wp.numpy(), sampled_faces_wp.numpy()), cells
        assert np.allclose(
            lattice_vertices_wp.numpy(), sampled_vertices_wp.numpy(), rtol=0.0, atol=1e-6
        ), cells
        compared += int(sampled_faces_wp.size > 0)
    assert compared >= 2, "the comparison has surfaces to compare"


@pytest.mark.parametrize("opening", [0, 1, 2])
def test_signed_distance_level_set_winding_lattice_with_a_rim_on_a_lattice_plane(
    device: str, monkeypatch: pytest.MonkeyPatch, opening: int
) -> None:
    """
    Ordito against ordito: a hole whose rim lies on a lattice plane, opening along each axis.

    The sampled lattice carries the oracle, as in
    ``test_signed_distance_level_set_winding_lattice_is_the_sampled_lattice``. The cone closing the
    hole is then flat and lies on a plane of lattice nodes: opening along ``z`` the columns cross
    it, opening along ``x`` or ``y`` it is edge-on to the columns of at least one direction, and
    opening along ``y`` to both, so no rasterised crossing can mark its nodes and only the
    on-cone test does (removing it fails the ``y`` arm).
    """
    sphere_tm = tm.creation.icosphere(subdivisions=2, radius=1.0)
    hemisphere_tm = sphere_tm.slice_plane(
        plane_origin=np.zeros(3), plane_normal=np.array([0.0, 0.0, 1.0]), cap=False
    )
    hemisphere_tm.merge_vertices()
    permutation = {0: [2, 0, 1], 1: [0, 2, 1], 2: [0, 1, 2]}[opening]
    vertices_np = np.asarray(hemisphere_tm.vertices)[:, permutation]
    faces_np = np.asarray(hemisphere_tm.faces)
    if np.linalg.det(np.eye(3)[permutation]) < 0.0:
        faces_np = faces_np[:, ::-1]
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.ravel(), device)
    spacing = 2.0 / 40.0
    for cells in (2.0, 0.0, -1.0):
        iso = cells * spacing
        shape, bounds = od.proximity.signed_distance_lattice(
            vertices_wp, spacing, bounds=od.bounds.aabb(vertices_wp), pad=2 + max(int(cells), 0)
        )
        lattice_vertices_wp, lattice_faces_wp = od.levelset.signed_distance_level_set(
            vertices_wp, faces_wp, iso, shape, bounds=bounds
        )
        sampled_vertices_wp, sampled_faces_wp = _sampled_level_set(
            monkeypatch, vertices_wp, faces_wp, iso, shape, bounds
        )
        assert sampled_faces_wp.size > 0
        assert np.array_equal(lattice_vertices_wp.numpy(), sampled_vertices_wp.numpy()), cells
        assert np.array_equal(lattice_faces_wp.numpy(), sampled_faces_wp.numpy()), cells


def test_signed_distance_level_set_re_queries_capped_crossing_endpoints(
    sphere_irregular_cap: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: a capped node that ends a crossing edge gets its exact distance back.

    On an open surface the winding-signed field changes sign away from the surface (across the
    cap's opening), so an edge marching cubes interpolates across can end at a node farther
    than the band the closest-point search is capped at. The sampled field
    (Warp's one walk at every node) carries the oracle: at every endpoint of every crossing edge the
    winding lattice's field must equal it bit for bit, and some of those endpoints must lie past
    the cap, so the re-query is what this exercises.
    """
    mesh_tm, mesh_wp = sphere_irregular_cap
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    spacing = float(mesh_tm.scale) / 40.0
    shape, bounds = od.proximity.signed_distance_lattice(
        vertices_wp, spacing, bounds=od.bounds.aabb(vertices_wp), pad=2
    )
    iso = 0.0
    field_wp = od.levelset._winding_band_field(vertices_wp, faces_wp, iso, shape, bounds)  # pyright: ignore[reportPrivateUsage]
    assert field_wp is not None
    flagged_wp = wp.Mesh(points=vertices_wp, indices=faces_wp, support_winding_number=True)
    sampled_np = _common.lattice_signed_distance(flagged_wp, shape, bounds, "winding").numpy()
    lattice_np = field_wp.numpy()
    endpoints_np = np.zeros(shape, dtype=bool)
    above_np = sampled_np >= iso
    for axis in range(3):
        crossing_np = np.diff(above_np.astype(np.int8), axis=axis) != 0
        lower_np = [slice(None)] * 3
        upper_np = [slice(None)] * 3
        lower_np[axis] = slice(0, -1)
        upper_np[axis] = slice(1, None)
        endpoints_np[tuple(lower_np)] |= crossing_np
        endpoints_np[tuple(upper_np)] |= crossing_np
    assert np.array_equal(lattice_np[endpoints_np], sampled_np[endpoints_np])
    diagonal = math.sqrt(3.0) * spacing
    assert (np.abs(sampled_np[endpoints_np]) > 1.5 * diagonal).sum() > 0, "a capped endpoint"


def test_signed_distance_level_set_cone_guard_counts_rim_edges(
    sphere_irregular_cap: tuple[tm.Trimesh, wp.Mesh], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the cone's cost bound is lattice nodes times rim edges.

    A node near a cone sums one solid angle per edge of its rim, so the bound must charge the rim's
    edges, not its components: the cap has one rim of many edges, and a bound one pair short of
    ``n_nodes * n_rim_edges`` must fall back to sampling every node (``None``), where the bound
    exactly equal to it keeps the winding lattice. A bound charging components would admit both.
    """
    mesh_tm, mesh_wp = sphere_irregular_cap
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    spacing = float(mesh_tm.scale) / 20.0
    shape, bounds = od.proximity.signed_distance_lattice(
        vertices_wp, spacing, bounds=od.bounds.aabb(vertices_wp), pad=2
    )
    n_rim_edges = int(od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).shape[0])
    assert n_rim_edges > 10
    work = math.prod(shape) * n_rim_edges
    winding_band_field = od.levelset._winding_band_field  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(od.levelset, "_MAX_CONE_WORK", work - 1)
    assert winding_band_field(vertices_wp, faces_wp, 0.0, shape, bounds) is None
    monkeypatch.setattr(od.levelset, "_MAX_CONE_WORK", work)
    assert winding_band_field(vertices_wp, faces_wp, 0.0, shape, bounds) is not None


@pytest.mark.parametrize("sign_mode", ["winding", "parity"])
@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular_cap", "sphere_irregular_hollow", "saddle_graded"]
)
def test_signed_distance_level_set_in_runs_is_the_tree_s(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    sign_mode: Literal["winding", "parity"],
) -> None:
    """
    Ordito against ordito: a lattice searched in runs of faces extracts what the mesh's tree does.

    CUDA only (the CPU has the one search). The runs serve lattices of few nodes beside the faces,
    so they are forced on here, for the band signed by the winding number -- on the cap with nodes
    past the band's cap that end a crossing and search again
    (``test_signed_distance_level_set_re_queries_capped_crossing_endpoints``) -- and for the whole
    parity-signed lattice. The connectivity is equal and the vertices agree to rounding, two faces
    equally near a node being measured alike only to that. **Mutation probes, measured:** the
    search past the cap left out fails the cap, and the parity vote left out all three meshes.
    """
    if not wp.is_cuda_available():
        pytest.skip("one search on the CPU")
    mesh_tm, _ = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = numpy_to_warp(mesh_tm.vertices, mesh_tm.faces, "cuda:0")
    spacing = float(mesh_tm.scale) / 40.0
    built: list[int] = []
    face_runs = _common.face_runs

    def counted(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]) -> Any:
        built.append(1)
        return face_runs(vertices, faces)

    monkeypatch.setattr(_common, "face_runs", counted)
    monkeypatch.setattr(od.levelset, "face_runs", counted)
    compared = 0
    for cells in (2.0, 0.0):
        shape, bounds = od.proximity.signed_distance_lattice(
            vertices_wp, spacing, bounds=od.bounds.aabb(vertices_wp), pad=2 + int(cells)
        )
        surfaces: list[tuple[np.ndarray, np.ndarray]] = []
        for in_runs in (True, False):
            built.clear()
            for owner in (_common, od.levelset):
                monkeypatch.setattr(
                    owner, "lattice_searches_runs", lambda *_, in_runs=in_runs, **__: in_runs
                )
            out_vertices_wp, out_faces_wp = od.levelset.signed_distance_level_set(
                vertices_wp, faces_wp, cells * spacing, shape, bounds=bounds, sign_mode=sign_mode
            )
            assert len(built) == int(in_runs)
            surfaces.append((out_vertices_wp.numpy(), out_faces_wp.numpy()))
        assert np.array_equal(surfaces[0][1], surfaces[1][1])
        assert np.allclose(surfaces[0][0], surfaces[1][0], rtol=0.0, atol=1e-5 * mesh_tm.scale)
        compared += int(surfaces[0][1].size > 0)
    assert compared >= 1, "the comparison has surfaces to compare"


def test_signed_distance_level_set_samples_a_soup(device: str) -> None:
    """
    Not a library comparison: a triangle soup is sampled at every node, not closed by cones.

    Each of its triangles is a boundary component of three edges, so the cones over them are a
    second soup and the band costs many times the lattice it would spare. A sphere, with no
    boundary, keeps the band; both answers are the sampled lattice's
    (``test_signed_distance_level_set_winding_lattice_is_the_sampled_lattice``).
    """
    rng = np.random.default_rng(0)
    corners_np = rng.random((200, 1, 3)) + 0.2 * rng.random((200, 3, 3))
    soup_wp = numpy_to_warp(corners_np.reshape(-1, 3), np.arange(600), device)
    sphere_wp = od.creation.icosphere(2, device=device)
    winding_band_field = od.levelset._winding_band_field  # pyright: ignore[reportPrivateUsage]
    for (vertices_wp, faces_wp), banded in ((soup_wp, False), (sphere_wp, True)):
        bounds = od.bounds.aabb(vertices_wp)
        field_wp = winding_band_field(vertices_wp, faces_wp, 0.0, (9, 9, 9), bounds)
        assert (field_wp is not None) == banded


@pytest.mark.parametrize("sign_mode", ["winding", "parity"])
@pytest.mark.parametrize("mesh_name", ["sphere_irregular_hollow", "sphere_irregular_cap"])
def test_offset_mesh_meshlib_method_is_the_sampled_field_s(
    request: pytest.FixtureRequest, mesh_name: str, sign_mode: Literal["winding", "parity"]
) -> None:
    """
    Ordito against ordito: ``method="meshlib"`` extracts the distance sampled at every node.

    Its field is exact only about the level, as a winding-signed one is found in a band. The
    reference is composed by hand: ``signed_distance_on_mesh`` at the nodes of the same index
    lattice, marched by ``marching_cubes(method="openvdb")``, which places the lattice by its
    bounds and so agrees to rounding where the connectivity is equal.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    voxel = float(np.float32(mesh_tm.scale / 40.0))
    for cells in (2.0, -1.0):
        band = math.ceil(abs(cells * voxel) / voxel) + 3
        corners_np = np.asarray(vertices_wp.numpy())
        first_np = np.floor(corners_np.min(axis=0) / np.float32(voxel)).astype(int) - band
        last_np = np.ceil(corners_np.max(axis=0) / np.float32(voxel)).astype(int) + band
        shape = cast("tuple[int, int, int]", tuple((last_np - first_np + 1).tolist()))
        bounds = (
            wp.vec3(*(first_np.astype(np.float32) * np.float32(voxel)).tolist()),
            wp.vec3(*(last_np.astype(np.float32) * np.float32(voxel)).tolist()),
        )
        nodes_wp = od.voxels.grid_points(shape, bounds=bounds, device=mesh_wp.device)
        field_wp = od.proximity.signed_distance_on_mesh(
            vertices_wp, faces_wp, nodes_wp, sign_mode=sign_mode
        )
        sampled_vertices_wp, sampled_faces_wp = od.levelset.marching_cubes(
            odt.as_array3d(field_wp.reshape(shape), wp.float32),
            cells * voxel,
            bounds=bounds,
            method="openvdb",
        )
        offset_vertices_wp, offset_faces_wp = od.levelset.offset_mesh(
            vertices_wp, faces_wp, cells * voxel, voxel, sign_mode=sign_mode, method="meshlib"
        )
        assert sampled_faces_wp.size > 0
        assert np.array_equal(offset_faces_wp.numpy(), sampled_faces_wp.numpy())
        assert np.allclose(
            offset_vertices_wp.numpy(),
            sampled_vertices_wp.numpy(),
            rtol=0.0,
            atol=1e-5 * mesh_tm.scale,
        )


@pytest.mark.parametrize(
    ("mesh_name", "corruption"),
    [
        ("sphere_irregular", "flipped_face"),
        ("saddle_graded", "third_face_on_an_edge"),
        ("mobius", None),
    ],
)
def test_boundary_chain_is_the_net_boundary(
    request: pytest.FixtureRequest, mesh_name: str, corruption: str | None
) -> None:
    """
    Not a library comparison: no reference returns a mesh's boundary as a 1-chain with multiplicity.

    The chain is checked against its definition, summed on the host: per undirected edge, the net
    number of its halfedges running from the lower vertex to the higher, emitted that many times in
    that direction. ``mobius`` is the non-orientable case whose seam halfedges run the same way and
    count twice; a flipped face on the closed ``sphere_irregular`` adds three such edges where
    there were none; a third face on one edge of ``saddle_graded`` makes a run of three halfedges.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = mesh_wp.indices.numpy().reshape(-1, 3)
    if corruption == "flipped_face":
        faces_np = faces_np.copy()
        faces_np[0] = faces_np[0, ::-1]
    if corruption == "third_face_on_an_edge":
        faces_np = np.vstack([faces_np, [[faces_np[0, 1], faces_np[0, 0], faces_np[1, 2]]]])
    faces_wp = wp.array(faces_np.ravel(), dtype=wp.int32, device=mesh_wp.device)
    n_vertices = int(mesh_wp.points.size)
    chain_np = od.levelset._boundary_chain(faces_wp, n_vertices).numpy()  # pyright: ignore[reportPrivateUsage]

    tails_np = faces_np.ravel()
    heads_np = np.roll(faces_np, -1, axis=1).ravel()
    low_np = np.minimum(tails_np, heads_np)
    high_np = np.maximum(tails_np, heads_np)
    net_np: dict[tuple[int, int], int] = {}
    for low, high, tail in zip(low_np.tolist(), high_np.tolist(), tails_np.tolist(), strict=True):
        if low != high:
            net_np[(low, high)] = net_np.get((low, high), 0) + (1 if tail == low else -1)
    expected_np = np.array(
        [
            (low, high) if net > 0 else (high, low)
            for (low, high), net in net_np.items()
            for _ in range(abs(net))
        ],
        dtype=np.int32,
    ).reshape(-1, 2)
    assert expected_np.shape[0] > 0, "the chain is not empty"
    assert_unordered_rows_equal(chain_np, expected_np)


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "unit_box"])
def test_thicken_mesh_closes_into_a_solid(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Not a library comparison: the shell is a valid solid, on open and closed inputs alike.

    Four claims, and the first two are what a thickening is *for*: the result is **watertight** and
    **consistently wound**, so it can be measured, printed or booleaned. On an open input that
    depends entirely on the band -- the two layers alone leave two rims -- and the band's winding is
    inherited from ``oriented_boundary_edges`` rather than guessed.

    The counts are exact and asserted: ``2 * n_vertices`` positions and
    ``2 * n_faces + 2 * n_boundary_edges`` triangles. And the volume is positive and close to
    ``area * thickness`` -- 1.003 of it on ``saddle_graded``, whose mean curvature changes sign;
    0.545 on ``unit_box``, whose corner normals pull the inward layer across the faces -- which is
    the check that catches a shell built inside out, where every other assertion here still passes.

    Premise: a surface whose curvature radius exceeds the thickness everywhere, since vertex-normal
    displacement folds wherever it does not (the next test). ``sphere_irregular`` has none: 21 of
    its vertices have an incident face more than 90 degrees from their normal (angle defects up to
    130 degrees), a zero radius, and its shell self-intersects at 59 faces at a thickness of 0.005
    on a mesh of extent 4.
    """
    thickness = 0.05
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    n_faces = faces_wp.size // 3
    n_rim = int(od.boundary.oriented_boundary_edges(vertices_wp, faces_wp).shape[0])

    shell_vertices_wp, shell_faces_wp = od.levelset.thicken_mesh(vertices_wp, faces_wp, thickness)

    assert shell_vertices_wp.size == 2 * n_vertices
    assert shell_faces_wp.size // 3 == 2 * n_faces + 2 * n_rim
    assert od.validation.is_watertight(shell_vertices_wp, shell_faces_wp)
    assert od.validation.is_winding_consistent(shell_faces_wp)
    assert od.validation.is_edge_manifold(shell_faces_wp, False)

    # Steiner: a thin shell holds ``area * thickness`` less the integrated mean curvature times
    # ``thickness ** 2`` (half of each layer's), so it is below that product on a convex input and
    # may exceed it on a saddle -- 1.003 of it on ``saddle_graded``. Inside out it is negative.
    volume = float(od.measures.volume(shell_vertices_wp, shell_faces_wp))
    assert volume > 0.0
    assert 0.5 < volume / (mesh_tm.area * thickness) < 1.5


def test_thicken_mesh_displaces_along_the_angle_weighted_normals(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: both layers sit at ``vertex_normals(weighting="angle")`` offsets.

    The shell normalizes the angle-weighted accumulator inside its own kernel; this pins that to
    the public normals, which their own tests compare against the reference libraries.
    """
    _, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    outside, thickness = 0.02, 0.05
    shell_vertices_wp, _ = od.levelset.thicken_mesh(
        vertices_wp, faces_wp, thickness, outside=outside
    )
    normals_np = od.normals.vertex_normals(vertices_wp, faces_wp, weighting="angle").numpy()
    vertices_np = vertices_wp.numpy()
    shell_np = shell_vertices_wp.numpy()
    n_vertices = vertices_wp.size
    assert np.allclose(shell_np[:n_vertices], vertices_np + outside * normals_np, atol=1e-6)
    assert np.allclose(shell_np[n_vertices:], vertices_np - thickness * normals_np, atol=1e-6)


@pytest.mark.parametrize("mesh_name", [*BOUNDARY_MESHES, *CLOSED_MESHES])
@pytest.mark.parity("thicken_mesh", "meshlib")
def test_thicken_mesh_matches_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the same shell as ``makeThickMesh``, row for row when closed, up to numbering open.

    MeshLib's thickening is the same construction rather than a different one -- extrude along the
    vertex normals, reverse a copy, band every rim -- and the outputs agree to a degree worth
    stating: identical counts, and the same mesh up to vertex numbering, face order and each face's
    starting corner, winding kept ([`meshes_allclose`][ordito.equality.meshes_allclose]). Run on
    one long rim (``saddle_graded``), several unequal ones (``torus_irregular_holes``) and none
    (``sphere_irregular``, two nested closed layers), since the rim band is where the two
    constructions could part.


    On a closed surface the two shells are the same buffers: both lay the outer copy over the input
    vertices and the inner copy after them, and both reverse an inner face by swapping its corners
    0 and 1, so vertices and faces compare row for row (Class A). An open surface's band is where
    they part: MeshLib numbers the inner layer through its half-edge construction of the stitched
    rims, so there the shells are compared up to that numbering. Measured worst residual over the
    three, both devices: **2.6e-06** (5e-05 of the thickness, float32 normal normalization), held
    to 1e-05; shell volumes equal to **1.3e-05** relative (the CPU closed shell; 3e-08 to 5e-06
    elsewhere), held to 5e-05.

    ``ThickenParams`` splits the displacement into ``insideOffset`` and ``outsideOffset``, so the
    single-sided default here is ``(thickness, 0)`` -- passed explicitly, since it is the parameter
    that would otherwise decide the comparison. And ``normalsTrustFactor`` is raised to 1e6:
    MeshLib *smooths* the field of shift directions unless it trusts the raw pseudonormals, which
    is invisible on ``hemisphere`` and is not ordito's rule -- on ``saddle_graded`` its default 1
    put the shell 6.8e-3 (14 % of the thickness) off ordito's raw-pseudonormal one, 1e6 puts it
    2.6e-6 off.
    """
    thickness = 0.05
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    shell_vertices_wp, shell_faces_wp = od.levelset.thicken_mesh(
        mesh_wp.points, mesh_wp.indices, thickness
    )

    parameters_ml = mm.ThickenParams()
    parameters_ml.insideOffset = thickness
    parameters_ml.outsideOffset = 0.0
    parameters_ml.normalsTrustFactor = 1e6
    shell_ml = meshlib_to_trimesh(mm.makeThickMesh(trimesh_to_meshlib(mesh_tm), parameters_ml))
    assert shell_ml.faces.shape[0] > 0  # non-vacuity: the reference produced a shell

    assert shell_ml.vertices.shape[0] == shell_vertices_wp.size
    assert shell_ml.faces.shape[0] == shell_faces_wp.size // 3
    assert np.isclose(
        float(od.measures.volume(shell_vertices_wp, shell_faces_wp)),
        shell_ml.volume,
        rtol=5e-5,
        atol=1e-6,
    )

    shell_np = shell_vertices_wp.numpy().astype(np.float64)
    if mesh_name in CLOSED_MESHES:
        assert np.allclose(shell_np, shell_ml.vertices, rtol=1e-5, atol=1e-5)
        assert np.array_equal(shell_faces_wp.numpy().reshape(-1, 3), shell_ml.faces)
        return

    shell_ml_vertices_wp, shell_ml_faces_wp = numpy_to_warp(
        np.asarray(shell_ml.vertices), np.asarray(shell_ml.faces), mesh_wp.device
    )
    assert od.equality.meshes_allclose(
        shell_vertices_wp,
        shell_faces_wp,
        shell_ml_vertices_wp,
        shell_ml_faces_wp,
        rtol=0.0,
        atol=1e-5,
    )


def test_thicken_mesh_self_intersects_past_the_curvature_radius(
    torus_well_shaped: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the documented failure mode, asserted rather than left as prose.

    Displacing along vertex normals folds the surface wherever the thickness exceeds the local
    radius of curvature, and this function deliberately does not guard against it: the guard would
    be a whole-mesh intersection test on every call. So the contract is that the condition is
    *detectable*, and that is what is checked: ``torus_well_shaped``'s tube has radius 0.45 times
    ``1 +- 0.25``, and thickening it by 0.6 makes the inward layer pass through the tube's own axis.
    ``face_self_intersecting_mask`` flags **453** faces there and ``is_watertight`` -- which
    includes a self-intersection test, as open3d's does -- turns ``False``, where at 0.05 both are
    clean (and still at 0.4, under the thinnest tube radius).

    The tube is the shape whose normals actually converge: a sphere thickened past its radius puts
    its inward layer on the other side of the centre with the orientation inverted, two nested
    spheres -- wrong volume, but no intersection to detect. ``saddle_graded`` does not fold at any
    thickness up to 1.0 either (its normals diverge on one side and nearly so on the other).

    The alternative for such a thickness is named in the docstring and exercised here: a level-set
    ``offset_mesh`` cannot self-intersect by construction, and does not.
    """
    thickness = 0.6
    _, mesh_wp = torus_well_shaped
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices

    thin_vertices_wp, thin_faces_wp = od.levelset.thicken_mesh(vertices_wp, faces_wp, 0.05)
    thin_np = od.validation.face_self_intersecting_mask(thin_vertices_wp, thin_faces_wp).numpy()
    assert int(thin_np.sum()) == 0
    assert od.validation.is_watertight(thin_vertices_wp, thin_faces_wp)

    folded_vertices_wp, folded_faces_wp = od.levelset.thicken_mesh(vertices_wp, faces_wp, thickness)
    folded_np = od.validation.face_self_intersecting_mask(
        folded_vertices_wp, folded_faces_wp
    ).numpy()
    assert int(folded_np.sum()) > 100
    assert not od.validation.is_watertight(folded_vertices_wp, folded_faces_wp)

    # The recommended alternative at the same distance, and it comes out clean.
    inward_vertices_wp, inward_faces_wp = od.levelset.offset_mesh(vertices_wp, faces_wp, -thickness)
    if inward_faces_wp.size > 0:
        assert (
            int(
                od.validation.face_self_intersecting_mask(inward_vertices_wp, inward_faces_wp)
                .numpy()
                .sum()
            )
            == 0
        )


def test_thicken_mesh_guards(sphere_irregular: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Not a library comparison: the three documented value guards."""
    _, mesh_wp = sphere_irregular
    with pytest.raises(ValueError, match="thickness must be positive"):
        od.levelset.thicken_mesh(mesh_wp.points, mesh_wp.indices, 0.0)
    with pytest.raises(ValueError, match="outside must be non-negative"):
        od.levelset.thicken_mesh(mesh_wp.points, mesh_wp.indices, 0.1, outside=-1.0)
    with pytest.raises(ValueError, match="at least one face"):
        od.levelset.thicken_mesh(mesh_wp.points, warp_empty(0, wp.int32, mesh_wp.device), 0.1)


def test_thicken_mesh_mates_change_no_answer(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Ordito against ordito: ``mates=`` only spares the rim search its halfedge pairing.

    The saddle has a rim, so the shell has side walls, and the hinted call must return the plain
    call's shell bit for bit.
    """
    _mesh_tm, mesh_wp = saddle_graded
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mates_wp = od.halfedge.halfedge_mates(faces_wp, vertices_wp.size)

    plain = od.levelset.thicken_mesh(vertices_wp, faces_wp, 0.01)
    given = od.levelset.thicken_mesh(vertices_wp, faces_wp, 0.01, mates=mates_wp)
    assert plain[1].size > 2 * faces_wp.size
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())


_LEVEL_SETS = {
    "torus": (level_set_functions.torus_sdf, level_set_functions.torus_sdf_py),
    "cube": (level_set_functions.cube_sdf, level_set_functions.cube_sdf_py),
    "blobs": (level_set_functions.blobs_sdf, level_set_functions.blobs_sdf_py),
    "lattice": (level_set_functions.lattice_sdf, level_set_functions.lattice_sdf_py),
}


@pytest.mark.parity("function_level_set", "manifold3d")
@pytest.mark.parametrize("shape", list(_LEVEL_SETS))
@pytest.mark.parametrize(
    ("bounds", "edge_length", "level", "tolerance"),
    [
        ([-1.5, -1.5, -1.5, 1.5, 1.5, 1.5], 0.2, 0.0, -1.0),
        ([-1.3, -1.1, -0.2, 1.2, 1.4, 0.25], 0.07, 0.05, -1.0),
        ([-1.5, -1.5, -1.5, 1.5, 1.5, 1.5], 0.15, -0.05, 0.002),
        ([-1.5, -1.5, -0.3, 1.5, 1.5, 0.3], 0.7, 0.0, -1.0),
        ([-1.5, -1.4, -1.2, 1.5, 1.5, 1.4], 0.7, 0.0, -1.0),
    ],
    ids=["plain", "clipped", "refined", "coarse", "lopsided"],
)
def test_function_level_set_matches_manifold3d(
    device: str, shape: str, bounds: list[float], edge_length: float, level: float, tolerance: float
) -> None:
    """
    ``function_level_set`` is Manifold's ``Manifold.level_set`` of one function, array for array.

    Class A. The function is a ``@wp.func`` here and its Python twin there, written to round the
    same (``sqrt``, ``abs``, ``max``, arithmetic). A box clipping the surface caps it; a level
    offsets it; a tolerance refines each vertex by root finding. The cube's flat faces snap whole
    grid points onto the surface; the two blobs meet in a saddle; the lattice's planes cross each
    other, which leaves opposed triangle pairs to drop, edges of four and more triangles to pair
    and pinched vertices to split; the coarse box is thinner than one edge along ``z``, which still
    takes one grid interval; in the lopsided box several duplicate edges of the lattice meet, and
    the order they are repaired in shows (index order gives one vertex more).
    """
    sdf, sdf_py = _LEVEL_SETS[shape]
    result_m3 = m3.Manifold.level_set(sdf_py, bounds, edge_length, level, tolerance)
    assert result_m3.num_tri() > 0
    result = od.levelset.function_level_set(
        sdf, bounds, edge_length, level, tolerance, device=device
    )
    assert_same_as_manifold3d(result, result_m3)


@pytest.mark.parametrize(
    "bounds",
    [[-1.0, -1.0, 0.0, 1.0, 1.0, 0.0], [math.inf] * 3 + [-math.inf] * 3],
    ids=["flat", "nothing"],
)
def test_function_level_set_of_an_empty_box_is_empty(device: str, bounds: list[float]) -> None:
    """
    A box flat along an axis, and the bounds of nothing, give an empty mesh without raising.

    Class A: Manifold's ``Manifold.level_set`` returns an empty Manifold with no error for both,
    and the cube's surface crosses the flat box's plane, so a wrong grid would cut triangles.
    """
    sdf = level_set_functions.cube_sdf
    result_m3 = m3.Manifold.level_set(level_set_functions.cube_sdf_py, bounds, 0.1, 0.0, -1.0)
    assert result_m3.status() == m3.Error.NoError
    assert result_m3.num_vert() == 0
    result = od.levelset.function_level_set(sdf, bounds, 0.1, device=device)
    assert_same_as_manifold3d(result, result_m3)


def test_function_level_set_rejects_a_bad_grid(device: str) -> None:
    """
    Malformed bounds, a grid too fine or too large to index raise.

    Not a library comparison: guards. Each is checked before the function is evaluated: bounds of
    the wrong length or not finite, more than ``2**28`` points along an axis, and a grid of
    1 000 points a side, whose index fields need more than 30 bits.
    """
    sdf = level_set_functions.cube_sdf
    with pytest.raises(ValueError, match="six finite values"):
        od.levelset.function_level_set(sdf, [0, 0, 0, 1, 1], 0.1, device=device)
    with pytest.raises(ValueError, match="six finite values"):
        od.levelset.function_level_set(sdf, [0, 0, 0, 1, 1, math.inf], 0.1, device=device)
    with pytest.raises(ValueError, match="the grid is too large: "):
        od.levelset.function_level_set(sdf, [0, 0, 0, 1, 1, 1], 1e-9, device=device)
    with pytest.raises(ValueError, match="too large to index"):
        od.levelset.function_level_set(sdf, [0, 0, 0, 1, 1, 1], 1.0 / 999.0, device=device)
    with pytest.raises(ValueError, match="upper corner"):
        od.levelset.function_level_set(
            level_set_functions.cube_sdf, [1, 1, 1, 0, 0, 0], 0.1, device=device
        )
    with pytest.raises(ValueError, match="edge_length"):
        od.levelset.function_level_set(
            level_set_functions.cube_sdf, [0, 0, 0, 1, 1, 1], 0.0, device=device
        )
