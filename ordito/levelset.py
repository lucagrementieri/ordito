"""
Surfaces from scalar fields, and the surface operations whose answer is a *different* surface.

[`marching_cubes`][ordito.levelset.marching_cubes] is the primitive: the ``iso`` level set of a
dense lattice, as a triangle mesh. It is the extraction tail of every implicit-surface pipeline in
the package -- [`proximity.signed_distance_grid`][ordito.proximity.signed_distance_grid],
[`voxels.to_field`][ordito.voxels.to_field],
[`reconstruction.screened_poisson`][ordito.reconstruction.screened_poisson] and
[`reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform] all end in it -- which
is why it lives here with its consumers rather than with the point-cloud reconstructors: none of
those callers is reconstructing from a cloud, they are extracting a level set.

[`offset_mesh`][ordito.levelset.offset_mesh] moves a closed surface a fixed distance along its own
normal direction, in the only way that stays well defined where the surface curves back on itself:
through the signed distance field, whose level set at ``d`` is exactly the set of points at distance
``d`` -- so it is ``marching_cubes`` over a shifted SDF. That is why an offset lives here rather
than in [`ordito.remesh`][ordito.remesh]: it is not a vertex displacement, and its output topology
is not the input's. A sphere offset inward past its radius vanishes; a thin plate offset outward
merges into one shell. Both are correct, and no per-vertex method produces either.

[`thicken_mesh`][ordito.levelset.thicken_mesh] is the *topology-preserving* counterpart and the one
member here that is **not** a level-set operation. Where an open surface has to become a solid of
known thickness and the input's own triangulation should survive, it extrudes along the vertex
normals and closes the rim, so the output is the input plus a copy plus a band -- nothing is
resampled and no field is built. The choice between the two is the choice between keeping the
triangulation and keeping the distance. It can self-intersect where the thickness exceeds the local
radius of curvature, and it does not guard against that --
[`ordito.validation.face_self_intersecting_mask`][ordito.validation.face_self_intersecting_mask]
names the condition exactly, and repairing it is a separate operation.

For the fields these consume, see
[`ordito.proximity.signed_distance_grid`][ordito.proximity.signed_distance_grid]; for the binary
occupancy lattice, [`ordito.voxels`][ordito.voxels].
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple, cast

import numpy as np
import warp as wp
from warp.geometry import sparse_marching_cubes

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    face_runs,
    lattice_searches_runs,
    lattice_signed_distance,
    mesh_lattice_signed_distance,
    offsets_buffer,
    point_tree,
    read_array,
    read_scalar,
    read_values,
    require_same_device,
    scan_count,
    scatter_normal_sums,
)
from ordito._solid import (
    RELATIVE_PRECISION,
    Solid,
    box_scale,
    compacted,
    empty_solid,
    halfedge_mesh,
    launch_on_host,
    mesh_from_solid,
    positions_box,
    simplify_topology,
    solid_from_positions,
)
from ordito.kernels import array as kernel_array
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import levelset as kernel_levelset
from ordito.kernels import normals as kernel_normals
from ordito.kernels import proximity as kernel_proximity
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels.algorithms import dual_marching_cubes as kernel_dmc
from ordito.kernels.algorithms import marching_cubes_33 as kernel_mc33

# Bounds on the automatic ``voxel_size``, both expressed as a sample count across a span, and both
# load-bearing rather than defensive. The spans differ, which is the part to read carefully: the
# floor counts across the mesh's own bounding-box diagonal, the cap across the padded lattice.
#
# The **cap** stops a small offset distance on a large mesh from asking for a lattice nobody can
# allocate: a distance field costs 4 bytes a sample, so the memory is cubic in it. It is measured
# against the *padded* extent -- the diagonal plus the two outward margins the offset band needs --
# rather than against the mesh's own diagonal, because the padding is what actually grows without
# bound: an outward offset of ten times the diagonal pads by ``distance / spacing`` cells on every
# side, so a cap that only counts the mesh permits a lattice orders of magnitude past it.
#
# The **floor** guards a real failure mode. Tying the spacing to the offset distance alone
# resolves the *band* the level set sits in but not necessarily what is left of the object: an
# inward offset of 0.9 on a unit sphere leaves a sphere of radius 0.1, which at a spacing of 0.9/3
# is smaller than one cell -- so marching cubes finds nothing and the call returns **empty** for a
# level set that exists. At least 64 samples across the mesh avoids that, for a 64 ** 3 lattice.
#
# Where the two conflict -- a large outward offset, where resolving the mesh to 64 samples would
# blow the allocation -- the **cap wins**, because the floor only buys accuracy where the cap
# decides whether the call runs at all.
_MAX_AUTO_RESOLUTION = 256
_MIN_AUTO_RESOLUTION = 64

# The largest node count, vertex count and flat face index ``marching_cubes``' ``int32`` kernels
# address.
_INT32_MAX = (1 << 31) - 1

# Samples across the offset distance in the automatic ``voxel_size``. Three is the smallest number
# that puts a lattice cell strictly inside the offset band, which is what marching cubes needs to
# find the level set at all.
_SAMPLES_PER_DISTANCE = 3

# Lattice nodes from which a closed, consistently wound mesh's distance level set is extracted
# sparsely -- a Lipschitz octree brackets the surface and the distance is queried only at the
# corners of the cells it keeps -- instead of sampling every node: for ``sign_mode="parity"``, and
# for ``"winding"`` only from ``_LATTICE_WINDING_BELOW_NODES`` on. See
# ``signed_distance_level_set``'s Notes for why the input has to be closed. Measured on CUDA
# against the dense lattice on ``offset_mesh``'s lattices at ``edge_margin=0`` (``offset_mesh``
# itself passes a margin, so it does not take this path): 0.84-0.93x on ``dragon`` at 0.6-0.7 M
# nodes, 1.95x at 2.4 M and 4.5x at 9 M, 1.84x on ``happy_buddha`` at the benchmark's finest cell,
# 5.7-11.8x on a 20 k-face sphere at 10-37 M nodes. The closedness test it pays on an open input
# is two key sorts, 0.98x at worst (``lucy``, 28 M faces).
_SPARSE_LEVEL_SET_FROM_NODES = 1 << 21

# From this many lattice nodes ``marching_cubes`` counts only its active nodes, a bit a node marking
# them (``kernels/levelset.marching_cubes_active``), rather than a ``vec2i`` a node: one more
# readback for a 32nd of the scan and none of the 8 B a node. Below it the readback costs more than
# the scan it saves.
_MARCHING_CUBES_ACTIVE_FROM = 1 << 21

# The winding-signed extraction that replaces sampling the whole lattice (``kernels/levelset.py``'s
# header has the method) is taken below this many nodes, whatever the input's topology; from here a
# closed input goes back to the octree above. It reproduces the dense lattice's surface bit for bit,
# where the octree matches it only up to rounding at nodes whose distance rounds onto the level. It
# holds about 44 bytes a node. Against the octree on closed inputs: 5.5-6.4x on ``happy_buddha``
# from 17 to 55 M nodes, 3.0x / 2.4x / 1.6x on a 20 k-face sphere at 29 / 56 / 95 M.
_LATTICE_WINDING_BELOW_NODES = 1 << 26

# A node whose exact winding number is within this of 1/2 takes Warp's own Barnes-Hut sign rather
# than the exact one, since only there can the two differ. Warp's approximation error is two orders
# below it on every lattice node probed (``kernels/levelset.py``).
_WINDING_UNDECIDED_DELTA = 0.1

# Undecided nodes summed exactly over every face, at most this many and at most this many
# (node, face) pairs; past either bound they all take Warp's sign, building the solid-angle BVH.
_EXACT_WINDING_CAPACITY = 1 << 16
_EXACT_WINDING_WORK = 1 << 32

# Bound on the (lattice node, boundary chain edge) pairs the cone over the boundary may cost; past
# it the input falls back to sampling the whole lattice with Warp's sign. A node within a few
# radii of a component's cone sums one solid angle per edge of that component, and a long rim's
# cone spans most of the lattice, so the cone pass costs up to ``n_nodes * n_chain_edges`` solid
# angles -- and the per-node loop over components is bounded by the same product, a component
# having at least one edge. The largest product the benchmarks reach is ``dragon`` at the finest
# ``offset_mesh`` cell, 3.2 M nodes by a 4 270-edge rim, about 0.8 of the bound; a triangle soup
# (three chain edges a face) passes it at about 1 400 faces on a lattice of 4 M nodes.
#
# So does one of more than a chain edge for two faces, whatever the lattice: its cones are a second
# soup beside the first. Dense over band, 2026-12-29: soups of 400, 4 000 and 40 000 triangles at
# 91 000 nodes 0.67x, 0.21x and 0.04x (CPU, 400 and 4 000: 0.09x and 0.02x), spheres with 30 % of
# their faces missing (0.9 edges a face) 0.5-0.9x; with 5 % missing (0.15) 1.0-4x.
_MAX_CONE_WORK = 1 << 34

# Threads of the capped closest-face launch while its nodes are few (``_cone_field``).
_CAPPED_THREADS_FEW_NODES = 1 << 19

# Boundary components from which the winding lattice bounds them in Hilbert-ordered groups of
# ``kernels/levelset.CONE_GROUP_SIZE`` before walking them one by one (``_cone_groups``): below it a
# node's walk over every component is shorter than the grouping's sort and two launches.
_CONE_GROUPS_FROM = 128


def marching_cubes(
    field: odt.ArrayNdFloat,
    iso: float = 0.0,
    *,
    bounds: tuple[wp.vec3, wp.vec3] | tuple[wp.vec3d, wp.vec3d] | None = None,
    edge_margin: float = 0.0,
    method: Literal["classic", "igl", "pyvista", "lewiner", "openvdb"] = "classic",
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Extract the ``iso`` level set of a dense scalar lattice as a triangle mesh.

    The extraction tail of every implicit-surface pipeline, exposed on its own so a caller with a
    field of their own — an SDF, an occupancy volume, a simulation state — does not have to route it
    through [`reconstruction.screened_poisson`][ordito.reconstruction.screened_poisson] to get a
    surface out. It is what
    [`reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform] is built from.

    Parameters
    ----------
    field
        ``(nx, ny, nz)`` lattice of scalar values, with ``x`` the slowest axis: ``wp.float32`` or
        ``wp.float64``. The surface is extracted where the field crosses ``iso``; the sign
        convention is the caller's, and the winding follows it (with ordito's outside-positive
        [`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh] convention the
        normals come out pointing outward).
    iso
        Level to extract. Defaults to ``0``, which is the zero level set of a signed distance field.
    bounds
        ``(lower, upper)`` world-space corners the lattice spans, so ``field[0, 0, 0]`` sits at
        ``lower`` and ``field[nx - 1, ny - 1, nz - 1]`` at ``upper``. When ``None`` the result is in
        *index* space: vertex coordinates are lattice indices. The mapping is positional and is not
        checked, so a pair passed the other way round is honoured rather than rejected: it mirrors
        the result along every axis it inverts, which flips the winding with it, and a pair whose
        corners coincide collapses every vertex onto that point.
    edge_margin
        Fraction of a lattice edge every vertex keeps from both of the edge's nodes
        (``0 <= edge_margin < 0.5``). At ``0`` a vertex can land on, or arbitrarily close to, a
        node where the field meets ``iso`` there, and the triangles around it degenerate into
        slivers whose area is rounding noise; a positive margin moves such a vertex at most that
        fraction of an edge and bounds every triangle's altitudes below by a fixed fraction of
        ``edge_margin`` times the lattice spacing, without changing the topology.
        Not taken by ``method="lewiner"``, whose vertices are linear in the field.
    method
        The triangulation. ``"classic"`` (the default) is Lorensen and Cline's 256-case table as
        Warp's ``warp.geometry.IsoSurfaceMarchingCubes`` has it (see ``Notes``). ``"igl"`` and
        ``"pyvista"`` are the same triangulation under the names of two libraries that return
        the same vertices and triangles from it (``igl.marching_cubes``,
        ``pyvista.ImageData.contour``, whose triangles VTK winds the other way round), once each
        library's lattice convention is matched. ``"lewiner"`` is
        Lewiner et al.'s topologically controlled marching cubes (MC33): a face or the interior of
        a cell whose corners alone leave the surface ambiguous is resolved by the bilinear and
        trilinear field there, some cells gain a vertex inside them, and the result is a closed,
        edge-manifold surface wherever the field is closed. Its tests and crossings are formed in
        ``float64``. MeshLab extracts with it, and
        [`reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform]'s
        ``method="meshlab"`` is this extraction of MeshLab's field. ``"openvdb"`` is OpenVDB's
        dual marching cubes (``volumeToMesh`` at adaptivity 0): a vertex inside each cell the
        level crosses and a quad, split in two triangles, across each crossing edge (see
        ``Notes``); [`offset_mesh`][ordito.levelset.offset_mesh]'s ``method="meshlib"`` extracts
        with it.

        ``"classic"`` is the default because it is the table the reference libraries share (Warp,
        libigl, VTK and pytorch3d return its triangles) and the fastest of the three extractions;
        choose ``"lewiner"`` when an ambiguous cell must be resolved by the field inside it (see
        ``Notes``).

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices,)`` level-set vertices on ``field.device``. Empty when the field does not
        cross ``iso``.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` flat triangle index buffer.

    Raises
    ------
    TypeError
        If ``field`` is not a rank-3 ``wp.float32`` or ``wp.float64`` array.
    ValueError
        If ``method`` is not ``"classic"``, ``"igl"``, ``"pyvista"``, ``"lewiner"`` or
        ``"openvdb"``, any of ``field``'s dimensions is below 2, ``edge_margin`` is outside
        ``[0, 0.5)`` (or not ``0`` under ``"lewiner"`` or ``"openvdb"``), ``field`` has
        ``2**31`` nodes or more, or the level set has ``2**31`` vertices or more or
        ``3 * n_faces`` reaches ``2**31``: the extraction indexes in ``int32``.

    See Also
    --------
    [`reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform]
    [`reconstruction.screened_poisson`][ordito.reconstruction.screened_poisson]
    [`ordito.proximity.signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh]
    [`ordito.voxels.to_field`][ordito.voxels.to_field]
    [`ordito.voxels.grid_points`][ordito.voxels.grid_points]

    Notes
    -----
    Under ``method="classic"`` the triangulation is Warp's
    ``warp.geometry.IsoSurfaceMarchingCubes``: its case tables, its
    vertex numbering (one vertex per crossing lattice edge, in row-major order of the edge's lower
    node and then by axis), its triangle order and its interpolation, so on a ``wp.float32`` field
    without NaN the result equals ``IsoSurfaceMarchingCubes.extract`` on the same lattice and
    bounds bit for bit, buffer order included. A ``wp.float64`` field is extracted the same way
    with the node positions, the spacing and the interpolation in ``float64`` (``bounds`` read at
    that precision), each vertex rounded to ``float32`` once, at the end. A NaN sample is on
    neither side of ``iso``: no edge from it crosses and no cell it is a corner of emits a
    triangle, so the surface has a hole around it and every face index names a vertex. Warp's
    extraction instead triangulates such a cell as if the sample were below ``iso`` and gives the
    edges from it, which have no vertex, index ``-1``.
    A vertex on a crossing edge all of whose cells have a NaN corner is kept, unreferenced, so
    the vertex numbering stays Warp's. What differs otherwise is the scratch it needs: on a large
    lattice a bit per node and a pair of counters per node the surface passes through, a small
    fraction of the field, where Warp's extraction needs about eleven times the field -- the
    margin between fitting a fine lattice on the device and not. A small lattice takes a pair of
    counters per node, about twice the field.

    The consequence worth knowing is that the classic result is **not guaranteed manifold** at
    an ambiguous cell, and can carry duplicate vertices where two cells agree on a crossing —
    [`reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform] runs
    [`ordito.repair`][ordito.repair] over it for exactly that reason.

    Under ``method="lewiner"`` each crossing edge has one vertex, made only where a triangulated
    cell shares the edge (a cell with a NaN corner is not triangulated, and an edge only such
    cells share has no vertex), numbered by the edge's lower node and then by axis; the vertices
    some subcases add inside a cell follow, by cell. Such a vertex sits at the mean of the
    crossings on the cell's edges that cells before it in slices along ``y``, then rows along
    ``x``, then ``z`` share, MeshLab's placement. Its scratch is three counters and a byte per
    node.

    Under ``method="openvdb"`` a sample strictly below ``iso`` is inside. A cell whose corners
    are not all on one side gets one vertex per group of its crossing edges (OpenVDB's edge-group
    table: one group, or up to four where the corners split), each at the mean of its edges'
    linear crossings, formed in ``float64`` and rounded to ``float32`` in index space before
    ``bounds`` maps it. A cell with an ambiguous face complements its sign pattern when the cell
    across that face has the same face ambiguous, so the two group their crossings alike. Each
    crossing edge whose four surrounding cells are all crossed gets a quad; one with a cell off
    the lattice gets none, so a level that reaches the lattice's boundary leaves a hole there.
    On a ``wp.float32`` field the result equals OpenVDB's on a level-set grid holding the same
    values, up to the numbering of vertices and the order of triangles: vertices are numbered by
    cell in row-major order of the field's index, then by group, and each cell's quads follow in
    the same order, where OpenVDB numbers cells as its tree visits them. ``iso`` is rounded to the
    field's precision. A NaN sample is outside, and the crossings on its edges are NaN. Its
    scratch is a 16-bit flag word and a pair of counters per cell.

    Examples
    --------
    The zero level set of a sphere's signed distance, radius 0.8, encloses close to
    ``4 / 3 * pi * 0.8**3 = 2.14``:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    coordinates = np.linspace(-1.0, 1.0, 21)
    x, y, z = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    field = wp.array(np.sqrt(x**2 + y**2 + z**2) - 0.8, dtype=wp.float32)
    bounds = (wp.vec3(-1.0, -1.0, -1.0), wp.vec3(1.0, 1.0, 1.0))
    vertices, faces = od.levelset.marching_cubes(field, bounds=bounds)
    print(f"{od.measures.volume(vertices, faces):.2f}")  # 2.12
    ```
    """
    if method not in ("classic", "igl", "pyvista", "lewiner", "openvdb"):
        raise ValueError(
            f"method must be 'classic', 'igl', 'pyvista', 'lewiner' or 'openvdb', got {method!r}"
        )
    if method == "lewiner":
        return _marching_cubes_lewiner(field, iso, bounds, edge_margin)
    if method == "openvdb":
        if edge_margin != 0.0:
            raise ValueError(f"method='openvdb' takes no edge_margin, got {edge_margin}")
        lattice = _float_lattice(field, "openvdb")
        if bounds is None:
            lower, scale = wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 1.0, 1.0)
        else:
            cells = np.array([int(dim) - 1 for dim in lattice.shape], dtype=np.float32)
            lower_np = np.asarray(bounds[0], dtype=np.float32)
            upper_np = np.asarray(bounds[1], dtype=np.float32)
            lower = wp.vec3(*lower_np.tolist())
            scale = wp.vec3(*((upper_np - lower_np) / np.maximum(cells, 1.0)).tolist())
        return _dual_marching_cubes(lattice, iso, (0, 0, 0), lower, scale)
    if field.dtype not in (wp.float32, wp.float64):
        raise TypeError(f"marching_cubes takes a float32 or float64 field, got {field.dtype}")
    field = (
        odt.as_array3d(cast(odt.ArrayNdFloat64, field), wp.float64)
        if field.dtype == wp.float64
        else odt.as_array3d(cast(odt.ArrayNdFloat32, field), wp.float32)
    )
    shape = tuple(int(dim) for dim in field.shape)
    if min(shape) < 2:
        raise ValueError(f"field must be at least 2 wide along every axis, got {shape}")
    if not 0.0 <= edge_margin < 0.5:
        raise ValueError(f"edge_margin must be in [0, 0.5), got {edge_margin}")
    nx, ny, nz = shape
    # The kernels index nodes, and the scan counts vertices and triangles, in ``int32``.
    if nx * ny * nz > _INT32_MAX:
        raise ValueError(f"field has {nx * ny * nz} nodes, past the int32 limit of {_INT32_MAX}")

    # The corners and spacing at the field's precision. A ``float32`` field's are formed as
    # ``IsoSurfaceMarchingCubes.extract`` forms them (Warp's ``resolve_domain_bounds``: a float32
    # difference divided by the cell count), so every interpolated vertex rounds as Warp's does.
    precision = np.float64 if field.dtype == wp.float64 else np.float32
    vector = wp.vec3d if field.dtype == wp.float64 else wp.vec3
    scalar = wp.float64 if field.dtype == wp.float64 else wp.float32
    if bounds is None:
        lower_np = np.zeros(3, dtype=precision)
        upper_np = np.array((nx - 1, ny - 1, nz - 1), dtype=precision)
    else:
        lower_np = np.asarray(bounds[0], dtype=precision)
        upper_np = np.asarray(bounds[1], dtype=precision)
    cells_np = np.array((nx - 1, ny - 1, nz - 1), dtype=precision)
    lower = vector(*lower_np.tolist())
    delta = vector(*((upper_np - lower_np) / cells_np).tolist())
    iso_value = scalar(iso)

    device = wp.get_device(field.device)
    table = _marching_cubes_table(device.alias)
    n_nodes = nx * ny * nz
    words: wp.array[wp.uint32] | None = None
    word_ranks: wp.array[wp.int32] | None = None
    nodes: wp.array[wp.int32] | None = None
    if n_nodes >= _MARCHING_CUBES_ACTIVE_FROM:
        # A bit a node, then counts for the emitting nodes alone (``kernels/levelset``'s
        # large-lattice form): one more read, for the active count.
        n_words = (n_nodes + 31) // 32
        bits = _launch.zeros(2 * n_words, dtype=wp.int32, device=device)
        words = _launch.view_as(_launch.view(bits, 0, n_words), wp.uint32)
        word_ranks = _launch.view(bits, n_words, 2 * n_words)
        _launch.launch(
            kernel_levelset.MARCHING_CUBES_ACTIVE[field.dtype],
            dim=(nx, ny, nz),
            inputs=[field, iso_value, table, words, word_ranks],
            device=device,
        )
        # Sizes the active nodes' counts.
        n_active = scan_count(word_ranks)
        if n_active == 0:
            return (
                _launch.empty(0, dtype=wp.vec3, device=device),
                _launch.empty(0, dtype=wp.int32, device=device),
            )
        nodes = _launch.empty(n_active, dtype=wp.int32, device=device)
        counts = _launch.empty(n_active, dtype=wp.vec2i, device=device)
        _launch.launch(
            kernel_levelset.MARCHING_CUBES_ACTIVE_COUNTS[field.dtype],
            dim=n_active,
            inputs=[field, iso_value, table, words, word_ranks, nodes, counts],
            device=device,
        )
    else:
        counts = _launch.empty(n_nodes, dtype=wp.vec2i, device=device)
        _launch.launch(
            kernel_levelset.MARCHING_CUBES_COUNTS[field.dtype],
            dim=(nx, ny, nz),
            inputs=[field, iso_value, table],
            outputs=[counts],
            device=device,
        )
    _launch.array_scan(counts, counts, inclusive=True)
    # One read sizes both outputs: the scanned pair's last entry is the vertex and triangle totals.
    totals = read_scalar(counts)
    n_vertices, n_faces = int(totals[0]), int(totals[1])
    # A total past ``int32`` wraps negative in the scan (wrapping all the way round to a positive
    # one needs 2**32 of them, a buffer larger than any device), and a face's flat index is
    # ``int32``.
    if n_vertices < 0 or n_faces < 0 or 3 * n_faces > _INT32_MAX:
        raise ValueError(
            "the level set has more vertices or triangles than int32 indices address; "
            "extract it from a coarser field or in pieces"
        )
    vertices = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    faces = _launch.empty(3 * n_faces, dtype=wp.int32, device=device)
    # A crossing edge whose every cell has a NaN corner still owns a vertex, so either total alone
    # can be non-zero.
    if nodes is not None:
        _launch.launch(
            kernel_levelset.MARCHING_CUBES_EMIT_ACTIVE[field.dtype],
            dim=nodes.size,
            inputs=[
                field,
                iso_value,
                lower,
                delta,
                scalar(edge_margin),
                table,
                words,
                word_ranks,
                nodes,
                counts,
            ],
            outputs=[vertices, faces],
            device=device,
        )
    elif n_vertices > 0 or n_faces > 0:
        _launch.launch(
            kernel_levelset.MARCHING_CUBES_EMIT[field.dtype],
            dim=(nx, ny, nz),
            inputs=[field, iso_value, lower, delta, scalar(edge_margin), table, counts, None, None],
            outputs=[vertices, faces],
            device=device,
        )
    return vertices, faces


def _marching_cubes_lewiner(
    field: odt.ArrayNdFloat,
    iso: float,
    bounds: tuple[wp.vec3, wp.vec3] | tuple[wp.vec3d, wp.vec3d] | None,
    edge_margin: float,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    ``marching_cubes(method="lewiner")``: count, scan and emit over the nodes, in ``float64``.

    Each node owns its three positive-axis edges and the cell it is the lowest corner of
    (``kernels/algorithms/marching_cubes_33.py``). Edge vertices come first, by node and axis,
    then the cell vertices some subcases add; a crossing no triangulated cell shares has none.
    """
    if field.dtype not in (wp.float32, wp.float64):
        raise TypeError(f"method='lewiner' takes a float32 or float64 field, got {field.dtype}")
    lattice = (
        odt.as_array3d(cast(odt.ArrayNdFloat64, field), wp.float64)
        if field.dtype == wp.float64
        else odt.as_array3d(cast(odt.ArrayNdFloat32, field), wp.float32)
    )
    shape = (int(lattice.shape[0]), int(lattice.shape[1]), int(lattice.shape[2]))
    if min(shape) < 2:
        raise ValueError(f"field must be at least 2 wide along every axis, got {shape}")
    if edge_margin != 0.0:
        raise ValueError(f"method='lewiner' takes no edge_margin, got {edge_margin}")
    n_nodes = shape[0] * shape[1] * shape[2]
    if n_nodes > _INT32_MAX:
        raise ValueError(f"field has {n_nodes} nodes, past the int32 limit of {_INT32_MAX}")
    cells = np.array((shape[0] - 1, shape[1] - 1, shape[2] - 1), dtype=np.float64)
    lower_np, spacing_np = np.zeros(3), np.ones(3)
    if bounds is not None:
        lower_np = np.asarray(bounds[0], dtype=np.float64)
        spacing_np = (np.asarray(bounds[1], dtype=np.float64) - lower_np) / cells
    lower, spacing = wp.vec3d(*lower_np.tolist()), wp.vec3d(*spacing_np.tolist())

    device = wp.get_device(lattice.device)
    table = _marching_cubes_33_table(device.alias)
    counts = _launch.empty(n_nodes, dtype=wp.vec3i, device=device)
    masks = odt.empty_3d(shape, wp.uint8, device=device)
    _launch.launch(
        kernel_mc33.MC33_COUNTS[lattice.dtype],
        dim=shape,
        inputs=[lattice, wp.float64(iso), table],
        outputs=[counts.reshape(shape), masks],
        device=device,
    )
    _launch.array_scan(counts, counts, inclusive=True)
    # One read sizes both outputs: the scanned triple's last entry holds all three totals.
    totals = read_scalar(counts)
    n_edge_vertices, n_faces, n_cell_vertices = int(totals[0]), int(totals[1]), int(totals[2])
    if n_edge_vertices < 0 or n_faces < 0 or 3 * n_faces > _INT32_MAX:
        raise ValueError(
            "the level set has more vertices or triangles than int32 indices address; "
            "extract it from a coarser field or in pieces"
        )
    vertices = _launch.empty(n_edge_vertices + n_cell_vertices, dtype=wp.vec3, device=device)
    faces = _launch.empty(3 * n_faces, dtype=wp.int32, device=device)
    if n_faces > 0:
        _launch.launch(
            kernel_mc33.MC33_EMIT[lattice.dtype],
            dim=shape,
            inputs=[
                lattice,
                wp.float64(iso),
                table,
                counts.reshape(shape),
                masks,
                lower,
                spacing,
                n_edge_vertices,
            ],
            outputs=[vertices, faces],
            device=device,
        )
    return vertices, faces


@functools.cache
def _marching_cubes_33_table(device: str) -> wp.array[wp.int32]:
    """``kernels/algorithms/marching_cubes_33.MC33_TABLE`` on the device ``device`` names, once."""
    return _launch.array(kernel_mc33.MC33_TABLE, dtype=wp.int32, device=device)


def _float_lattice(field: odt.ArrayNdFloat, method: str) -> odt.Array3dFloat32 | odt.Array3dFloat64:
    """``field`` as a rank-3 ``float32`` or ``float64`` lattice at least 2 wide, or raise."""
    if field.dtype not in (wp.float32, wp.float64):
        raise TypeError(f"method={method!r} takes a float32 or float64 field, got {field.dtype}")
    lattice = (
        odt.as_array3d(cast(odt.ArrayNdFloat64, field), wp.float64)
        if field.dtype == wp.float64
        else odt.as_array3d(cast(odt.ArrayNdFloat32, field), wp.float32)
    )
    shape = (int(lattice.shape[0]), int(lattice.shape[1]), int(lattice.shape[2]))
    if min(shape) < 2:
        raise ValueError(f"field must be at least 2 wide along every axis, got {shape}")
    n_nodes = shape[0] * shape[1] * shape[2]
    if n_nodes > _INT32_MAX:
        raise ValueError(f"field has {n_nodes} nodes, past the int32 limit of {_INT32_MAX}")
    return lattice


def _dual_marching_cubes(
    field: odt.Array3dFloat32 | odt.Array3dFloat64,
    iso: float,
    origin: tuple[int, int, int],
    lower: wp.vec3,
    scale: wp.vec3,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    ``marching_cubes(method="openvdb")``: flag, count, scan and emit over the cells.

    ``origin`` is the absolute index of ``field[0, 0, 0]``; a vertex at index-space point ``p``
    (absolute) is placed at ``lower + p * scale``, in ``float32``. Vertices and quads come in
    row-major cell order.
    """
    device = wp.get_device(field.device)
    cells = (int(field.shape[0]) - 1, int(field.shape[1]) - 1, int(field.shape[2]) - 1)
    table = _dual_marching_cubes_table(device.alias)
    iso_value = field.dtype(iso)
    flags = odt.empty_3d(cells, wp.uint16, device=device)
    _launch.launch(
        kernel_dmc.DMC_CELL_FLAGS[field.dtype],
        dim=cells,
        inputs=[field, iso_value, table],
        outputs=[flags],
        device=device,
    )
    # Every cell's counts, in row-major cell order; every slot is written.
    counts = _launch.empty(cells[0] * cells[1] * cells[2], dtype=wp.vec2i, device=device)
    _launch.launch(
        kernel_dmc.dmc_counts, dim=cells, inputs=[flags, table], outputs=[counts], device=device
    )
    _launch.array_scan(counts, counts, inclusive=True)
    # One read sizes both outputs: the scanned pair's last entry holds both totals.
    totals = read_scalar(counts)
    n_vertices, n_quads = int(totals[0]), int(totals[1])
    if n_vertices < 0 or n_quads < 0 or 6 * n_quads > _INT32_MAX:
        raise ValueError(
            "the level set has more vertices or triangles than int32 indices address; "
            "extract it from a coarser field or in pieces"
        )
    vertices = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    faces = _launch.empty(6 * n_quads, dtype=wp.int32, device=device)
    if n_vertices > 0:
        _launch.launch(
            kernel_dmc.DMC_EMIT[field.dtype],
            dim=cells,
            inputs=[field, iso_value, flags, table, wp.vec3i(*origin), counts, lower, scale],
            outputs=[vertices, faces],
            device=device,
        )
    return vertices, faces


@functools.cache
def _dual_marching_cubes_table(device: str) -> wp.array[wp.int32]:
    """``kernels/algorithms/dual_marching_cubes.DMC_TABLE`` on the device ``device`` names, once."""
    return _launch.array(kernel_dmc.DMC_TABLE, dtype=wp.int32, device=device)


@functools.cache
def _marching_cubes_table(device: str) -> wp.array[wp.int32]:
    """``kernels/levelset.MARCHING_CUBES_TABLE`` on the device ``device`` names, uploaded once."""
    return _launch.array(kernel_levelset.MARCHING_CUBES_TABLE, dtype=wp.int32, device=device)


def offset_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    distance: float,
    voxel_size: float | None = None,
    *,
    sign_mode: Literal["parity", "winding"] = "winding",
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
    method: Literal["padded", "meshlib", "meshlab"] = "padded",
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Offset a surface by a signed distance, through the level set of its distance field.

    Positive grows the solid, negative shrinks it. The result is the exact set of points at distance
    ``distance`` from the input, sampled at ``voxel_size`` -- so it handles the cases a per-vertex
    displacement cannot: a shrink that makes a thin feature disappear, a growth that merges two
    nearby sheets into one, and any offset of a surface with concave regions, where neighbouring
    vertices moving along their own normals would cross.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer. Should describe a closed
        surface; an open one still offsets, but only ``sign_mode="winding"`` gives it a meaningful
        inside.
    distance
        Signed offset. Positive is outward.
    voxel_size
        Lattice spacing for the distance field. ``None`` derives it from ``distance`` --
        ``|distance| / 3``, so three samples span the band the level set has to be found in --
        clamped to between 64 and 256 samples across the mesh's bounding-box diagonal. The lower
        bound matters: a *large* inward offset leaves a small object, and a spacing set by the
        distance alone can be coarser than what is left of it.
    sign_mode
        Forwarded to
        [`signed_distance_level_set`][ordito.levelset.signed_distance_level_set]. Defaults
        to ``"winding"`` rather than ``"parity"``: an offset of a mesh with a few open rims is a
        common ask, and parity is the mode that goes wrong on one.
    bounds
        ``(lower, upper)`` box to sample before padding. ``None`` uses the mesh's own box, which the
        padding then extends to cover the offset. Taken by ``method="padded"`` only.
    method
        The lattice and the extraction. ``"padded"`` (the default) is described in ``Notes``.
        ``"meshlib"`` is the lattice and extraction of an OpenVDB level-set offset: nodes at whole
        multiples of ``voxel_size``, covering the vertex box grown by
        ``|distance| / voxel_size + 3`` voxels, the field sampled on every node, and the level
        extracted by [`marching_cubes`][ordito.levelset.marching_cubes]'s ``method="openvdb"``.
        The field is the exact signed distance, which OpenVDB's
        narrow band approximates, so the vertices are that offset's where the two fields agree
        around them.
        ``"meshlab"`` is MeshLab's offset, its uniform resampler at an absolute ``offset``:
        [`ordito.reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform]'s
        ``method="meshlab"``, which signs as MeshLab does and ignores ``sign_mode``.

    Returns
    -------
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
        ``(m,)`` vertices and ``(3 * k,)`` faces of the offset surface, ``m`` and ``k`` its vertex
        and face counts, on ``vertices.device``. **Empty** when the level set does not exist -- an
        inward offset larger than the object's own half-thickness has no points at that distance,
        which is the right answer rather than an error.

    Raises
    ------
    ValueError
        If ``distance`` is zero, ``voxel_size`` is not positive, ``faces`` is empty, ``method`` is
        not ``"padded"``, ``"meshlib"`` or ``"meshlab"``, ``bounds`` is passed with a method other
        than ``"padded"``, ``voxel_size`` is left to be derived on a mesh whose bounding box has
        zero extent, or a method's lattice has more nodes than ``int32`` indices address.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    Notes
    -----
    The rest of these notes describe ``method="padded"``.

    **The defaults are the whole value of this function over composing the two calls it makes.** The
    field has to extend past the level set being extracted or that level set is clipped by the
    lattice boundary, so the padding is ``ceil(distance / voxel_size) + 2`` cells for an outward
    offset; and the spacing has to resolve the band, which is what ties it to ``distance`` rather
    than to the mesh. Getting either wrong yields a *plausible* surface with a hole in it, which is
    why they are computed here rather than left to the caller. A derived ``voxel_size`` is also
    bounded so that the lattice **including its padding** stays allocatable, which coarsens a very
    large outward offset rather than refusing it; pass ``voxel_size`` to override that.

    The output is a resampled surface: its triangulation is the marching-cubes lattice's, not the
    input's, and its vertex count is set by ``voxel_size`` rather than by the input's. Where the
    input's own triangulation must survive, the operation wanted is
    [`thicken_mesh`][ordito.levelset.thicken_mesh], not this.

    Accuracy is the lattice's, improved by marching cubes' linear interpolation across a cell.

    The extraction is
    [`signed_distance_level_set`][ordito.levelset.signed_distance_level_set], which searches for
    distances only near the offset surface. It keeps every vertex at least a thousandth of a
    lattice edge off the lattice nodes (its ``edge_margin``), so an offset level that passes
    through nodes, as a box's does on a lattice aligned with its faces, gives no degenerate
    triangles; with ``sign_mode="parity"`` that margin is also why a large lattice is sampled
    node by node rather than through the octree its Notes describe.

    See Also
    --------
    [`thicken_mesh`][ordito.levelset.thicken_mesh]
        The topology-preserving shell, when the input triangulation should survive.
    [`ordito.proximity.signed_distance_grid`][ordito.proximity.signed_distance_grid]
        The field this extracts a level set from, when the field itself is wanted.
    [`ordito.levelset.marching_cubes`][ordito.levelset.marching_cubes]
        The extraction, and where the triangulation's own caveats live.

    Examples
    --------
    Growing a unit cube by 0.1 rounds its edges and corners; the volume becomes
    ``1 + 6 * 0.1 + 3 * pi * 0.1**2 + 4 / 3 * pi * 0.1**3 = 1.70``:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    grown_vertices, grown_faces = od.levelset.offset_mesh(vertices, faces, 0.1)
    print(f"{od.measures.volume(grown_vertices, grown_faces):.2f}")  # 1.70
    print(od.validation.is_watertight(grown_vertices, grown_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if distance == 0.0:
        raise ValueError("distance must be non-zero; an offset of zero is a resampling")
    if voxel_size is not None and voxel_size <= 0.0:
        raise ValueError("voxel_size must be positive")
    if faces.size == 0:
        raise ValueError("offset_mesh needs at least one face")
    if method not in ("padded", "meshlib", "meshlab"):
        raise ValueError(f"method must be 'padded', 'meshlib' or 'meshlab', got {method!r}")
    if method != "padded" and bounds is not None:
        raise ValueError(
            f"method={method!r} samples the reference's own lattice; it takes no bounds"
        )

    spacing = voxel_size
    if spacing is None:
        if bounds is None:
            # The box the lattice needs anyway gives the diagonal too: one reduction and readback.
            # Taken in ``float32``, as ``enclosing_diagonal`` takes it, so the spacing is unchanged.
            bounds = od.bounds.aabb(vertices)
            extent = np.array(bounds[1], dtype=np.float32) - np.array(bounds[0], dtype=np.float32)
            diagonal = float(np.linalg.norm(extent))
        else:
            diagonal = float(od.bounds.enclosing_diagonal(vertices))
        # The band sets the spacing, and the two resolution bounds keep it usable: fine enough to
        # resolve what survives the offset, coarse enough to allocate. The cap is applied last, so
        # it wins over the floor. See the constants.
        padded_extent = diagonal + 2.0 * max(distance, 0.0)
        spacing = max(
            min(abs(distance) / _SAMPLES_PER_DISTANCE, diagonal / _MIN_AUTO_RESOLUTION),
            padded_extent / _MAX_AUTO_RESOLUTION,
        )
        if spacing <= 0.0:
            raise ValueError(
                "cannot derive a voxel_size for a mesh whose bounding box has zero extent; "
                "pass voxel_size explicitly"
            )
    if method == "meshlab":
        return od.reconstruction.resample_uniform(
            vertices, faces, voxel_size=spacing, offset=distance, method="meshlab"
        )
    if method == "meshlib":
        return _openvdb_offset(vertices, faces, distance, spacing, sign_mode, bounds)
    # Only an outward offset leaves the input's box; an inward one needs just the two cells the
    # field itself wants so that the surface is enclosed.
    pad = 2 + (math.ceil(distance / spacing) if distance > 0.0 else 0)

    if bounds is None:
        bounds = od.bounds.aabb(vertices)
    shape, box = od.proximity.signed_distance_lattice(vertices, spacing, bounds=bounds, pad=pad)
    # The margin keeps every vertex off the lattice nodes: an offset level that lands on a plane of
    # them (a unit box grown by 0.1 on a 0.02 lattice) otherwise leaves zero-area slivers.
    return signed_distance_level_set(
        vertices,
        faces,
        distance,
        shape,
        bounds=box,
        sign_mode=sign_mode,
        edge_margin=kernel_levelset.lattice_edge_margin(spacing),
    )


def _openvdb_offset(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    distance: float,
    spacing: float,
    sign_mode: Literal["parity", "winding"],
    box: tuple[wp.vec3, wp.vec3] | None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    ``offset_mesh(method="meshlib")``: the signed distance on OpenVDB's index lattice, dual-marched.

    Node ``n`` (an integer triple) sits at ``n * spacing``; the lattice covers the vertex box
    grown by the band OpenVDB keeps, ``|distance| / spacing + 2`` voxels, plus one. The field is
    the signed distance about the level and on its side of it elsewhere, and
    ``_dual_marching_cubes`` extracts ``distance`` at absolute index ``n``, so the vertices and
    their numbering are OpenVDB's for that field.
    """
    voxel = np.float32(spacing)
    if box is None:
        box = od.bounds.aabb(vertices)
    lower_np = np.asarray(box[0], dtype=np.float32) / voxel
    upper_np = np.asarray(box[1], dtype=np.float32) / voxel
    band = math.ceil(abs(distance) / float(voxel)) + 3
    first = np.floor(lower_np).astype(np.int64) - band
    last = np.ceil(upper_np).astype(np.int64) + band
    shape = (int(last[0] - first[0] + 1), int(last[1] - first[1] + 1), int(last[2] - first[2] + 1))
    if shape[0] * shape[1] * shape[2] > _INT32_MAX:
        raise ValueError(
            "the lattice has more nodes than int32 indices address; pass a larger voxel_size"
        )
    corners = (
        wp.vec3(*(first.astype(np.float32) * voxel).tolist()),
        wp.vec3(*(last.astype(np.float32) * voxel).tolist()),
    )
    # The extraction reads a node's value only where an edge from it crosses ``distance``, and its
    # side of ``distance`` elsewhere, which is what the band field holds.
    field: odt.Array3dFloat32 | None = None
    if sign_mode == "winding" and math.prod(shape) < _LATTICE_WINDING_BELOW_NODES:
        field = _winding_band_field(vertices, faces, distance, shape, corners)
    if field is None:
        field = mesh_lattice_signed_distance(vertices, faces, shape, corners, sign_mode)
    scale = wp.vec3(float(voxel), float(voxel), float(voxel))
    origin = (int(first[0]), int(first[1]), int(first[2]))
    return _dual_marching_cubes(field, distance, origin, wp.vec3(0.0, 0.0, 0.0), scale)


def signed_distance_level_set(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    iso: float,
    shape: tuple[int, int, int],
    *,
    bounds: tuple[wp.vec3, wp.vec3] | tuple[wp.vec3d, wp.vec3d],
    sign_mode: Literal["parity", "winding"] = "winding",
    edge_margin: float = 0.0,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Extract the ``iso`` level set of a mesh's signed distance, sampled on a corner lattice.

    The surface [`marching_cubes`][ordito.levelset.marching_cubes] extracts from the field
    [`ordito.voxels.grid_points`][ordito.voxels.grid_points] and
    [`ordito.proximity.signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh] would
    sample on the lattice of ``shape`` spanning ``bounds`` -- without necessarily sampling all of
    it. It is the extraction behind [`offset_mesh`][ordito.levelset.offset_mesh],
    [`ordito.reconstruction.resample_uniform`][ordito.reconstruction.resample_uniform] and
    [`ordito.repair.fix_self_intersections`][ordito.repair.fix_self_intersections]'s voxel method.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer, at least one face.
    iso
        Signed distance of the level to extract (Warp's convention: positive outside).
    shape
        ``(nx, ny, nz)`` lattice samples per axis, each at least 2.
    bounds
        ``(lower, upper)`` corners the lattice spans: sample ``(0, 0, 0)`` sits on ``lower`` and
        sample ``(nx - 1, ny - 1, nz - 1)`` on ``upper``. The spacing may differ per axis. A
        ``wp.vec3d`` pair places the lattice, and forms the distances marching cubes interpolates
        and their crossings, in ``float64`` (see ``Notes``).
    sign_mode
        How the distance is signed, as in
        [`ordito.proximity.signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh].
    edge_margin
        Keep every vertex at least this fraction of a lattice edge away from the edge's ends, as
        in [`marching_cubes`][ordito.levelset.marching_cubes] (``0 <= edge_margin < 0.5``). A
        positive margin keeps the triangles from degenerating where lattice nodes fall on the
        level set. It is honoured on every input, so a positive margin samples the lattice node
        by node where ``0`` would take the octree path described in the Notes.

    Returns
    -------
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
        ``(m,)`` vertices and ``(3 * k,)`` faces of the level set, ``m`` and ``k`` its vertex and
        face counts, on ``vertices.device``. Empty where the lattice holds no point at distance
        ``iso``.

    Raises
    ------
    ValueError
        If ``faces`` is empty, any of ``shape`` is below 2, or ``edge_margin`` is outside
        ``[0, 0.5)``.
    RuntimeError
        If ``vertices`` and ``faces`` are not on one device.

    Notes
    -----
    The surface is always the one marching cubes extracts from the lattice of signed distances,
    but that lattice is not necessarily sampled node by node.

    With ``sign_mode="winding"`` the closest-point search at each node stops one cell diagonal
    past ``|iso|``: marching cubes interpolates only along edges that cross ``iso``, and both ends
    of such an edge lie within one cell diagonal of the level, so a farther node only has to land
    on the right side of it. The sign comes from the exact generalized winding number, counted as
    signed ray crossings along the lattice's columns with the input's boundary closed by a cone.
    Wherever that count is in doubt, or the winding number is close enough to 1/2 for Warp's own
    approximation of it to decide differently, the node takes Warp's sign, and a node past the
    search's reach that still ends a crossing edge (the sign of an open surface's field can change
    away from the surface) gets its full distance. The result is the dense lattice's surface,
    vertex for vertex and face for face. A boundary of very many edges for the lattice's size, as
    a triangle soup has, samples every node instead.

    Otherwise, on a large lattice, a closed, consistently wound input is not sampled on every node
    either: an octree over the lattice discards every cell whose centre is farther from the level
    set than the cell is wide -- sound because a signed distance changes no faster than the
    distance travelled -- and the distance is evaluated only at the corners of the cells left, so
    the cost follows the surface's area rather than the lattice's volume. The surface is the dense
    lattice's, up to the order of its vertices and faces -- except where a lattice node's distance
    rounds onto the level itself, which the two place one rounding apart and so can triangulate
    differently, equally validly. An input with a boundary or an inconsistent winding samples every
    node: there the sign of its distance can jump away from the surface, across the region a hole
    spans, and such a field is not bounded by the distance travelled, so the octree could discard
    cells the dense extraction keeps.

    ``bounds`` given as ``wp.vec3d`` corners extract the surface a ``float64`` pipeline marches,
    as libigl's ``offset_surface`` does: every node a crossing edge can end at takes its exact
    distance to the mesh at its ``float64`` position, and each crossing is interpolated in
    ``float64`` and rounded to ``float32`` once.
    In ``float32`` a crossing on an edge nearly tangent to the level moves by hundreds of times
    the field's own rounding, since both of the edge's values lie close to ``iso``; in ``float64``
    it moves by no more than the output's rounding. The signs, and so the topology, are the
    ``float32`` field's; the lattice is always sampled node by node.

    Examples
    --------
    The level set 0.2 outside a unit icosphere is close to a sphere of radius 1.2, of volume
    about ``4 / 3 * pi * 1.2**3 = 7.2`` (a little less, the icosphere being inscribed in the unit
    sphere):

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    bounds = (wp.vec3(-1.5, -1.5, -1.5), wp.vec3(1.5, 1.5, 1.5))
    level_vertices, level_faces = od.levelset.signed_distance_level_set(
        vertices, faces, 0.2, (32, 32, 32), bounds=bounds
    )
    print(f"{od.measures.volume(level_vertices, level_faces):.1f}")  # 7.0
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if faces.size == 0:
        raise ValueError("signed_distance_level_set needs at least one face")
    if min(shape) < 2:
        raise ValueError(f"shape must be at least 2 along every axis, got {shape}")
    if not 0.0 <= edge_margin < 0.5:
        raise ValueError(f"edge_margin must be in [0, 0.5), got {edge_margin}")
    # ``wp.vec3d`` corners take the ``float64`` band over the ``float32`` field of the same lattice.
    precise = isinstance(bounds[0], wp.vec3d)
    lower, upper = (
        (wp.vec3(bounds[0]), wp.vec3(bounds[1]))
        if precise
        else cast("tuple[wp.vec3, wp.vec3]", bounds)
    )
    n_nodes = math.prod(shape)
    field: odt.Array3dFloat32 | None = None
    if sign_mode == "winding" and n_nodes < _LATTICE_WINDING_BELOW_NODES:
        field = _winding_band_field(vertices, faces, iso, shape, (lower, upper))
    if field is not None and not precise:
        return od.levelset.marching_cubes(field, iso, bounds=bounds, edge_margin=edge_margin)
    # Warp's sparse extractor has no edge margin, so a positive one takes the dense path below.
    if (
        field is None
        and not precise
        and edge_margin == 0.0
        and n_nodes >= _SPARSE_LEVEL_SET_FROM_NODES
        and _is_closed_and_consistent(vertices, faces)
    ):
        mesh = wp.Mesh(
            points=vertices, indices=faces, support_winding_number=sign_mode == "winding"
        )

        def signed_distance(points: wp.array[wp.vec3]) -> wp.array[wp.float32]:
            return od.proximity.signed_distance_on_mesh(
                vertices, faces, points, sign_mode=sign_mode, mesh=mesh
            )

        # Typed as a union with the ``return_stats=True`` triple, which is not asked for here.
        return cast(
            "tuple[wp.array[wp.vec3], wp.array[wp.int32]]",
            sparse_marching_cubes(
                signed_distance,
                *shape,
                lower=lower,
                upper=upper,
                threshold=iso,
                device=vertices.device,
            ),
        )

    if not precise:
        if field is None:
            field = mesh_lattice_signed_distance(vertices, faces, shape, (lower, upper), sign_mode)
        return od.levelset.marching_cubes(field, iso, bounds=bounds, edge_margin=edge_margin)
    # The ``float64`` band reads only closest points, which need no winding-number support.
    mesh = wp.Mesh(
        points=vertices,
        indices=faces,
        support_winding_number=field is None and sign_mode == "winding",
    )
    if field is None:
        field = lattice_signed_distance(mesh, shape, (lower, upper), sign_mode)
    # ``field`` in ``float64``, exact at every node an edge crossing ``iso`` can end at. A node is
    # in doubt within a tenth of the shortest lattice edge of ``iso``: the ``float32`` field is off
    # by the closest-point query's error, a few ``1e-5`` of the mesh's extent on a needle at worst,
    # and its lattice by a ``float32`` rounding of each node, both far under any edge the lattice
    # can resolve a surface with.
    lower_np = np.asarray(bounds[0], dtype=np.float64)
    upper_np = np.asarray(bounds[1], dtype=np.float64)
    step_np = (upper_np - lower_np) / (np.asarray(shape, dtype=np.float64) - 1.0)
    doubt = 0.1 * float(step_np.min())
    precise_field = odt.empty_3d(shape, wp.float64, device=field.device)
    _launch.launch(
        kernel_levelset.float64_band_field,
        dim=shape,
        inputs=[
            mesh.id,
            # Only the nodes about ``iso`` search.
            point_tree(mesh, field.size // 16),
            field,
            wp.float64(iso),
            wp.float64(doubt),
            wp.vec3d(*lower_np.tolist()),
            wp.vec3d(*step_np.tolist()),
        ],
        outputs=[precise_field],
        device=field.device,
    )
    return od.levelset.marching_cubes(precise_field, iso, bounds=bounds, edge_margin=edge_margin)


def _winding_band_field(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    iso: float,
    shape: tuple[int, int, int],
    bounds: tuple[wp.vec3, wp.vec3],
) -> odt.Array3dFloat32 | None:
    """
    Return the winding-signed distance lattice as marching cubes reads it at ``iso``, or ``None``.

    Equal to ``proximity.signed_distance_on_mesh(sign_mode="winding")`` on every node an edge
    crossing ``iso`` ends at, and on the same side of ``iso`` everywhere else; ``kernels/
    levelset.py``'s header has the method. ``None`` when the boundary is too large for the cone
    evaluation or the lattice has no extent on an axis, for the caller to sample every node.
    """
    device = vertices.device
    n_faces = faces.size // 3
    lower, upper = bounds
    lower_f, upper_f = odt.vec3_floats(lower), odt.vec3_floats(upper)
    steps = [(upper_f[axis] - lower_f[axis]) / float(shape[axis] - 1) for axis in range(3)]
    if min(steps) <= 0.0:
        return None
    chain = _boundary_chain(faces, vertices.size)
    n_chain_edges = int(chain.shape[0])
    if 2 * n_chain_edges > n_faces or math.prod(shape) * n_chain_edges > _MAX_CONE_WORK:
        return None
    labels, sorted_keys, order, starts, radius = _cone_components(vertices, chain)
    members, group_spheres, group_terms = _cone_groups(
        vertices, sorted_keys, starts, radius, bounds
    )

    # A search capped one cell diagonal past ``|iso|`` reaches every node an edge crossing ``iso``
    # can end at; the margin covers the rounding of the distances against the cap.
    diagonal = math.sqrt(sum(step * step for step in steps))
    scale = max(abs(component) for component in (*lower_f, *upper_f))
    rounding = 64.0 * float(np.spacing(np.float32(scale)))
    cap = abs(iso) + 1.01 * diagonal + rounding
    # The lattice is ``voxels.grid_points(shape, bounds=bounds)``'s, its node 0 and spacing passed
    # rather than its positions: every kernel below forms a node's position in-thread.
    step = wp.vec3(*steps)
    # The capped distances and the winding numbers in one allocation (the field, which outlives
    # them, has its own), and the zeroed crossing counts, ambiguity marks and the two undecided
    # counters in another.
    n_nodes = math.prod(shape)
    lattices = _launch.empty(2 * n_nodes, dtype=wp.float32, device=device)
    distance, winding = (
        odt.as_array3d(
            _launch.view(lattices, t * n_nodes, (t + 1) * n_nodes).reshape(shape), wp.float32
        )
        for t in range(2)
    )
    zeroed = _launch.zeros(3 * n_nodes + 2, dtype=wp.int32, device=device)
    runs_shape = (shape[0], shape[1], shape[2] * kernel_proximity.RUN_FACES)
    mesh, runs = None, None
    if lattice_searches_runs(n_nodes, n_faces, device, capped=True):
        runs = face_runs(vertices, faces)
        _launch.launch(
            kernel_levelset.capped_distance_in_runs,
            dim=runs_shape,
            inputs=[vertices, faces, *runs, lower, step, wp.float32(cap), distance],
            device=device,
        )
    else:
        mesh = wp.Mesh(points=vertices, indices=faces)
        # Few nodes take a warp's lanes each (``dragon`` and ``lucy`` at 64 cells a diagonal, eight
        # against one: 0.72-0.91x); from 300 000 nodes they lose, but for two on a large tree
        # (0.82x).
        threads = _launch.WALK_THREADS
        if n_nodes < _launch.LARGE_TREE_MIN_WALKS:
            threads = _CAPPED_THREADS_FEW_NODES
        elif n_faces >= _launch.LARGE_TREE_ITEMS:
            threads = 2 * n_nodes
        lanes = _launch.walk_lanes(n_nodes, device, threads, tree_items=n_faces)
        _launch.launch(
            kernel_levelset.capped_distance,
            dim=kernel_array.lattice_brick_dims(shape, lanes),
            inputs=[
                mesh.id,
                # Most nodes are past the cap and stop near the root.
                point_tree(mesh, n_nodes // 8),
                lower,
                step,
                wp.float32(cap),
                wp.int32(lanes),
                distance,
            ],
            device=device,
        )

    # The column counts along z and, as their cross-check, along x: ``crossings[0]`` and
    # ``crossings[1]``, each kernel below covering both directions in one launch.
    inv_step = wp.vec3(*(1.0 / step for step in steps))
    crossings = _launch.view(zeroed, 0, 2 * n_nodes).reshape((2, *shape))
    ambiguous = _launch.view(zeroed, 2 * n_nodes, 3 * n_nodes).reshape(shape)
    _launch.launch(
        kernel_levelset.rasterize_face_crossings,
        dim=(2, n_faces),
        inputs=[vertices, faces, lower, inv_step, crossings, ambiguous],
        device=device,
    )
    if chain.shape[0] > 0:
        _launch.launch(
            kernel_levelset.rasterize_cone_crossings,
            dim=(2, chain.shape[0]),
            inputs=[vertices, chain, labels, lower, inv_step, crossings, ambiguous],
            device=device,
        )
    _launch.launch(
        kernel_levelset.column_suffix_sums,
        dim=(2, max(shape[0], shape[1]), max(shape[1], shape[2])),
        inputs=[crossings],
        device=device,
    )

    # Each node's undecided slot rides in its ambiguity mark, which the winding pass reads at that
    # node alone, before writing the slot, and nothing reads after it; the undecided nodes'
    # positions take their own allocation.
    slots = odt.as_array3d(ambiguous, wp.int32)
    undecided = _launch.empty(_EXACT_WINDING_CAPACITY, dtype=wp.vec3, device=device)
    counts = _launch.view(zeroed, 3 * n_nodes, 3 * n_nodes + 2)
    _launch.launch(
        kernel_levelset.LATTICE_WINDING_NUMBERS[members.size > 0],
        dim=shape,
        inputs=[
            lower,
            step,
            odt.as_dense(crossings[0]),
            odt.as_dense(crossings[1]),
            ambiguous,
            distance,
            vertices,
            chain,
            order,
            sorted_keys,
            starts,
            radius,
            members,
            group_spheres,
            group_terms,
            wp.float32(_WINDING_UNDECIDED_DELTA),
            wp.float32(abs(iso) - 1.01 * diagonal - rounding),
            wp.float32(rounding),
            winding,
            slots,
            undecided,
            counts,
        ],
        device=device,
    )
    # Whether any node is in doubt, and whether any is near 1/2, decide whether a second pass and
    # Warp's solid-angle BVH are needed at all, which the host has to know to launch them.
    n_undecided, n_near_half = (int(n) for n in read_values(counts, 0, 2))
    if n_undecided > 0:
        _settle_undecided_winding(
            vertices,
            faces,
            (lower, step),
            undecided,
            (n_undecided, n_near_half),
            winding,
            slots,
            counts,
        )

    field = odt.empty_3d(shape, wp.float32, device=device)
    resolved = [lower, step, wp.float32(cap), wp.float32(iso), distance, winding, field]
    if runs is not None:
        _launch.launch(
            kernel_levelset.resolve_crossing_endpoints_in_runs,
            dim=runs_shape,
            inputs=[vertices, faces, *runs, *resolved],
            device=device,
        )
        return field
    assert mesh is not None
    _launch.launch(
        kernel_levelset.resolve_crossing_endpoints,
        dim=shape,
        inputs=[mesh.id, *resolved],
        device=device,
    )
    return field


def _boundary_chain(faces: wp.array[wp.int32], n_vertices: int) -> odt.Array2dInt32:
    """
    Return the ``(m, 2)`` boundary 1-chain of the faces.

    Each edge whose halfedges do not cancel, repeated by its net multiplicity and directed the way
    its net runs. Empty for a closed, consistently wound surface; an edge two faces traverse the
    same way appears twice.
    """
    device = faces.device
    n_halfedges = faces.size // 3 * 3
    mates = od.halfedge.halfedge_mates(faces, n_vertices)
    # The net multiplicities and the total-terminated offsets, both zeroed, in one allocation.
    net, offsets = _launch.carve(wp.int32, [n_halfedges, n_halfedges + 1], device, zeroed=True)
    _launch.launch(
        kernel_levelset.boundary_chain_multiplicity,
        dim=n_halfedges,
        inputs=[faces, mates, net],
        device=device,
    )
    # The counts go straight into the tail of the total-terminated offsets, scanned in place there
    # (``array.counts_to_offsets`` without its own counts buffer).
    tail = _launch.view(offsets, 1, n_halfedges + 1)
    _launch.launch(
        kernel_levelset.boundary_chain_counts, dim=n_halfedges, inputs=[net, tail], device=device
    )
    # The chain's length sizes it.
    total = scan_count(tail)
    chain = odt.empty_2d((total, 2), wp.int32, device=device)
    if total > 0:
        _launch.launch(
            kernel_levelset.emit_boundary_chain,
            dim=n_halfedges,
            inputs=[faces, net, offsets, chain],
            device=device,
        )
    return chain


def _cone_components(
    vertices: wp.array[wp.vec3], chain: odt.Array2dInt32
) -> tuple[
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.float32],
]:
    """
    Group the chain into connected boundary components, each closed by its own cone.

    Returns ``(labels, sorted_keys, order, starts, radius)``: ``labels`` the smallest vertex of each
    vertex's component (the apex of its cone), the chain edges in component order as
    ``chain[order[t]]`` with ``sorted_keys[t]`` their apex, ``starts`` the total-terminated offsets
    of each component's run, and ``radius`` a ball about each apex holding its cone.
    """
    device = vertices.device
    m = int(chain.shape[0])
    if m == 0:
        empty = _launch.empty(0, dtype=wp.int32, device=device)
        return (
            empty,
            empty,
            empty,
            _launch.zeros(1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
        )
    labels = od.graph.connected_component_labels_from_edges(
        chain, node_count=vertices.size, validate=False
    )
    # The keys and the identity payload go straight into the sort's double-width buffers, and the
    # sort orders only the bits a vertex index can set. The run-start flags then reuse the payload's
    # upper half, which is sort scratch and free once the sort has run.
    keys_buffer, order_buffer = _launch.sort_buffers(m, wp.int32, device)
    _launch.launch(
        kernel_levelset.cone_component_keys,
        dim=m,
        inputs=[chain, labels],
        outputs=[keys_buffer, order_buffer],
        device=device,
    )
    sorted_keys, order = od.array.sort_and_argsort_in_place(
        keys_buffer, order_buffer, end_bit=_launch.key_bits(vertices.size)
    )
    flags = odt.as_dense(order_buffer[m:])
    _launch.launch(
        kernel_grouping.MARK_SORTED_RUN_STARTS[wp.int32],
        dim=m,
        inputs=[sorted_keys, flags],
        device=device,
    )
    # The run starts are compacted straight into the offsets they begin: the flags are scanned in
    # place (sort scratch, as above), and their total, the component count, sizes the cone tables.
    n_components = scan_count(flags)
    starts = _launch.full(n_components + 1, m, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_scatter.scatter_index_where_scanned, dim=m, inputs=[flags, starts], device=device
    )
    radius = _launch.empty(n_components, dtype=wp.float32, device=device)
    _launch.launch_tiled(
        kernel_levelset.cone_bounds,
        dim=[n_components],
        inputs=[vertices, chain, order, sorted_keys, starts, radius],
        device=device,
    )
    return labels, sorted_keys, order, starts, radius


def _cone_groups(
    vertices: wp.array[wp.vec3],
    sorted_keys: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    radius: wp.array[wp.float32],
    bounds: tuple[wp.vec3, wp.vec3],
) -> tuple[wp.array[wp.int32], wp.array[wp.vec4], wp.array[wp.vec2]]:
    """
    Group many boundary components spatially, so a lattice node bounds a far group at once.

    Returns ``(members, spheres, terms)``: the components sorted along a Hilbert curve by apex,
    each run of ``kernels/levelset.CONE_GROUP_SIZE`` a group, with a sphere holding its apexes and
    its members' summed squared and largest radii (``kernels/levelset.cone_group_bound``). All
    three empty below ``_CONE_GROUPS_FROM`` components, where the lattice walks every component.
    """
    device = vertices.device
    n_components = starts.size - 1
    if n_components < _CONE_GROUPS_FROM:
        return (
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.vec4, device=device),
            _launch.empty(0, dtype=wp.vec2, device=device),
        )
    lower_f, upper_f = odt.vec3_floats(bounds[0]), odt.vec3_floats(bounds[1])
    inv_extent = wp.vec3(
        *(1023.0 / max(upper_f[axis] - lower_f[axis], 1.0e-30) for axis in range(3))
    )
    keys_buffer, order_buffer = _launch.sort_buffers(n_components, wp.int32, device)
    _launch.launch(
        kernel_levelset.cone_group_keys,
        dim=n_components,
        inputs=[vertices, sorted_keys, starts, bounds[0], inv_extent],
        outputs=[keys_buffer, order_buffer],
        device=device,
    )
    _keys, members = od.array.sort_and_argsort_in_place(keys_buffer, order_buffer, end_bit=30)
    n_groups = -(-n_components // kernel_levelset.CONE_GROUP_SIZE)
    spheres = _launch.empty(n_groups, dtype=wp.vec4, device=device)
    terms = _launch.empty(n_groups, dtype=wp.vec2, device=device)
    _launch.launch(
        kernel_levelset.cone_group_spheres,
        dim=n_groups,
        inputs=[vertices, sorted_keys, starts, radius, members],
        outputs=[spheres, terms],
        device=device,
    )
    return members, spheres, terms


def _settle_undecided_winding(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lattice: tuple[wp.vec3, wp.vec3],
    undecided: wp.array[wp.vec3],
    undecided_counts: tuple[int, int],
    winding: odt.Array3dFloat32,
    slots: wp.array[wp.int32, Literal[3]],
    counts: wp.array[wp.int32],
) -> None:
    """
    Give every node in doubt the sign Warp's own winding number gives it, in place.

    The exact winding number, summed over every face with Warp's per-triangle solid angle, settles
    a node unless it too lies within the margin of 1/2; only those, or all of them when they are
    too many to sum, are evaluated by Warp itself, which needs its solid-angle BVH. The sum is only
    a way of not building that BVH, so it is skipped when a node near 1/2 on the lattice already
    needs it (``undecided_counts``' second, ``kernels/levelset.LATTICE_WINDING_NUMBERS``): Warp's
    sign is the one the sum stands in for. ``lattice`` is the ``(lower, step)`` pair the nodes'
    positions are formed from.
    """
    device = vertices.device
    n_faces = faces.size // 3
    n_undecided, n_near_half = undecided_counts
    n_warp = n_undecided
    if (
        n_near_half == 0
        and n_undecided <= _EXACT_WINDING_CAPACITY
        and n_undecided * n_faces <= _EXACT_WINDING_WORK
    ):
        exact = _launch.zeros(n_undecided, dtype=wp.float32, device=device)
        n_slices = max(1, min(n_faces, (1 << 20) // n_undecided))
        _launch.launch(
            kernel_levelset.exact_winding_slices,
            dim=(n_undecided, n_slices),
            inputs=[vertices, faces, undecided[:n_undecided], wp.int32(n_slices), exact],
            device=device,
        )
        _launch.launch(
            kernel_levelset.take_exact_winding,
            dim=tuple(int(n) for n in winding.shape),
            inputs=[exact, wp.float32(_WINDING_UNDECIDED_DELTA), winding, slots, counts[1:]],
            device=device,
        )
        # Whether Warp's BVH must be built at all.
        n_warp = int(read_scalar(counts, 1))
    if n_warp > 0:
        winding_mesh = wp.Mesh(points=vertices, indices=faces, support_winding_number=True)
        _launch.launch(
            kernel_levelset.warp_winding_sign,
            dim=tuple(int(n) for n in winding.shape),
            inputs=[winding_mesh.id, *lattice, slots, winding],
            device=device,
        )


def _is_closed_and_consistent(vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]) -> bool:
    """Whether every edge has exactly two faces that traverse it in opposite directions."""
    # One pairing serves both tests: the mates carry each edge's share count as well as its partner.
    # Winding first, and an inconsistent input stops there.
    mates = od.halfedge.halfedge_mates(faces, vertices.size)
    return od.validation.is_winding_consistent(faces, mates=mates) and (
        od.validation.is_edge_manifold(faces, allow_boundary_edges=False, mates=mates)
    )


def thicken_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    thickness: float,
    *,
    outside: float = 0.0,
    mates: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Turn a surface into a solid shell of given thickness, keeping the input's triangulation.

    The counterpart of [`offset_mesh`][ordito.levelset.offset_mesh] for the case where the answer
    should still be *this* mesh: every vertex is displaced along its own angle-weighted normal, a
    reversed copy of the surface becomes the shell's other side, and the two are joined along every
    boundary edge by a quad band. So the output is the input's connectivity twice over plus the band
    -- ``2 * n_faces + 2 * n_boundary_edges`` triangles -- and a per-vertex attribute follows
    through by duplication, which no resampled offset allows.

    On a **closed** surface there is no boundary to band, so the result is two nested shells: a
    solid with a cavity, which is what thickening a closed surface means.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer, consistently wound. The
        winding is what decides which side is "outside", so an inconsistent input gives a shell
        turned inside out in places -- run
        [`ordito.repair.make_winding_consistent`][ordito.repair.make_winding_consistent] first.
    thickness
        Distance the shell extends **inward**, opposite the vertex normals. Must be positive.
    outside
        Distance the shell also extends outward, so the input surface ends up ``outside`` in from
        the outer face. Zero (the default) leaves the input surface as the outer face exactly.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the rim search reads rather than pairing the halfedges again. Trusted, not checked.

    Returns
    -------
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
        ``(2 * n_vertices,)`` vertices and ``(3 * k,)`` faces on ``vertices.device``,
        ``k = 2 * n_faces + 2 * n_boundary_edges`` triangles. The vertices hold the outward layer
        first, then the inward one, so input vertex ``v`` is at ``v`` and at ``v + n_vertices``.

    Raises
    ------
    ValueError
        If ``thickness`` is not positive, ``outside`` is negative, or ``faces`` is empty.
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    Notes
    -----
    **It can self-intersect, and it does not check.** Displacing along vertex normals folds the
    surface wherever ``thickness`` exceeds the local radius of curvature -- the inward layer of a
    tube thickened past its own radius passes through itself -- and no per-vertex method avoids
    that.
    The condition is exactly
    [`ordito.validation.face_self_intersecting_mask`][ordito.validation.face_self_intersecting_mask],
    so it is detectable in one call; where it happens, the operation wanted is a level-set
    [`offset_mesh`][ordito.levelset.offset_mesh], which cannot self-intersect by construction. Not
    guarding is deliberate: the guard would be a whole-mesh intersection test on every call, and the
    caller who needs it can run the one that names the faces.

    The normals are **angle-weighted** (the pseudonormal), which is the weighting that makes the
    displacement independent of how the incident triangles happen to be subdivided;
    [`ordito.normals`][ordito.normals] documents the three choices.

    See Also
    --------
    [`offset_mesh`][ordito.levelset.offset_mesh]
        The resampling offset, for a shell that must not self-intersect.
    [`normals.vertex_normals`][ordito.normals.vertex_normals] at `weighting="angle"`
        The displacement direction.
    [`ordito.boundary.oriented_boundary_edges`][ordito.boundary.oriented_boundary_edges]
        Where the band's orientation comes from.

    Examples
    --------
    A 5 x 5 vertex grid becomes a closed slab: two copies of its 32 triangles and a band of two
    triangles over each of its 16 boundary edges:

    ```python
    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    shell_vertices, shell_faces = od.levelset.thicken_mesh(vertices, faces, 0.05)
    print(shell_vertices.shape)  # (50,)
    print(shell_faces.size // 3)  # 96
    print(od.validation.is_watertight(shell_vertices, shell_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    if thickness <= 0.0:
        raise ValueError("thickness must be positive")
    if outside < 0.0:
        raise ValueError("outside must be non-negative")
    if faces.size == 0:
        raise ValueError("thicken_mesh needs at least one face")

    device = vertices.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    # ``vertex_normals(weighting="angle")`` with nothing precomputed is one angle-weighted scatter
    # (by the deterministic setting) and one normalizing pass; the pass is folded into the shell
    # kernel, which normalizes each vertex's sum as it displaces it.
    normal_sums, normal_pass = scatter_normal_sums(
        n_vertices,
        faces,
        kernel_normals.SCATTER_ANGLE_WEIGHTED_NORMALS[False, False][wp.float64],
        [vertices, faces, None, None],
    )
    rim = od.boundary.oriented_boundary_edges(vertices, faces, mates=mates)
    n_rim = int(rim.shape[0])

    out_vertices = _launch.empty(2 * n_vertices, dtype=wp.vec3, device=device)
    out_faces = _launch.empty(3 * (2 * n_faces + 2 * n_rim), dtype=wp.int32, device=device)
    _launch.launch(
        kernel_levelset.shell_mesh,
        dim=n_vertices + n_faces + n_rim,
        inputs=[
            vertices,
            normal_sums,
            normal_pass,
            wp.float32(outside),
            wp.float32(thickness),
            faces,
            rim,
        ],
        outputs=[out_vertices, out_faces],
        device=device,
    )
    return out_vertices, out_faces


def function_level_set(
    sdf: Callable[[wp.vec3d], wp.float64],
    bounds: Sequence[float],
    edge_length: float,
    level: float = 0.0,
    tolerance: float = -1.0,
    *,
    device: wp.DeviceLike = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Return the closed surface where a signed distance function crosses ``level``, as a solid.

    The function is sampled on a body-centred cubic grid over ``bounds`` (two cubic grids, one
    shifted by half a cell) and the surface is cut out of its tetrahedra; grid points near the
    surface snap onto it, which keeps short edges from forming. The function is positive inside.
    The result is closed where it reaches the box: the box's faces cap it.

    Parameters
    ----------
    sdf
        A ``@wp.func`` (or Warp builtin) taking a ``wp.vec3d`` point and returning its
        ``wp.float64`` value, positive inside. It need not be a true distance, nor continuous.
    bounds
        ``(6,)`` the box sampled: its lower corner, then its upper corner. A box flat along an
        axis, or the bounds of nothing (``inf`` three times, then ``-inf`` three times), gives
        an empty result.
    edge_length
        The grid spacing to aim for, and about the longest edge of the result. An axis shorter
        than it still takes one grid interval.
    level
        The value whose surface is extracted: positive insets the surface, negative outsets it.
    tolerance
        How far a vertex may lie from the true surface, refined by root finding along its grid
        edge; zero or negative interpolates linearly between the two grid values.
    device
        Where to sample and build; the default device if not given.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices,)`` the surface's vertices.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` outward-wound triangles; empty where the function never crosses
        ``level`` in the box.

    Raises
    ------
    ValueError
        If ``edge_length`` is not positive and finite, or ``bounds`` is not six finite values
        with the upper corner not below the lower one (the bounds of nothing aside), or the grid
        is too large to index.

    See Also
    --------
    [`levelset.marching_cubes`][ordito.levelset.marching_cubes]

    Notes
    -----
    Manifold's ``Manifold.level_set``: the same vertices and triangles in the same order. Each
    new function compiles its own kernels on first use.

    Examples
    --------
    Any ``@wp.func`` of a point serves; here the builtin ``wp.length``, positive away from the
    origin, at level one: what is inside is the box less the unit ball, a cavity.

    ```python
    import warp as wp

    import ordito as od

    bounds = [-1.5, -1.5, -1.5, 1.5, 1.5, 1.5]
    vertices, faces = od.levelset.function_level_set(wp.length, bounds, 0.25, 1.0)
    print(len(od.combine.split(vertices, faces)))  # 2
    ```
    """
    device = wp.get_device(device)
    box = [float(x) for x in bounds]
    edge = float(edge_length)
    if not (edge > 0.0 and math.isfinite(edge)):
        raise ValueError(f"edge_length must be positive and finite, got {edge_length}")
    # The bounds of nothing (every lower coordinate infinite, every upper one minus infinite).
    if box == [math.inf] * 3 + [-math.inf] * 3:
        return mesh_from_solid(empty_solid(device), device)
    if len(box) != 6 or not all(math.isfinite(x) for x in box):
        raise ValueError("bounds must be six finite values: lower corner, then upper corner")
    if any(box[3 + k] < box[k] for k in range(3)):
        raise ValueError("bounds' upper corner must not lie below its lower corner")
    # The grid, sized as ``CreateLevelSet`` sizes it, in its ``float64`` operation order.
    dim = [box[3 + k] - box[k] for k in range(3)]
    size_d = [d / edge + 1.0 for d in dim]
    if max(size_d) > (1 << 28):
        raise ValueError("the grid is too large: raise edge_length or shrink bounds")
    # A flat box holds no volume, so no surface; any other axis keeps both of its ends.
    if min(dim) == 0.0:
        return mesh_from_solid(empty_solid(device), device)
    size = tuple(max(int(x), 2) for x in size_d)
    spacing = tuple(dim[k] / float(size[k] - 1) for k in range(3))
    pw = tuple(_ceil_log2(n + 2 + 1) for n in size)
    if 1 + sum(pw) + 3 > 64 or 1 + sum(pw) > 30:
        raise ValueError("the grid is too large to index: raise edge_length or shrink bounds")
    grid = _LevelSetGrid(
        (box[0], box[1], box[2]),
        (spacing[0], spacing[1], spacing[2]),
        (size[0], size[1], size[2]),
        (pw[0], pw[1], pw[2]),
        _level_set_encode((size[0] + 2, size[1] + 2, size[2] + 2, 1), pw),
        _level_set_encode((size[0], size[1], size[2], 1), pw),
    )
    solid = _solid_level_set(sdf, grid, float(level), float(tolerance), device)
    return mesh_from_solid(solid, device)


class _LevelSetGrid(NamedTuple):
    """``CreateLevelSet``'s grid: origin, spacing, size, the index fields' bits and extents."""

    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    size: tuple[int, int, int]
    pw: tuple[int, int, int]
    max_index: int
    n_points: int


def _ceil_log2(value: int) -> int:
    """``CeilLog2``: the bits of ``value - 1``, zero up to one."""
    return 0 if value <= 1 else (value - 1).bit_length()


def _level_set_encode(p: tuple[int, int, int, int], pw: tuple[int, ...]) -> int:
    """``EncodeIndex`` on the host, for non-negative coordinates."""
    return p[3] | p[2] << 1 | p[1] << (1 + pw[2]) | p[0] << (1 + pw[2] + pw[1])


def _solid_level_set(
    sdf: Callable[[wp.vec3d], wp.float64],
    grid: _LevelSetGrid,
    level: float,
    tolerance: float,
    device: wp.Device,
) -> Solid:
    """``CreateLevelSet``: sample, find the near-surface points, build, then finish the solid."""
    voxels_kernel, near_kernel, edge_kernel = (
        cast(odt.Kernel, k) for k in kernel_levelset.level_set_kernels(sdf)
    )
    tol = tolerance if tolerance > 0 else math.inf
    origin = wp.vec3d(*grid.origin)
    spacing = wp.vec3d(*grid.spacing)
    size = wp.vec3i(*grid.size)
    pw = wp.vec3i(*grid.pw)
    voxels = _launch.empty(grid.max_index, dtype=wp.float64, device=device)
    _launch.launch(
        voxels_kernel,
        dim=grid.max_index,
        inputs=[origin, spacing, size, pw, level],
        outputs=[voxels],
        device=device,
    )
    m = grid.n_points
    keep_offsets, keep = offsets_buffer(m, device)
    moved_dense = _launch.empty(m, dtype=wp.int32, device=device)
    moved_pos_dense = _launch.empty(m, dtype=wp.vec3d, device=device)
    mask = _launch.empty(m, dtype=wp.int32, device=device)
    _launch.launch(
        near_kernel,
        dim=m,
        inputs=[voxels, origin, spacing, size, pw, level, tol],
        outputs=[keep, moved_dense, moved_pos_dense, mask],
        device=device,
    )
    n_entries = scan_count(keep)
    if n_entries == 0:
        return empty_solid(device)
    entry_keys = _launch.empty(n_entries, dtype=wp.uint64, device=device)
    moved_offsets, moved_flags = offsets_buffer(n_entries, device)
    edge_verts = _launch.empty(7 * n_entries, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_levelset.level_set_entries,
        dim=m,
        inputs=[keep_offsets, moved_dense, mask],
        outputs=[entry_keys, moved_flags, edge_verts],
        device=device,
    )
    n_moved = scan_count(moved_flags)
    entry_moved = _launch.empty(n_entries, dtype=wp.int32, device=device)
    entry_distance = _launch.empty(n_entries, dtype=wp.float64, device=device)
    moved_positions = _launch.empty(max(n_moved, 1), dtype=wp.vec3d, device=device)
    moved_keys = _launch.empty(max(n_moved, 1), dtype=wp.uint64, device=device)
    _launch.launch(
        kernel_levelset.level_set_number_moved,
        dim=n_entries,
        inputs=[moved_offsets, entry_keys, voxels, pw, moved_pos_dense],
        outputs=[entry_moved, entry_distance, edge_verts, moved_positions, moved_keys],
        device=device,
    )
    table_size = _level_set_table_size(grid, n_entries, moved_offsets, moved_positions)
    keys = _launch.full(table_size, 0xFFFFFFFFFFFFFFFF, dtype=wp.uint64, device=device)
    slot_entry = _launch.full(table_size, -1, dtype=wp.int32, device=device)
    # The table is filled in one thread in index order, as Manifold's serial loop fills it.
    insert_inputs: list[object] = [entry_keys, n_entries, table_size]
    if device.is_cpu:
        _launch.launch(
            kernel_levelset.level_set_insert,
            dim=1,
            inputs=insert_inputs,
            outputs=[keys, slot_entry],
            device=device,
        )
    else:
        launch_on_host(kernel_levelset.level_set_insert, insert_inputs, [keys, slot_entry])
    vert_offsets, vert_counts = offsets_buffer(table_size, device)
    _launch.launch(
        kernel_levelset.level_set_count_verts,
        dim=table_size,
        inputs=[voxels, keys, slot_entry, entry_keys, entry_distance, entry_moved, pw],
        outputs=[vert_counts],
        device=device,
    )
    n_edge = scan_count(vert_counts)
    n_vertices = n_moved + n_edge
    positions = _launch.empty(max(n_vertices, 1), dtype=wp.vec3d, device=device)
    vertex_keys = _launch.empty(max(n_vertices, 1), dtype=wp.uint64, device=device)
    if n_moved > 0:
        _launch.copy(positions, moved_positions, count=n_moved)
        _launch.copy(vertex_keys, moved_keys, count=n_moved)
    _launch.launch(
        edge_kernel,
        dim=table_size,
        inputs=[
            voxels,
            keys,
            slot_entry,
            entry_keys,
            entry_distance,
            entry_moved,
            vert_offsets,
            n_moved,
            origin,
            spacing,
            size,
            pw,
            level,
            tol,
        ],
        outputs=[edge_verts, positions, vertex_keys],
        device=device,
    )
    tri_offsets, tri_counts = offsets_buffer(table_size, device)
    scratch_tris = _launch.empty(1, dtype=wp.vec3i, device=device)
    table = [keys, slot_entry, entry_keys, entry_distance, edge_verts, pw]
    _launch.launch(
        kernel_levelset.level_set_count_tris,
        dim=table_size,
        inputs=[*table, scratch_tris],
        outputs=[tri_counts],
        device=device,
    )
    n_tris = scan_count(tri_counts)
    if n_tris == 0:
        return empty_solid(device)
    tris = _launch.empty(n_tris, dtype=wp.vec3i, device=device)
    _launch.launch(
        kernel_levelset.level_set_write_tris,
        dim=table_size,
        inputs=[*table, tri_offsets],
        outputs=[tris],
        device=device,
    )
    return _level_set_solid(
        _launch.view(positions, 0, n_vertices),
        _launch.view(vertex_keys, 0, n_vertices),
        tris,
        device,
    )


def _level_set_table_size(
    grid: _LevelSetGrid,
    n_entries: int,
    moved_offsets: wp.array[wp.int32],
    moved_positions: wp.array[wp.vec3d],
) -> int:
    """
    Return the hash table's size once Manifold's serial loop stops overflowing it.

    It starts from the voxel count, and each overflow (the loop stops inserting once more than
    half the slots are full) rescales it by how far through the grid the last snapped vertex
    then was, or doubles it.
    """
    dense = 2 * grid.max_index
    sparse = int(10 * math.sqrt(float(grid.max_index)))
    requested = max(1, min(dense, sparse))
    size = 1 << _ceil_log2(requested)
    while 2 * n_entries > size:
        cut = size // 2 + 1
        # Host readback: the snapped vertices among the points inserted before the overflow.
        n_moved = int(read_values(moved_offsets, cut, 1)[0])
        ratio = math.inf
        if n_moved > 0:
            last = read_values(moved_positions, n_moved - 1, 1)[0]
            cell = tuple(int((float(last[k]) - grid.origin[k]) / grid.spacing[k]) for k in range(3))
            last_index = _level_set_encode((cell[0], cell[1], cell[2], 1), grid.pw)
            ratio = grid.max_index / last_index if last_index > 0 else math.inf
        requested = requested * 2 if ratio > 1000 else int(requested * ratio)
        size = 1 << _ceil_log2(requested)
    return size


def _level_set_solid(
    positions: wp.array[wp.vec3d],
    vertex_keys: wp.array[wp.uint64],
    tris: wp.array[wp.vec3i],
    device: wp.Device,
) -> Solid:
    """
    Finish the level set's triangles as ``CreateLevelSet`` does.

    The vertices sorted by their keys (grid point, then edge) and the triangles, each turned to
    start at its least vertex, sorted by their vertices, so that the order follows from the
    grid alone; then ``CreateHalfedges`` (opposed triangle pairs dropped, each edge's k-th
    backward halfedge paired with its k-th forward one), ``CleanupTopology`` (pinched vertices
    split, duplicate edges removed), ``RemoveUnreferencedVerts``, then the shape layout.
    """
    # Host readback: the keys' sort and the pairing (a sort of the halfedges' edges) run on the
    # host; the keys are distinct, so no sort needs to be stable.
    new_to_old = np.argsort(read_array(vertex_keys)).astype(np.int32)
    old_to_new = np.empty_like(new_to_old)
    old_to_new[new_to_old] = np.arange(len(new_to_old), dtype=np.int32)
    positions = cast(
        wp.array[wp.vec3d],
        od.array.gather(positions, _launch.array(new_to_old, dtype=wp.int32, device=device)),
    )
    renumbered = old_to_new[read_array(tris).reshape(-1, 3)].astype(np.int64)
    first = np.argmin(renumbered, axis=1)
    rows = np.arange(len(renumbered))[:, None]
    turned = renumbered[rows, (first[:, None] + np.arange(3)) % 3]
    ordered = turned[np.lexsort((turned[:, 2], turned[:, 1], turned[:, 0]))]
    tris_np = _without_opposed_triangles(ordered)
    n_tris = len(tris_np)
    starts = tris_np.reshape(-1)
    ends = tris_np[:, [1, 2, 0]].reshape(-1)
    low = np.minimum(starts, ends)
    high = np.maximum(starts, ends)
    halfedges = np.arange(3 * n_tris)
    forward = starts < ends
    # Each side's halfedges by edge, then by index: one key a halfedge, its edge above its
    # index, sorted as values (no key repeats, so no sort needs to be stable).
    span = int(high.max(initial=0)) + 1
    if span * span * 3 * n_tris < 2**62:
        keys = (low * span + high) * (3 * n_tris) + halfedges
        backward_h = np.sort(keys[~forward]) % (3 * n_tris)
        forward_h = np.sort(keys[forward]) % (3 * n_tris)
    else:
        edge_keys = low * span + high
        backward_h = halfedges[~forward][np.argsort(edge_keys[~forward], kind="stable")]
        forward_h = halfedges[forward][np.argsort(edge_keys[forward], kind="stable")]
    if len(backward_h) != len(forward_h) or not (
        np.array_equal(low[backward_h], low[forward_h])
        and np.array_equal(high[backward_h], high[forward_h])
    ):
        raise ValueError("the level set's triangles do not close: the function is degenerate")
    pair = np.empty(3 * n_tris, dtype=np.int32)
    pair[backward_h] = forward_h
    pair[forward_h] = backward_h
    n_vertices = int(positions.shape[0])
    mesh = halfedge_mesh(n_tris, n_vertices, positions, device)
    _launch.copy(mesh.start, _launch.array(starts.astype(np.int32), dtype=wp.int32, device=device))
    _launch.copy(mesh.pair, _launch.array(pair, dtype=wp.int32, device=device))
    mesh.tri_mesh.zero_()
    mesh.tri_coplanar.zero_()
    mesh.tri_normal.zero_()
    n_h, n_v = simplify_topology(
        mesh, (3 * n_tris, n_vertices), 0, 0.0, 0.0, device, cleanup_only=True
    )
    kept = compacted(mesh, _launch.zeros(n_v, dtype=wp.vec3d, device=device), n_h // 3, n_v)
    if kept is None:
        return empty_solid(device)
    kept_positions, faces = kept[0], kept[1]
    lower, upper = positions_box(kept_positions)
    # A level set's precision is Manifold's default relative one (``CalculateBBox``).
    epsilon = RELATIVE_PRECISION * box_scale(lower, upper)
    return solid_from_positions(
        kept_positions, faces, 0, epsilon, epsilon, lower, upper, "level set", sort_first=True
    )


def _without_opposed_triangles(triangles: np.ndarray) -> np.ndarray:
    """Return the triangles less each pair over the same vertices wound opposite ways."""
    ordered = np.sort(triangles, axis=1)
    n = int(triangles.max()) + 1 if triangles.size else 1
    if n < 2**21:
        keys = (ordered[:, 0] * n + ordered[:, 1]) * n + ordered[:, 2]
    else:
        keys = np.unique(ordered, axis=0, return_inverse=True)[1].reshape(-1)
    # Most level sets have no opposed pair: a sort of the bare keys finds the repeats, and only
    # then do the windings and the stable order of the triangles behind them matter.
    by_value = np.sort(keys)
    if not (by_value[1:] == by_value[:-1]).any():
        return triangles
    # A triangle's winding against its sorted corners: an even rotation of them or not.
    even = (
        (triangles == ordered).all(axis=1)
        | (triangles == np.roll(ordered, 1, axis=1)).all(axis=1)
        | (triangles == np.roll(ordered, 2, axis=1)).all(axis=1)
    )
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    repeated = np.flatnonzero(sorted_keys[1:] == sorted_keys[:-1])
    keep = np.ones(len(triangles), dtype=bool)
    for key in np.unique(sorted_keys[repeated]):
        members = np.sort(
            order[np.searchsorted(sorted_keys, key) : np.searchsorted(sorted_keys, key, "right")]
        )
        positive = members[even[members]]
        negative = members[~even[members]]
        pairs = min(len(positive), len(negative))
        keep[positive[:pairs]] = False
        keep[negative[:pairs]] = False
    return triangles[keep]
