"""
Serial half-edge mesh editing on the host, for the ``method="meshlib"`` hole patching options.

The reference patching that [`holes`][ordito.holes] and
[`smooth_region_boundary`][ordito.smoothing.smooth_region_boundary] reproduce is a chain of
serial decisions -- an interval DP over a rim, a priority queue of edge splits whose ties fall to
edge ids, a fan of Delaunay flips around each new vertex -- whose answer depends on the order the
reference numbers and orients its edges. This module keeps a half-edge structure numbered exactly
as that order: undirected edge ``k`` is the half-edges ``2 k`` and ``2 k + 1``, each record holds
``next`` / ``prev`` around its origin, its origin vertex and its left face, and every operation
(the builder, ``splice``, an edge split or flip, a face deletion) allocates and relinks records in
the same order, so the ids a later tie reads are the ones the reference would read. Arithmetic is
``float32`` in the reference's operation order wherever it rounds.

It is host Python: a split or flip is a dependent pointer walk, so only the builder's corner
numbering and each DP diagonal are batched (NumPy), and the device receives the finished mesh.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Collection, Iterable, Iterator
from typing import Any, NamedTuple

import numpy as np
import warp as wp

# The builder partitions a triangle list into vertex ranges of at most this many triangles a
# part, and at most this many parts, when it holds more than one part's worth.
_TRIANGLES_PER_PART = 32768
_MAX_PARTS = 64


# The slot of ``Topology.counts`` holding each record field's length.
_FIELD_COUNT = {"nxt": 0, "prv": 0, "org": 0, "lft": 0, "edge_per_vertex": 1, "edge_per_face": 2}


# The ``Topology`` field behind each ``kernels/halfedge.HalfEdges`` record.
_RECORD_FIELD = {
    "next": "nxt",
    "prev": "prv",
    "org": "org",
    "left": "lft",
    "edge_per_vertex": "edge_per_vertex",
    "edge_per_face": "edge_per_face",
}


def _host(values: np.ndarray, dtype: type = wp.int32) -> wp.array[Any]:
    """``values`` as a CPU array over the same memory."""
    return wp.array(values, dtype=dtype, device="cpu", copy=False)


class _VertexRows(NamedTuple):
    """
    Each vertex's weights over input vertices, as rows of ``{input vertex: weight}``.

    A vertex below ``n_identity`` is its own input vertex and a later one has no row, unless
    ``replaced`` holds its row. Rows are read and replaced whole, never edited in place.
    """

    n_identity: int
    replaced: dict[int, dict[int, float]]


class Topology:
    """
    A half-edge mesh connectivity whose element ids follow the serial reference allocation.

    Its relinking edits are methods and its walks module functions (``org_ring``, ``left_ring`` and
    the rest). The records are ``int32`` buffers with room to grow, which Python code indexes
    through memoryviews (an index returns a Python ``int``) and the native kernels edit in place
    (``native``), so nothing converts them.

    Attributes
    ----------
    nxt, prv
        Per half-edge, the next / previous half-edge counter-clockwise around its origin.
    org, lft
        Per half-edge, the origin vertex and the left face, ``-1`` when none.
    edge_per_vertex, edge_per_face
        Per vertex / face, one half-edge with that origin / left face, ``-1`` when invalid.
    counts
        How many half-edges, vertices and faces are in use, then the slots a
        ``kernels/holes.SerialMesh`` counts its own state in.
    """

    __slots__ = (
        "_buffers",
        "_counts",
        "_native",
        "counts",
        "edge_per_face",
        "edge_per_vertex",
        "face_source",
        "lft",
        "nxt",
        "org",
        "prv",
        "vertex_rows",
    )

    nxt: memoryview[int]
    prv: memoryview[int]
    org: memoryview[int]
    lft: memoryview[int]
    edge_per_vertex: memoryview[int]
    edge_per_face: memoryview[int]

    def __init__(self, n_half: int = 0, n_vertices: int = 0, n_faces: int = 0) -> None:
        """Hold no element yet, with room for the given numbers of each."""
        self.counts = np.zeros(6, dtype=np.int32)
        self._counts: memoryview[int] = self.counts.data
        self._buffers: dict[str, np.ndarray] = {}
        self._native: Any = None
        # Provenance, when tracked: each vertex's weights over input vertices and each face's
        # input face (``-1`` for none).
        self.vertex_rows: _VertexRows | None = None
        self.face_source: list[int] | None = None
        for name, slot in _FIELD_COUNT.items():
            self._hold(name, np.empty((n_half, n_vertices, n_faces)[slot], dtype=np.int32))

    def _hold(self, name: str, buffer: np.ndarray) -> None:
        self._buffers[name] = buffer
        setattr(self, name, buffer.data)
        self._native = None

    def array(self, name: str) -> np.ndarray:
        """Field ``name`` as an ``int32`` array over its records in use."""
        return self._buffers[name][: self._counts[_FIELD_COUNT[name]]]

    def size(self, name: str) -> int:
        """Length of field ``name``."""
        return self._counts[_FIELD_COUNT[name]]

    def reserve(self, n_half: int = 0, n_vertices: int = 0, n_faces: int = 0) -> None:
        """
        Make room for the given numbers of further elements.

        A field that outgrows its buffer moves to a new one, so a memoryview taken before is stale.
        """
        extra = (n_half, n_vertices, n_faces)
        for name, slot in _FIELD_COUNT.items():
            used = self._counts[slot]
            held = self._buffers[name]
            if used + extra[slot] > held.size:
                grown = np.empty(used + max(extra[slot], used // 2, 16), dtype=np.int32)
                grown[:used] = held[:used]
                self._hold(name, grown)

    def native(self) -> Any:
        """Return the ``kernels/halfedge.HalfEdges`` over this topology's own buffers."""
        if self._native is None:
            from ordito.kernels import halfedge as kernel_halfedge

            records = kernel_halfedge.HalfEdges()
            for record, name in _RECORD_FIELD.items():
                setattr(records, record, _host(self._buffers[name]))
            # Slot 0, the half-edges, is the one ``make_edge`` advances.
            records.count = _host(self.counts)
            self._native = records
        return self._native

    # -- element allocation ------------------------------------------------------------------

    def make_edge(self) -> int:
        """Append one lone undirected edge and return its even half-edge."""
        e = self._counts[0]
        if e + 2 > len(self.nxt):
            self.reserve(n_half=2)
        self._counts[0] = e + 2
        for h in (e, e + 1):
            self.nxt[h] = self.prv[h] = h
            self.org[h] = self.lft[h] = -1
        return e

    def add_vert(self) -> int:
        """Append one vertex id, invalid until an edge takes it as origin."""
        v = self._counts[1]
        if v >= len(self.edge_per_vertex):
            self.reserve(n_vertices=1)
        self._counts[1] = v + 1
        self.edge_per_vertex[v] = -1
        return v

    def add_face(self) -> int:
        """Append one face id, invalid until an edge takes it as left face."""
        f = self._counts[2]
        if f >= len(self.edge_per_face):
            self.reserve(n_faces=1)
        self._counts[2] = f + 1
        self.edge_per_face[f] = -1
        if self.face_source is not None:
            self.face_source.append(-1)
        return f

    # -- linking -----------------------------------------------------------------------------

    def _set_org_ring(self, a: int, v: int) -> None:
        for i in org_ring(self, a):
            self.org[i] = v

    def _set_left_ring(self, a: int, f: int) -> None:
        for i in left_ring(self, a):
            self.lft[i] = f

    def set_org(self, a: int, v: int) -> None:
        """Set the origin of the ring of ``a`` to ``v``, updating both vertices' stored edges."""
        old = self.org[a]
        if v == old:
            return
        self._set_org_ring(a, v)
        if old >= 0:
            self.edge_per_vertex[old] = -1
        if v >= 0:
            self.edge_per_vertex[v] = a

    def set_left(self, a: int, f: int) -> None:
        """Set the left face of the ring of ``a`` to ``f``, updating both faces' stored edges."""
        old = self.lft[a]
        if f == old:
            return
        self._set_left_ring(a, f)
        if old >= 0:
            self.edge_per_face[old] = -1
        if f >= 0:
            self.edge_per_face[f] = a

    def splice(self, a: int, b: int) -> None:
        """Join or split the origin rings (and left rings) of ``a`` and ``b``."""
        if a == b:
            return
        nxt, prv, org, lft = self.nxt, self.prv, self.org, self.lft
        a_next = nxt[a]
        b_next = nxt[b]
        same_org = org[a] == org[b]
        same_left = lft[a] == lft[b]
        if not same_org:
            if org[a] >= 0:
                self._set_org_ring(b, org[a])
            elif org[b] >= 0:
                self._set_org_ring(a, org[b])
        if not same_left:
            if lft[a] >= 0:
                self._set_left_ring(b, lft[a])
            elif lft[b] >= 0:
                self._set_left_ring(a, lft[b])
        nxt[a], nxt[b] = b_next, a_next
        prv[a_next], prv[b_next] = prv[b_next], prv[a_next]
        if same_org and org[b] >= 0:
            self._set_org_ring(b, -1)
            v = org[a]
            if a not in org_ring(self, self.edge_per_vertex[v]):
                self.edge_per_vertex[v] = a
        if same_left and lft[b] >= 0:
            self._set_left_ring(b, -1)
            f = lft[a]
            if a not in left_ring(self, self.edge_per_face[f]):
                self.edge_per_face[f] = a

    # -- editing -----------------------------------------------------------------------------

    def split_edge(self, e: int, region: set[int] | None = None) -> int:
        """
        Split ``e`` at a new vertex and its two triangles each in two.

        Afterwards ``e`` runs from the new vertex to its old destination and the returned
        half-edge from its old origin to the new vertex; a new face cut from one in ``region``
        joins it.
        """
        lf = self.lft[e]
        if lf >= 0:
            self._set_left_ring(e, -1)
        rf = self.lft[e ^ 1]
        if rf >= 0:
            self._set_left_ring(e ^ 1, -1)
        ends = (self.org[e], self.org[e ^ 1])
        e_prev = self.prv[e]
        e_next = self.nxt[e]
        v0 = -1
        if e_prev != e:
            self.splice(e_prev, e)
        else:
            v0 = self.org[e]
            self.set_org(e, -1)
        e0 = self.make_edge()
        self.splice(e, e0 ^ 1)
        if e_prev != e:
            self.splice(e_prev, e0)
        else:
            self.set_org(e0, v0)
        if lf >= 0 and e_next != e:
            el = self.make_edge()
            self.splice(e, el)
            self.splice(e_next ^ 1, el ^ 1)
            new_face = self.add_face()
            self.set_left(el, new_face)
            if region is not None and lf in region:
                region.add(new_face)
            if self.face_source is not None:
                self.face_source[new_face] = self.face_source[lf]
        if rf >= 0 and e_prev != e:
            er = self.make_edge()
            self.splice(e0 ^ 1, er)
            self.splice(self.prv[e_prev ^ 1], er ^ 1)
            new_face = self.add_face()
            self.set_left(er ^ 1, new_face)
            if region is not None and rf in region:
                region.add(new_face)
            if self.face_source is not None:
                self.face_source[new_face] = self.face_source[rf]
        self._set_left_ring(e, lf)
        self._set_left_ring(e ^ 1, rf)
        if lf >= 0:
            self.edge_per_face[lf] = e
        if rf >= 0:
            self.edge_per_face[rf] = e ^ 1
        new_vert = self.add_vert()
        self.set_org(e, new_vert)
        if self.vertex_rows is not None:
            self.vertex_rows.replaced[new_vert] = _midpoint_row(self.vertex_rows, *ends)
        return e0


def _midpoint_row(rows: _VertexRows, o: int, d: int) -> dict[int, float]:
    """Return the row of a vertex placed halfway between vertices ``o`` and ``d``."""
    row: dict[int, float] = {}
    for end in (o, d):
        for v, w in _vertex_row(rows, end).items():
            row[v] = row.get(v, 0.0) + 0.5 * w
    return row


def _vertex_row(rows: _VertexRows, v: int) -> dict[int, float]:
    row = rows.replaced.get(v)
    if row is not None:
        return row
    return {v: 1.0} if v < rows.n_identity else {}


def org_ring(topology: Topology, e: int) -> Iterator[int]:
    """Half-edges leaving ``org(e)``, counter-clockwise from ``e``."""
    nxt = topology.nxt
    i = e
    while True:
        yield i
        i = nxt[i]
        if i == e:
            return


def left_ring(topology: Topology, e: int) -> Iterator[int]:
    """Half-edges around ``left(e)`` from ``e``, each the previous one's successor there."""
    prv = topology.prv
    i = e
    while True:
        yield i
        i = prv[i ^ 1]
        if i == e:
            return


def is_left_tri(topology: Topology, e: int) -> bool:
    """Report whether the left of ``e`` closes after exactly three half-edges."""
    prv = topology.prv
    a = prv[e ^ 1]
    if a == e:
        return False
    b = prv[a ^ 1]
    if b == e:
        return False
    return prv[b ^ 1] == e


def find_edge(topology: Topology, o: int, d: int) -> int:
    """Find a half-edge from ``o`` to ``d`` around ``o`` from its stored edge, else ``-1``."""
    e0 = topology.edge_per_vertex[o] if o < topology.size("edge_per_vertex") else -1
    if e0 < 0:
        return -1
    e = e0
    while True:
        if topology.org[e ^ 1] == d:
            return e
        e = topology.nxt[e]
        if e == e0:
            return -1


def tri_verts(topology: Topology, e: int) -> tuple[int, int, int]:
    """Return the left triangle's vertices of ``e``: ``org(e)``, ``dest(e)``, the third."""
    org = topology.org
    return org[e], org[e ^ 1], org[topology.prv[e ^ 1] ^ 1]


def triangles(topology: Topology) -> np.ndarray:
    """``(n_faces, 3)`` vertex triples of every face id, ``-1`` rows for invalid ones."""
    from ordito.kernels.algorithms import mesh_builder as kernel_mesh_builder

    out = np.empty((topology.size("edge_per_face"), 3), dtype=np.int32)
    if out.size:
        wp.launch(
            kernel_mesh_builder.serial_triangles,
            dim=1,
            inputs=[topology.native()],
            outputs=[_host(out)],
            device="cpu",
        )
    return out


# ---------------------------------------------------------------------------------------------
# Building from a triangle list
# ---------------------------------------------------------------------------------------------


def build(faces: np.ndarray, n_vertices: int, device: wp.DeviceLike = None) -> Topology:
    """
    Build the connectivity of ``(n_faces, 3)`` triangles in the reference numbering.

    From ``_MIN_CORNER_BUILD`` triangles, a manifold triangle list (every edge in at most two
    triangles, opposite ways, and every vertex one fan or at most two open ones) is numbered by
    corners: an edge belongs to the lower of its two corners and edges are numbered in corner
    order, on ``device`` where it is a CUDA one. Anything else is built face by face
    (``_build_face_by_face``).
    """
    tris = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    n_vertices = max(n_vertices, int(tris.max(initial=-1)) + 1)
    if tris.shape[0] == 0:
        return _unlinked(0, n_vertices)
    if tris.shape[0] >= _MIN_CORNER_BUILD:
        built = None
        if device is not None and wp.get_device(device).is_cuda and int(tris.min()) >= 0:
            built = _build_on_device(tris, n_vertices, device)
        if built is None:
            built = _build_by_corners(tris, n_vertices)
        if built is not None:
            return built
    return _build_face_by_face(tris, n_vertices)


# Below this many triangles the face-at-a-time build is the reference's choice.
_MIN_CORNER_BUILD = 8192


def _build_on_device(
    tris: np.ndarray, n_vertices: int, device: wp.DeviceLike
) -> Topology | None:  # cuda only
    """
    Build what ``_build_by_corners`` builds on a CUDA ``device``, and read it back.

    ``None`` when the list is not manifold, repeats a corner, or has a vertex too long for a walk.
    """
    from ordito import _launch

    corners = wp.array(tris.reshape(-1), dtype=wp.int32, device=device)
    built = _records_on_device(corners, n_vertices)
    if built is None:
        return None
    records, n_half = built
    topology = Topology(2 * tris.size, n_vertices, tris.shape[0])
    topology.counts[:3] = n_half, n_vertices, tris.shape[0]
    held = topology.native()
    for name in ("next", "prev", "org", "left", "edge_per_vertex", "edge_per_face"):
        used = topology.size(_RECORD_FIELD[name])
        _launch.copy_to_host(getattr(held, name), getattr(records, name), 0, used)
    return topology


def _records_on_device(
    corners: wp.array[Any], n_vertices: int
) -> tuple[Any, int] | None:  # cuda only
    """
    Return the records of ``_build_by_corners`` on the CUDA device of the flat face buffer.

    A ``kernels/halfedge.HalfEdges`` with room for three edges a face, and its half-edge count, or
    ``None`` as ``_build_on_device``.
    """
    import ordito as od
    from ordito import _launch
    from ordito._common import read_scalar, read_values
    from ordito.kernels import halfedge as kernel_halfedge
    from ordito.kernels.algorithms import mesh_builder as kernel_mesh_builder

    device = corners.device
    n_corners = corners.size
    zeroed = wp.zeros(4 + n_vertices + n_corners, dtype=wp.int32, device=device)
    status = _launch.view(zeroed, 0, 4)
    reached = _launch.view(zeroed, 4, 4 + n_vertices)
    fan_next = _launch.view(zeroed, 4 + n_vertices, zeroed.size)
    twins = od.halfedge.halfedge_twins(corners, n_vertices, defect_counts=status)
    vertex_corners = wp.zeros(n_vertices, dtype=wp.vec4i, device=device)
    edge_ids = wp.empty(n_corners + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_mesh_builder.mark_edge_owners,
        dim=n_corners + 1,
        inputs=[corners, twins],
        outputs=[edge_ids, vertex_corners, status],
        device=device,
    )
    _launch.array_scan(edge_ids, edge_ids, inclusive=False)
    corner_edge = wp.empty(n_corners, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_mesh_builder.link_corner_fans,
        dim=n_corners,
        inputs=[corners, twins, edge_ids, vertex_corners],
        outputs=[corner_edge, fan_next, reached, status],
        device=device,
    )
    records = kernel_halfedge.HalfEdges()
    links = wp.empty((4, 2 * n_corners), dtype=wp.int32, device=device)
    records.next, records.prev, records.org, records.left = (links[k] for k in range(4))
    records.edge_per_vertex = wp.full(n_vertices, -1, dtype=wp.int32, device=device)
    records.edge_per_face = wp.empty(n_corners // 3, dtype=wp.int32, device=device)
    records.count = status
    _launch.launch(
        kernel_mesh_builder.write_corner_records,
        dim=n_corners,
        inputs=[records, corners, twins, corner_edge, fan_next, vertex_corners, reached],
        device=device,
    )
    # Whether the list was manifold, and how many edges it has: both decide what the host does next.
    if any(read_values(status, 0, 3)):
        return None
    return records, 2 * int(read_scalar(edge_ids))


def _build_by_corners(tris: np.ndarray, n_vertices: int) -> Topology | None:
    """Build a manifold triangle list numbered by corners; ``None`` when it is not manifold."""
    from ordito.kernels.algorithms import mesh_builder as kernel_mesh_builder

    n_corners = tris.size
    topology = Topology(2 * n_corners, n_vertices, tris.shape[0])
    topology.counts[1:3] = n_vertices, tris.shape[0]
    wp.launch(
        kernel_mesh_builder.build_by_corners,
        dim=1,
        inputs=[
            topology.native(),
            _host(tris.reshape(-1)),
            _host(np.zeros(n_vertices + 2, dtype=np.int32)),
            *(_host(scratch) for scratch in np.empty((4, n_corners), dtype=np.int32)),
        ],
        device="cpu",
    )
    return topology if topology.counts[0] >= 0 else None


def _build_face_by_face(tris: np.ndarray, n_vertices: int) -> Topology:
    """
    Link triangles one at a time, in passes, in the reference order.

    Each triangle is linked in when every vertex it shares is reachable through an open edge or a
    single gap; one that cannot be placed yet waits for a later pass. Above one part's worth of
    triangles the list is first split into vertex-range parts built on their own and joined.
    """
    n = tris.shape[0]
    topology = _unlinked(n, n_vertices)
    n_parts = min((n + _TRIANGLES_PER_PART - 1) // _TRIANGLES_PER_PART, _MAX_PARTS)
    if n_parts <= 1:
        _add_triangles(topology, tris, np.arange(n, dtype=np.int32))
        return topology

    # Build by parts of whole vertex ranges, then link the triangles between them.
    verts_in_part = (int(tris.max()) + n_parts) // n_parts
    part_of = tris // verts_in_part
    inner = (part_of == part_of[:, :1]).all(axis=1)
    for part in range(n_parts):
        fmap = np.flatnonzero(inner & (part_of[:, 0] == part))
        if fmap.size == 0:
            continue
        first = part * verts_in_part
        local = np.ascontiguousarray(tris[fmap] - first)
        sub = _unlinked(fmap.size, int(local.max()) + 1)
        _add_triangles(sub, local, np.arange(fmap.size, dtype=np.int32))
        offset = topology.size("nxt")
        topology.counts[0] += sub.counts[0]
        topology.array("nxt")[offset:] = sub.array("nxt") + offset
        topology.array("prv")[offset:] = sub.array("prv") + offset
        org, lft = sub.array("org"), sub.array("lft")
        topology.array("org")[offset:] = np.where(org >= 0, org + first, -1)
        topology.array("lft")[offset:] = np.where(lft >= 0, fmap[lft], -1)
        epv, epf = sub.array("edge_per_vertex"), sub.array("edge_per_face")
        used, placed = np.flatnonzero(epv >= 0), epf >= 0
        topology.array("edge_per_vertex")[used + first] = epv[used] + offset
        topology.array("edge_per_face")[fmap[placed]] = epf[placed] + offset
    # A triangle its part could not place is tried again with the ones between the parts.
    unplaced = np.flatnonzero(topology.array("edge_per_face") < 0)
    _add_triangles(topology, tris, unplaced.astype(np.int32))
    return topology


def _unlinked(n_faces: int, n_vertices: int) -> Topology:
    """Return a topology of invalid vertices and faces, with room for every face's edges."""
    topology = Topology(6 * n_faces, n_vertices, n_faces)
    topology.counts[1:3] = n_vertices, n_faces
    topology.array("edge_per_vertex")[:] = -1
    topology.array("edge_per_face")[:] = -1
    return topology


def _add_triangles(topology: Topology, tris: np.ndarray, order: np.ndarray) -> None:
    """Link triangles ``order`` in passes until a pass places none (``link_triangles``)."""
    from ordito.kernels.algorithms import mesh_builder as kernel_mesh_builder

    if order.size == 0:
        return
    wp.launch(
        kernel_mesh_builder.link_triangles,
        dim=1,
        inputs=[topology.native(), _host(tris), _host(order)],
        device="cpu",
    )


# ---------------------------------------------------------------------------------------------
# Positions and single-precision vector arithmetic in the reference's operation order
# ---------------------------------------------------------------------------------------------

F32 = np.float32
_DBL_MAX = float(np.finfo(np.float64).max)
_FLT_MAX = F32(np.finfo(np.float32).max)
BAD_METRIC = 1e10


@dataclasses.dataclass(slots=True)
class Points:
    """A growable ``float32`` position table indexed by vertex id: ``data[:size]`` is in use."""

    data: np.ndarray
    size: int

    def reserve(self, n_vertices: int) -> None:
        """Make room for ``n_vertices`` vertices in all."""
        if n_vertices > self.data.shape[0]:
            grown = np.empty((max(n_vertices, 2 * self.size + 16), 3), dtype=np.float32)
            grown[: self.size] = self.data[: self.size]
            self.data = grown


def point_table(points: np.ndarray) -> Points:
    """Return a position table holding ``points`` with room to grow."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    data = np.empty((max(16, 2 * points.shape[0]), 3), dtype=np.float32)
    data[: points.shape[0]] = points
    return Points(data, points.shape[0])


def set_point(points: Points, v: int, p: np.ndarray) -> None:
    """Store position ``p`` at vertex ``v``, growing the table to hold it."""
    points.reserve(v + 1)
    points.size = max(points.size, v + 1)
    points.data[v] = p


def _lsq(v: np.ndarray) -> np.ndarray:
    return v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2]


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def _normalized(v: np.ndarray) -> np.ndarray:
    length = np.sqrt(_lsq(v))
    inv = np.where(length > 0, np.ones_like(length) / np.where(length > 0, length, 1), 0)
    return v * inv[..., None]


def _aspect_ratio(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Circumradius over twice the inradius, in the inputs' precision."""
    bc = np.sqrt(_lsq(c - b))
    ca = np.sqrt(_lsq(a - c))
    ab = np.sqrt(_lsq(b - a))
    two = bc.dtype.type(2)
    half = (bc + ca + ab) / two
    den = bc.dtype.type(8) * (half - bc) * (half - ca) * (half - ab)
    big = np.finfo(bc.dtype).max
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = bc * ca * ab / np.where(den > 0, den, 1)
    return np.where(den > 0, ratio, big)


def _circum_diameter_sq(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Return the squared circumcircle diameter (a side's square when another is zero)."""
    ab = _lsq(b - a)
    ca = _lsq(a - c)
    bc = _lsq(c - b)
    f = _lsq(_cross(b - a, c - a))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        general = np.where(f > 0, ab * ca * bc / np.where(f > 0, f, 1), np.inf)
    out = np.where(bc <= 0, ab, general)
    out = np.where(ca <= 0, bc, out)
    return np.where(ab <= 0, ca, out).astype(ab.dtype)


def _dihedral(left: np.ndarray, right: np.ndarray, edge: np.ndarray) -> np.ndarray:
    sin = _dot(_normalized(edge), _cross(left, right))
    return np.arctan2(sin, _dot(left, right))


# ---------------------------------------------------------------------------------------------
# Fill and stitch metrics, vectorized over vertex index arrays
# ---------------------------------------------------------------------------------------------


Term = Callable[..., np.ndarray]


class Metric(NamedTuple):
    """
    A fill or band metric: its terms, how they combine, and its native ids and parameters.

    ``triangle`` evaluates each ``(a, b, c)``; ``edge`` each edge ``a b`` between triangles
    reaching ``left`` and ``right``; either is ``None`` when the metric has no such term. Terms
    add, or take the larger when ``use_max``.
    """

    triangle: Term | None = None
    edge: Term | None = None
    use_max: bool = False
    # The id of the same metric in ``kernels/holes.serial_fill_dp_rows``, -1 when it has
    # none (a metric with transcendental terms, which the devices round differently).
    kernel_id: int = -1
    normal: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0)
    inverse_area: float = 0.0
    # The id of the same band metric in ``kernels/holes.serial_band_search``, -1 for none.
    band_id: int = -1
    up: tuple[float, float, float] | None = None


def combine(metric: Metric, a: Any, b: Any) -> Any:
    """Add (or take the larger of) two accumulated weights; an unreachable one stays so."""
    with np.errstate(over="ignore"):
        return np.maximum(a, b) if metric.use_max else a + b


def _f64(points: np.ndarray, i: np.ndarray) -> np.ndarray:
    return points[i].astype(np.float64)


def _circumscribed(p: np.ndarray) -> Term:
    def term(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.sqrt(_circum_diameter_sq(p[a], p[b], p[c])).astype(np.float64)

    return term


def _plane(p: np.ndarray, n: np.ndarray, normalized: bool) -> Term:
    def term(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        ap, bp, cp = _f64(p, a), _f64(p, b), _f64(p, c)
        face = _cross(bp - ap, cp - ap)
        diameter = np.sqrt(_circum_diameter_sq(ap, bp, cp))
        dot = _dot(np.broadcast_to(n, face.shape), face)
        if not normalized:
            return np.where(dot < 0.0, BAD_METRIC, diameter)
        area_sq = _lsq(face)
        ratio = _aspect_ratio(ap, bp, cp)
        bad = (area_sq == 0.0) | (dot < 0.0) | (dot * dot * 4.0 < area_sq) | (ratio > BAD_METRIC)
        with np.errstate(invalid="ignore", over="ignore"):
            return np.where(bad, BAD_METRIC, diameter * ratio)

    return term


def _min_area(p: np.ndarray) -> Term:
    def term(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        ap, bp, cp = _f64(p, a), _f64(p, b), _f64(p, c)
        return np.sqrt(_lsq(_cross(bp - ap, cp - ap)))

    return term


def _min_tri_angle(p: np.ndarray) -> Term:
    def term(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        pa, pb, pc = p[a], p[b], p[c]
        ab = np.sqrt(_lsq(pb - pa))
        ca = np.sqrt(_lsq(pa - pc))
        bc = np.sqrt(_lsq(pc - pb))
        f = np.sqrt(_lsq(_cross(pb - pa, pc - pa)))
        degenerate = (ab <= 0) | (ca <= 0) | (bc <= 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sin = f * np.minimum(np.minimum(ab, ca), bc) / (ab * ca * bc)
        sin = np.where(degenerate, F32(0), sin).astype(np.float64)
        return np.exp(25.0 * (0.86602540378443864676372317075294 - sin))

    return term


def _edge_length(p: np.ndarray) -> Term:
    def term(a: np.ndarray, b: np.ndarray, _lft: np.ndarray, _rgt: np.ndarray) -> np.ndarray:
        return np.sqrt(_lsq(p[b] - p[a])).astype(np.float64)

    return term


def _dihedral_terms(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, lft: np.ndarray, rgt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ab = p[b] - p[a]
    return _cross(p[lft] - p[a], ab), _cross(ab, p[rgt] - p[a]), ab


def _universal_edge(p: np.ndarray) -> Term:
    def term(a: np.ndarray, b: np.ndarray, lft: np.ndarray, rgt: np.ndarray) -> np.ndarray:
        norm_l, norm_r, ab = _dihedral_terms(p, a, b, lft, rgt)
        area = np.sqrt(_lsq(norm_l)) + np.sqrt(_lsq(norm_r))
        angle = np.abs(_dihedral(norm_l, norm_r, ab))
        with np.errstate(over="ignore"):
            return (np.sqrt(area) * np.exp(F32(5) * angle)).astype(np.float64)

    return term


def _max_dihedral_edge(p: np.ndarray) -> Term:
    def term(a: np.ndarray, b: np.ndarray, lft: np.ndarray, rgt: np.ndarray) -> np.ndarray:
        norm_l, norm_r, ab = _dihedral_terms(p, a, b, lft, rgt)
        return np.abs(_dihedral(norm_l, norm_r, ab)).astype(np.float64)

    return term


def _complex_fill(p: np.ndarray, inverse_area: float) -> tuple[Term, Term]:
    def triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        ratio = _aspect_ratio(p[a], p[b], p[c]).astype(np.float64)
        area = np.sqrt(_lsq(_cross(p[b] - p[a], p[c] - p[a]))).astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            value = ratio + 1e2 * area * inverse_area
        return np.where(ratio > BAD_METRIC, BAD_METRIC, value)

    def edge(a: np.ndarray, b: np.ndarray, lft: np.ndarray, rgt: np.ndarray) -> np.ndarray:
        ab = p[b] - p[a]
        norm_a = _cross(p[rgt] - p[b], -ab)
        norm_c = _cross(p[lft] - p[a], ab)
        sa = np.sqrt(_lsq(norm_a))
        sc = np.sqrt(_lsq(norm_c))
        den = sa * sc
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            cos = _dot(norm_a, norm_c) / (sa * sc)
            x = (F32(1) - cos) / (F32(1) + cos)
            x = x * x
            value = (x * x).astype(np.float64)
        return np.where((den == 0) | (cos <= F32(-1)), BAD_METRIC, value)

    return triangle, edge


def _complex_stitch(p: np.ndarray) -> tuple[Term, Term]:
    def triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return ((_aspect_ratio(p[a], p[b], p[c]) - F32(1)) * F32(1e-2)).astype(np.float64)

    def edge(a: np.ndarray, b: np.ndarray, lft: np.ndarray, rgt: np.ndarray) -> np.ndarray:
        norm_l, norm_r, _ = _dihedral_terms(p, a, b, lft, rgt)
        cos = _dot(_normalized(norm_l), _normalized(norm_r)).astype(np.float64)
        return (1.0 - cos) * 1e4

    return triangle, edge


def _edge_length_stitch(p: np.ndarray) -> Term:
    def term(a: np.ndarray, _b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.sqrt(_lsq(p[c] - p[a])).astype(np.float64)

    return term


def _vertical_stitch(p: np.ndarray, up: tuple[float, float, float]) -> Term:
    u = np.asarray(up, dtype=np.float32).astype(np.float64)
    length = float(np.sqrt(_lsq(u)))
    unit = u * (1.0 / length) if length > 0 else np.zeros(3)

    def term(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        ap, bp, cp = _f64(p, a), _f64(p, b), _f64(p, c)
        ab, ac, bc = bp - ap, cp - ap, cp - bp
        norm = _cross(ab, ac)
        parallel = np.abs(_dot(np.broadcast_to(unit, norm.shape), norm))
        sides = _lsq(ab) + _lsq(ac) + _lsq(bc)
        return _lsq(norm) + 100.0 * parallel * parallel + sides * sides * 0.5

    return term


def fill_metric(name: str, topology: Topology, points: np.ndarray, rim_edge: int) -> Metric:
    """Return the fill metric ``name`` for the hole left of ``rim_edge``."""
    if name == "circumscribed":
        return Metric(triangle=_circumscribed(points), kernel_id=0)
    if name in ("plane", "plane_normalized"):
        start, end = _edge_ends(topology, points, left_ring(topology, rim_edge))
        # A running sum: its terms add in rim order.
        n = np.cumsum(_cross(start.astype(np.float64), end.astype(np.float64)), axis=0)[-1]
        length = float(np.sqrt(_lsq(n)))
        n = n * (1.0 / length) if length > 0 else np.zeros(3)
        return Metric(
            triangle=_plane(points, n, name == "plane_normalized"),
            kernel_id=2 if name == "plane_normalized" else 1,
            normal=n,
        )
    if name == "min_area":
        return Metric(triangle=_min_area(points), kernel_id=3)
    if name == "min_tri_angle":
        return Metric(triangle=_min_tri_angle(points))
    if name == "edge_length":
        return Metric(edge=_edge_length(points), kernel_id=4)
    if name == "universal":
        return Metric(triangle=_circumscribed(points), edge=_universal_edge(points))
    if name == "max_dihedral":
        return Metric(edge=_max_dihedral_edge(points), use_max=True)
    if name == "complex_fill":
        start, end = _edge_ends(topology, points, left_ring(topology, rim_edge))
        longest = np.max(_lsq(end - start))
        inverse = F32(1) / longest if longest > 0 else F32(1)
        triangle, edge = _complex_fill(points, float(inverse))
        return Metric(triangle=triangle, edge=edge, kernel_id=5, inverse_area=float(inverse))
    raise ValueError(name)


def stitch_metric(
    name: str, points: np.ndarray, up: tuple[float, float, float] | None = None
) -> Metric:
    """Return the band metric ``name``."""
    if name == "complex_stitch":
        triangle, edge = _complex_stitch(points)
        return Metric(triangle=triangle, edge=edge, band_id=0)
    if name == "edge_length_stitch":
        return Metric(triangle=_edge_length_stitch(points), band_id=1)
    if name == "vertical":
        return Metric(
            triangle=_vertical_stitch(points, up if up is not None else (0.0, 0.0, 1.0)),
            band_id=2,
            up=up,
        )
    raise ValueError(name)


# ---------------------------------------------------------------------------------------------
# Filling one hole: the interval DP over its rim, then linking the chosen chords
# ---------------------------------------------------------------------------------------------


def _apex_offsets(steps: int, max_subdivisions: int) -> list[int]:
    """Offsets from an interval's first inner rim position of the apexes the DP tries."""
    steps -= 1
    if steps <= max_subdivisions:
        return list(range(steps))
    quarter = max_subdivisions // 4
    out = list(range(quarter))
    big = (steps - max_subdivisions // 2) // (max_subdivisions // 2)
    count = max_subdivisions // 2
    if big < 2:
        big = 2
        count = quarter
    start = big // 2 + quarter - 1
    out.extend(start + i * big for i in range(count))
    out.extend(steps - i - 1 for i in range(quarter - 1, -1, -1))
    return out


def hole_representatives(topology: Topology) -> list[int]:
    """Return the lowest half-edge of every hole (no left face), in increasing order."""
    open_side = (topology.array("lft") < 0) & (topology.array("org") >= 0)
    seen: set[int] = set()
    out: list[int] = []
    for e in np.flatnonzero(open_side).tolist():
        if e not in seen:
            seen.update(left_ring(topology, e))
            out.append(e)
    return out


def hole_loop(topology: Topology, a0: int) -> list[int]:
    """Return the rim half-edges of the hole left of ``a0``, from ``a0`` in hole order."""
    loop = [a0]
    a = topology.prv[a0 ^ 1]
    while a != a0:
        loop.append(a)
        a = topology.prv[a ^ 1]
    return loop


def plan_fill(
    topology: Topology,
    a0: int,
    metric: Metric,
    smooth_rim: bool,
    avoid_existing: bool,
    max_subdivisions: int = 20,
    points: np.ndarray | None = None,
    device: wp.DeviceLike = None,
) -> tuple[list[tuple[int, int]], int]:
    """
    Plan the minimum-weight triangulation of the hole left of ``a0``.

    Returns the chords to create, each as two edge codes (a half-edge id, or ``-(2 i + 1)`` for
    the chord made by item ``i``) whose origins it joins, and the number of triangles; a plan with
    no chords and more than one triangle asks for a cone. With ``points`` and a ``device``, a metric
    the kernel has fills its DP there (``kernels/holes.serial_fill_dp_rows``); otherwise each
    diagonal is one NumPy batch.
    """
    loop = hole_loop(topology, a0)
    n = len(loop)
    if n <= 3:
        return [], 1 if n == 3 else n
    org = topology.org
    vert = np.array([org[e] for e in loop], dtype=np.int64)
    # The vertex across each rim edge's existing triangle, ``-1`` where it has none.
    across = np.array(
        [org[topology.prv[e] ^ 1] if topology.lft[e ^ 1] >= 0 else -1 for e in loop], dtype=np.int64
    )
    linked: list[set[int]] = []
    if avoid_existing:
        for e in loop:
            linked.append({org[i ^ 1] for i in org_ring(topology, e)})
    triangle, edge = metric.triangle, metric.edge
    native = metric.kernel_id >= 0 and points is not None and device is not None
    weight = np.zeros((0, 0) if native else (n, n), dtype=np.float64)
    first = second = np.zeros(0)
    if native:
        assert points is not None
        (first, second), apex = _fill_dp_on_device(
            points, vert, across, linked, metric, smooth_rim, max_subdivisions, device
        )
    else:
        apex = np.full((n, n), -1, dtype=np.int64)
    for steps in range(2, 2 if native else n - 1):
        offsets = np.asarray(_apex_offsets(steps, max_subdivisions), dtype=np.int64)
        rows = np.arange(n, dtype=np.int64)
        ends = (rows + steps) % n
        blocked = np.zeros(n, dtype=bool)
        if avoid_existing:
            blocked = np.array([int(vert[c]) in linked[i] for i, c in enumerate(ends)])
        i_idx = np.repeat(rows, offsets.size)
        c_idx = np.repeat(ends, offsets.size)
        v_idx = (i_idx + 1 + np.tile(offsets, n)) % n
        w = combine(metric, weight[i_idx, v_idx], weight[v_idx, c_idx])
        va, vv, vc = vert[i_idx], vert[v_idx], vert[c_idx]
        with np.errstate(over="ignore", invalid="ignore"):
            if triangle is not None:
                w = combine(metric, w, triangle(va, vv, vc))
            if edge is not None:
                left = _apex_vertex(apex[i_idx, v_idx], vert, across[i_idx], smooth_rim)
                right = _apex_vertex(apex[v_idx, c_idx], vert, across[v_idx], smooth_rim)
                has = left >= 0
                w = np.where(has, combine(metric, w, edge(va, vv, np.maximum(left, 0), vc)), w)
                has = right >= 0
                w = np.where(has, combine(metric, w, edge(vv, vc, np.maximum(right, 0), va)), w)
        w = np.where(va == vc, np.inf, w)
        w = np.where(np.isnan(w), np.inf, w).reshape(n, offsets.size)
        best = np.argmin(w, axis=1)
        best_w = w[rows, best]
        take = (best_w < _DBL_MAX) & ~blocked
        weight[rows, ends] = np.where(take, best_w, _DBL_MAX)
        apex[rows, ends] = np.where(take, v_idx.reshape(n, offsets.size)[rows, best], -1)

    # The closing edge, over every rim position: the lightest, the first of a tie.
    rows = np.arange(n)
    ends = (rows + 2) % n
    if native:
        second = second[ends]
    else:
        first, second = weight[rows, ends], weight[ends, rows]
    closing = combine(metric, first, second)
    if edge is not None:
        left = _apex_vertex(apex[rows, ends], vert, across, smooth_rim)
        right = _apex_vertex(apex[ends, rows], vert, across[ends], smooth_rim)
        with np.errstate(over="ignore", invalid="ignore"):
            term = edge(vert, vert[ends], np.maximum(left, 0), np.maximum(right, 0))
            both = (left >= 0) & (right >= 0)
            closing = np.where(both, combine(metric, closing, term), closing)
    closing = np.where(np.isnan(closing), np.inf, closing)
    fin = int(np.argmin(closing))
    if not closing[fin] < _DBL_MAX:
        return [], n
    c = (fin + 2) % n
    # The traceback queue: each entry is an interval (a, b) with its apex, and the code of the
    # edge that closes it.
    items: list[tuple[int, int]] = []
    queue: list[tuple[int, int, int, int]] = [(c, (fin + 1) % n, fin, loop[(fin + 1) % n])]
    head = 0
    n_tris = 0
    while head < len(queue):
        a, b, prev_a, code = queue[head]
        head += 1
        if prev_a < 0 or len(queue) > 2 * n:
            raise RuntimeError("the hole triangulation's apex table is inconsistent")
        dist_a = (a - prev_a + n) % n
        dist_b = (b - prev_a + n) % n
        if 2 <= dist_a <= n - 2:
            new_code = -(2 * len(items) + 1)
            items.append((loop[prev_a], loop[a]))
            queue.append((a, prev_a, int(apex[a, prev_a]), new_code))
        if 2 <= dist_b <= n - 2:
            new_code = -(2 * len(items) + 1)
            items.append((code, loop[prev_a]))
            queue.append((prev_a, b, int(apex[prev_a, b]), new_code))
        n_tris += 1
    return items, n_tris


def _fill_dp_on_device(
    points: np.ndarray,
    vert: np.ndarray,
    across: np.ndarray,
    linked: list[set[int]],
    metric: Metric,
    smooth_rim: bool,
    max_subdivisions: int,
    device: wp.DeviceLike,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fill the DP's apex table on ``device``, in one launch.

    Returns the ``(2, n)`` weights of the cells ``(i, i + 2)`` and ``(i, i - 2)``, and the
    ``(n, n)`` apexes.
    """
    from ordito._common import read_array
    from ordito.kernels import holes as kernel_holes

    n = vert.size
    linked_offsets = np.zeros(n + 1, dtype=np.int32)
    if linked:
        linked_offsets[1:] = np.cumsum([len(r) for r in linked])
    linked_flat = np.array([v for r in linked for v in r] or [0], dtype=np.int32)
    from ordito import _launch

    dp = kernel_holes.FillDp()
    dp.points = wp.array(points, dtype=wp.vec3, device=device)
    dp.vert = wp.array(vert.astype(np.int32), dtype=wp.int32, device=device)
    dp.across = wp.array(across.astype(np.int32), dtype=wp.int32, device=device)
    dp.linked_offsets = wp.array(linked_offsets, dtype=wp.int32, device=device)
    dp.linked = wp.array(linked_flat, dtype=wp.int32, device=device)
    dp.max_subdivisions = max_subdivisions
    dp.metric = metric.kernel_id
    dp.has_triangle = int(metric.triangle is not None)
    dp.has_edge = int(metric.edge is not None)
    dp.smooth_rim = int(smooth_rim)
    dp.normal = wp.vec3d(*(float(x) for x in metric.normal))
    dp.inverse_area = float(metric.inverse_area)
    dp.weight = wp.zeros((n, n), dtype=wp.float64, device=device)
    dp.apex = apex = wp.full((n, n), -1, dtype=wp.int32, device=device)
    dp.closing = closing = wp.zeros((2, n), dtype=wp.float64, device=device)
    if wp.get_device(device).is_cpu:
        _launch.launch(kernel_holes.serial_fill_dp_in_turn, dim=1, inputs=[dp], device=device)
    else:
        _launch.launch_tiled(
            kernel_holes.serial_fill_dp_rows,
            dim=kernel_holes.serial_fill_dp_row_count(n),
            inputs=[dp, wp.zeros(1, dtype=wp.int32, device=device)],
            block_dim=kernel_holes.SERIAL_FILL_DP_LANES,
            device=device,
        )
    # Both feed the host's choice of the closing edge and the traceback into chords.
    return read_array(closing), read_array(apex)


def _apex_vertex(
    apexes: np.ndarray, vert: np.ndarray, across: np.ndarray, smooth_rim: bool
) -> np.ndarray:
    """Return each apex's vertex, else (when ``smooth_rim``) the vertex across the rim edge."""
    out = np.where(apexes >= 0, vert[np.maximum(apexes, 0)], -1)
    return np.where(apexes >= 0, out, across) if smooth_rim else out


def execute_fill(
    topology: Topology,
    points: Points,
    a0: int,
    plan: tuple[list[tuple[int, int]], int],
    new_faces: list[int],
) -> None:
    """Create the chords and faces of ``plan`` in the hole left of ``a0``."""
    chords, n_tris = plan
    if not chords:
        if is_left_tri(topology, a0):
            f = topology.add_face()
            new_faces.append(f)
            topology.set_left(a0, f)
        elif n_tris >= 2:
            cone_fill(topology, points, a0, new_faces)
        return
    from ordito.kernels import holes as kernel_holes

    first = topology.size("edge_per_face")
    topology.reserve(n_half=2 * len(chords), n_faces=2 * len(chords))
    wp.launch(
        kernel_holes.serial_add_chords,
        dim=1,
        inputs=[topology.native(), _host(np.array(chords, dtype=np.int32))],
        device="cpu",
    )
    _take_new_faces(topology, first, new_faces)


def _take_new_faces(topology: Topology, first: int, new_faces: list[int]) -> None:
    """List the faces a native kernel added from id ``first`` on, which have no source face."""
    added = range(first, topology.size("edge_per_face"))
    new_faces.extend(added)
    if topology.face_source is not None:
        topology.face_source.extend([-1] * len(added))


def cone_fill(topology: Topology, points: Points, a: int, new_faces: list[int]) -> int:
    """Close the hole left of ``a`` with a fan around a new vertex at its rim's centroid."""
    total = np.zeros(3)
    degree = 0
    for e in left_ring(topology, a):
        total = total + points.data[topology.org[e]].astype(np.float64)
        degree += 1
    center = (total * (1.0 / float(degree))).astype(np.float32)
    center_vert = topology.add_vert()
    if topology.vertex_rows is not None:
        row: dict[int, float] = {}
        for e in left_ring(topology, a):
            for v, w in _vertex_row(topology.vertex_rows, topology.org[e]).items():
                row[v] = row.get(v, 0.0) + w / degree
        topology.vertex_rows.replaced[center_vert] = row
    set_point(points, center_vert, center)
    e0 = topology.make_edge()
    topology.splice(a, e0)
    last = e0
    bd = topology.prv[a ^ 1]
    for _ in range(1, degree):
        bd1 = topology.prv[bd ^ 1]
        ei = topology.make_edge()
        topology.splice(bd, ei)
        topology.splice(last ^ 1, ei ^ 1)
        f = topology.add_face()
        new_faces.append(f)
        topology.set_left(ei, f)
        last = ei
        bd = bd1
    f = topology.add_face()
    new_faces.append(f)
    topology.set_left(e0, f)
    topology.set_org(e0 ^ 1, center_vert)
    return center_vert


def fill_hole(
    topology: Topology,
    points: Points,
    a0: int,
    metric: str,
    smooth_rim: bool,
    avoid_existing: bool,
    device: wp.DeviceLike = None,
) -> list[int]:
    """Triangulate the hole left of ``a0`` over its rim; return the new faces."""
    new_faces: list[int] = []
    if topology.lft[a0] >= 0:
        return new_faces
    count = len(hole_loop(topology, a0))
    if count < 2:
        return new_faces
    if count == 2:
        a1 = topology.nxt[a0]
        a2 = topology.prv[a1 ^ 1]
        topology.splice(a0, a1)
        topology.splice(a2, a1 ^ 1)
        return new_faces
    arr = points.data[: points.size]
    plan = plan_fill(
        topology,
        a0,
        fill_metric(metric, topology, arr, a0),
        smooth_rim,
        avoid_existing,
        points=arr,
        device=device,
    )
    execute_fill(topology, points, a0, plan, new_faces)
    return new_faces


# ---------------------------------------------------------------------------------------------
# Refining a region: longest-edge splits from a priority queue, each followed by Delaunay flips
# around the new vertex
# ---------------------------------------------------------------------------------------------

_PI_F = F32(np.pi)


def subdivide(
    topology: Topology,
    points: Points,
    region: set[int],
    max_edge: float,
    max_splits: int,
    max_angle_change: float,
    new_verts: list[int],
) -> int:
    """
    Split the longest edges of ``region``, then Delaunay-flip around each new vertex.

    Edges inner to or bounding the region are split longest first until all are shorter than
    ``max_edge`` or ``max_splits`` splits are done. New faces join ``region``; every new vertex
    is appended to ``new_verts``. The queue runs natively, in one thread on the CPU device
    (``kernels/holes.serial_subdivide``).
    """
    from ordito.kernels import holes as kernel_holes

    if max_splits <= 0:
        return 0
    n_verts, n_faces = topology.size("edge_per_vertex"), topology.size("edge_per_face")
    topology.reserve(6 * max_splits, max_splits, 2 * max_splits)
    points.reserve(n_verts + max_splits)
    before = {name: topology.array(name).copy() for name in _FIELD_COUNT}
    flags = np.zeros(n_faces + 2 * max_splits, dtype=np.int32)
    flags[[f for f in region if topology.edge_per_face[f] >= 0]] = 1
    log = np.full((max_splits, 7), -1, dtype=np.int32)
    heap_cap = topology.size("nxt") // 2 + 32 * max_splits
    counts = topology.counts.copy()
    counts[3:] = 0
    while True:
        topology.counts[:] = counts
        in_region = flags.copy()
        mesh = _native_mesh(topology, points, in_region)
        mesh.heap_len = _host(np.empty(heap_cap, dtype=np.float32), wp.float32)
        mesh.heap_edge = _host(np.empty(heap_cap, dtype=np.int32))
        mesh.log = _host(log)
        wp.launch(
            kernel_holes.serial_subdivide,
            dim=1,
            inputs=[mesh, F32(max_edge) * F32(max_edge), max_splits, F32(max_angle_change)],
            device="cpu",
        )
        if topology.counts[5] == 0:
            break
        # The queue outgrew its capacity: rerun from the records as they were.
        heap_cap *= 4
        topology.counts[:] = counts
        for name, held in before.items():
            topology.array(name)[:] = held

    splits = int(topology.counts[4])
    points.size = topology.size("edge_per_vertex")
    n_faces = topology.size("edge_per_face")
    region.clear()
    region.update(np.flatnonzero(in_region[:n_faces]).tolist())
    log = log[:splits]
    new_verts.extend(log[:, 2].tolist())
    if topology.face_source is not None:
        source = topology.face_source
        source.extend([-1] * (n_faces - len(source)))
        for _, _, _, face_l, parent_l, face_r, parent_r in log.tolist():
            if face_l >= 0:
                source[face_l] = source[parent_l]
            if face_r >= 0:
                source[face_r] = source[parent_r]
    if topology.vertex_rows is not None:
        rows = topology.vertex_rows
        for o, d, vert, *_ in log.tolist():
            rows.replaced[vert] = _midpoint_row(rows, o, d)
    return splits


def _native_mesh(
    topology: Topology, points: Points | None, region: np.ndarray | None = None
) -> Any:
    """Return the ``kernels/holes.SerialMesh`` over the topology's and the points' own buffers."""
    from ordito.kernels import holes as kernel_holes

    mesh = kernel_holes.SerialMesh()
    mesh.topo = topology.native()
    mesh.counts = mesh.topo.count
    if points is not None:
        mesh.points = _host(points.data, wp.vec3)
    if region is not None:
        mesh.region = _host(region)
    return mesh


# ---------------------------------------------------------------------------------------------
# Smoothing a patch: a fixed-rim umbrella solve, then a least-squares cotangent fairing
# ---------------------------------------------------------------------------------------------


def _neighbours(topology: Topology, v: int) -> Iterator[int]:
    e0 = topology.edge_per_vertex[v]
    if e0 >= 0:
        for e in org_ring(topology, e0):
            yield topology.org[e ^ 1]


def expand_verts(topology: Topology, verts: set[int], hops: int) -> set[int]:
    """``verts`` and every vertex within ``hops`` edges of them."""
    out = set(verts)
    frontier = set(verts)
    for _ in range(hops):
        grown = {d for v in frontier for d in _neighbours(topology, v)} - out
        out |= grown
        frontier = grown
    return out


def shrink_verts(topology: Topology, verts: set[int], hops: int) -> set[int]:
    """``verts`` less every vertex within ``hops`` edges of a valid vertex outside them."""
    valid = set(np.flatnonzero(topology.array("edge_per_vertex") >= 0).tolist())
    return valid - expand_verts(topology, valid - verts, hops)


# The band factorization's work, unknowns times squared half-width, up to which it beats the sparse
# one ordered by the vertices' positions (2026-12-31, 13-point stencils with three columns): on CUDA
# one solve crosses between 26 and 50 M, a refactored loop's between 10 and 15 M, on the CPU between
# 0.4 and 0.6 G (150 x 150 unknowns, 165 ms by band, 93 sparse). Against a dense host solve it was
# 0.1x at 324 unknowns, against a dense CUDA one 0.41-0.5x at 324 to 1 444.
_BAND_WORK_MAX_CUDA = 40_000_000
_BAND_WORK_MAX_CUDA_LOOP = 10_000_000
_BAND_WORK_MAX_CPU = 500_000_000


@dataclasses.dataclass
class _HeldFactor:
    """
    What a loop of solves over one pattern keeps: its band numbering, or its factorization.

    ``band`` is each unknown's position and the half-width; ``factor`` stays ``None`` until the
    first sparse solve.
    """

    band: tuple[np.ndarray, int] | None = None
    factor: Any = None


def _solve_spd(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    n: int,
    rhs: np.ndarray,
    positions: np.ndarray,
    device: wp.DeviceLike,
    reuse: _HeldFactor | None = None,
) -> np.ndarray:
    """
    Solve the symmetric positive definite system given by COO entries, for ``(n, k)`` columns.

    A direct solve in ``float64``: a band factorization in one host thread where its work is small
    (or without a ``device``), otherwise a sparse Cholesky factorization on ``device``, ordered by
    the unknowns' ``(n, 3)`` ``positions``, refined, and refactored in place from the second of a
    loop's solves on. The solves of a loop share one ``reuse``, and their ``rows`` and ``cols``.
    """
    from ordito.kernels import holes as kernel_holes

    if n == 0:
        return np.zeros(rhs.shape)
    rows_wp = _host(np.ascontiguousarray(rows, dtype=np.int32))
    cols_wp = _host(np.ascontiguousarray(cols, dtype=np.int32))
    if reuse is None or reuse.band is None:
        position = np.empty(n, dtype=np.int32)
        half_width = np.empty(1, dtype=np.int32)
        wp.launch(
            kernel_holes.serial_band_order,
            dim=1,
            inputs=[
                rows_wp,
                cols_wp,
                _host(np.zeros(n + 2, dtype=np.int32)),
                _host(np.empty(rows.size, dtype=np.int32)),
                _host(np.zeros(n, dtype=np.int32)),
                _host(np.empty(n, dtype=np.int32)),
            ],
            outputs=[_host(position), _host(half_width)],
            device="cpu",
        )
        width = int(half_width[0])
        if reuse is not None:
            reuse.band = (position, width)
    else:
        position, width = reuse.band
    if device is None or n * width * width <= _band_work_max(device, reuse is not None):
        stacked = np.empty(rhs.shape)
        stacked[position] = rhs
        solution_np = stacked.reshape(-1)
        band = np.zeros(n * (width + 1))
        wp.launch(
            kernel_holes.serial_band_solve,
            dim=1,
            inputs=[
                rows_wp,
                cols_wp,
                wp.array(np.ascontiguousarray(vals), dtype=wp.float64, device="cpu", copy=False),
                _host(position),
                width,
                wp.array(band, dtype=wp.float64, device="cpu", copy=False),
                wp.array(solution_np, dtype=wp.float64, device="cpu", copy=False),
            ],
            device="cpu",
        )
        return stacked[position]
    import ordito as od
    import ordito.typing as odt
    from ordito._common import read_array

    keys = rows.astype(np.int64) * n + cols
    unique, inverse = np.unique(keys, return_inverse=True)
    values = np.bincount(inverse, weights=vals, minlength=unique.size)
    offsets = np.searchsorted(unique // n, np.arange(n + 1)).astype(np.int32)
    matrix = od.array.bsr_from_csr(
        n,
        n,
        wp.array(offsets, dtype=wp.int32, device=device),
        wp.array((unique % n).astype(np.int32), dtype=wp.int32, device=device),
        wp.array(values, dtype=wp.float64, device=device),
        nnz=int(unique.size),
    )
    if reuse is not None and reuse.factor is not None:
        factor = reuse.factor
        factor.refactor(matrix)
    else:
        points = np.ascontiguousarray(positions, dtype=np.float32)
        factor = od.cholesky.sparse_cholesky(matrix, wp.array(points, dtype=wp.vec3, device=device))
        if reuse is not None:
            reuse.factor = factor
    columns = np.ascontiguousarray(rhs.T)
    rhs_wp = odt.as_array2d(wp.array(columns, dtype=wp.float64, device=device), wp.float64)
    solution = odt.as_array2d(wp.zeros(columns.shape, dtype=wp.float64, device=device), wp.float64)
    factor.solve(rhs_wp, solution, tol=1e-15)
    # The answer feeds the host pipeline's next serial step.
    return read_array(solution).T


def _band_work_max(device: wp.DeviceLike, in_loop: bool) -> int:
    """Return the band factorization's largest worthwhile work against ``device``'s sparse one."""
    if not wp.get_device(device).is_cuda:
        return _BAND_WORK_MAX_CPU
    return _BAND_WORK_MAX_CUDA_LOOP if in_loop else _BAND_WORK_MAX_CUDA


class _Rings(NamedTuple):
    """
    Every listed vertex's ring of half-edges, walked in step.

    ``rows`` / ``edges`` list each ring's half-edges from the vertex's stored edge onward, rows in
    the order given and each row in ring order; ``step`` is an entry's position in its ring, so a
    sum taken step by step adds each row's terms in ring order. ``dest`` is each entry's
    destination vertex and ``counts`` each row's length.
    """

    rows: np.ndarray
    edges: np.ndarray
    step: np.ndarray
    dest: np.ndarray
    counts: np.ndarray


def umbrella_fixed_rim(
    topology: Topology, points: Points, verts: list[int], device: wp.DeviceLike = None
) -> None:
    """Place each vertex of ``verts`` at the mean of its neighbours, the others held fixed."""
    if not verts:
        return
    verts_np = np.asarray(verts, dtype=np.int64)
    rings = _rings(topology, verts_np)
    data = points.data
    index = np.full(topology.size("edge_per_vertex"), -1, dtype=np.int64)
    index[verts_np] = np.arange(verts_np.size)
    col = index[rings.dest]
    free_nbr = col >= 0
    fixed_terms = np.where(free_nbr[:, None], 0.0, data[rings.dest].astype(np.float64))
    rhs = _sum_in_ring_order(rings, fixed_terms, verts_np.size)
    rows = np.concatenate((rings.rows[free_nbr], np.arange(verts_np.size)))
    cols = np.concatenate((col[free_nbr], np.arange(verts_np.size)))
    vals = np.concatenate((np.full(int(free_nbr.sum()), -1.0), rings.counts.astype(np.float64)))
    x = _solve_spd(rows, cols, vals, verts_np.size, rhs, data[verts_np], device)
    data[verts_np] = x.astype(np.float32)


def _rings(topology: Topology, verts: np.ndarray) -> _Rings:
    start = _take(topology, "edge_per_vertex", verts)
    rows_by_step: list[np.ndarray] = []
    edges_by_step: list[np.ndarray] = []
    row = np.arange(verts.size)
    cur = start
    while row.size:
        rows_by_step.append(row)
        edges_by_step.append(cur)
        cur = _take(topology, "nxt", cur)
        more = cur != start[row]
        row, cur = row[more], cur[more]
    step = np.concatenate([np.full(r.size, k) for k, r in enumerate(rows_by_step)])
    rows = np.concatenate(rows_by_step)
    edges = np.concatenate(edges_by_step)
    order = np.lexsort((step, rows))
    rows, edges, step = rows[order], edges[order], step[order]
    dest = _take(topology, "org", edges ^ 1)
    return _Rings(rows, edges, step, dest, np.bincount(rows, minlength=verts.size))


def _sum_in_ring_order(rings: _Rings, terms: np.ndarray, n_rows: int) -> np.ndarray:
    """Sum each row's ``terms`` (entries in row order) one ring step at a time."""
    out = np.zeros((n_rows, *terms.shape[1:]))
    for k in range(int(rings.step.max()) + 1 if rings.step.size else 0):
        at = rings.step == k
        np.add.at(out, rings.rows[at], terms[at])
    return out


def _verts_off_holes(topology: Topology, verts: Collection[int]) -> list[int]:
    """Return the distinct ``verts`` with a face in every sector of their ring, ascending."""
    ids = np.unique(np.fromiter(verts, dtype=np.int64, count=len(verts)))
    rows = np.flatnonzero(_take(topology, "edge_per_vertex", ids) >= 0)
    rings = _rings(topology, ids[rows]) if rows.size else None
    if rings is not None:
        on_hole = rows[rings.rows[_take(topology, "lft", rings.edges) < 0]]
        ids = np.delete(ids, on_hole)
    return ids.tolist()


def _take(topology: Topology, name: str, index: np.ndarray) -> np.ndarray:
    """``getattr(topology, name)[index]``, as ``int64``."""
    return topology.array(name)[index].astype(np.int64)


class _LeastSquaresPlan(NamedTuple):
    """
    What a least-squares fairing of ``n_free`` vertices reads off the connectivity alone.

    ``row_vertices`` lists the free vertices then their first ring, a row of the system each, and
    ``unknown`` holds each vertex's unknown, negative for one not free. ``rows`` and ``cols`` are
    the unknowns every product of the normal equations joins, and ``scratch`` a row's worth of work.
    """

    n_free: int
    row_vertices: wp.array[Any]
    unknown: wp.array[Any]
    rows: np.ndarray
    cols: np.ndarray
    scratch: tuple[wp.array[Any], wp.array[Any], wp.array[Any]]


def _least_squares_plan(topology: Topology, free_list: list[int]) -> _LeastSquaresPlan:
    """Lay out the fairing of the ascending ``free_list`` (``_laplacian_least_squares``)."""
    from ordito.kernels import holes as kernel_holes

    free = np.asarray(free_list, dtype=np.int32)
    index = _host(np.full(topology.size("edge_per_vertex"), -1, dtype=np.int32))
    first_ring = np.empty(index.size, dtype=np.int32)
    counts = np.empty(3, dtype=np.int32)
    wp.launch(
        kernel_holes.serial_fairing_rows,
        dim=1,
        inputs=[topology.native(), _host(free), index],
        outputs=[_host(first_ring), _host(counts)],
        device="cpu",
    )
    n_ring, n_products, longest = counts.tolist()
    row_vertices = _host(np.concatenate((free, np.sort(first_ring[:n_ring]))))
    columns = _host(np.empty(longest + 1, dtype=np.int32))
    rows, cols = np.empty((2, n_products), dtype=np.int32)
    wp.launch(
        kernel_holes.serial_fairing_pattern,
        dim=1,
        inputs=[topology.native(), row_vertices, free.size, index, columns],
        outputs=[_host(rows), _host(cols)],
        device="cpu",
    )
    work = np.empty((2, longest + 1))
    scratch = (columns, _host(work[0], wp.float64), _host(work[1], wp.float64))
    return _LeastSquaresPlan(free.size, row_vertices, index, rows, cols, scratch)


def _laplacian_least_squares(
    topology: Topology,
    plan: _LeastSquaresPlan,
    points: wp.array[Any],
    values: wp.array[Any],
    n_columns: int,
    cotan: bool,
    device: wp.DeviceLike,
    reuse: _HeldFactor | None = None,
) -> np.ndarray:
    """
    Solve for the free values in the least-squares sense, the first ring's ``values`` held fixed.

    Every free vertex and every vertex of their first ring is asked to sit at the weighted mean of
    its neighbours. ``values`` is flat, ``n_columns`` a vertex; weights are clamped cotangents (or
    ones), each row scaled by the reciprocal of its weight sum, and a row whose weights sum to zero
    is zero. A loop over one ``plan`` passes one ``reuse`` (``_solve_spd``).
    """
    from ordito._common import read_array
    from ordito.kernels import holes as kernel_holes

    products = np.empty(plan.rows.size)
    rhs = np.zeros((plan.n_free, n_columns))
    wp.launch(
        kernel_holes.serial_fairing_system,
        dim=1,
        inputs=[
            topology.native(),
            points,
            plan.row_vertices,
            plan.n_free,
            plan.unknown,
            values,
            int(cotan),
            *plan.scratch,
        ],
        outputs=[_host(products, wp.float64), _host(rhs.reshape(-1), wp.float64)],
        device="cpu",
    )
    free = read_array(plan.row_vertices)[: plan.n_free]
    positions = read_array(points)[free]
    return _solve_spd(plan.rows, plan.cols, products, plan.n_free, rhs, positions, device, reuse)


def cotan_fairing(
    topology: Topology, points: Points, verts: list[int], cotan: bool, device: wp.DeviceLike = None
) -> None:
    """
    Fair ``verts`` in the least-squares sense, their first ring held fixed.

    Every vertex of ``verts`` and of their first ring is asked to sit at the weighted mean of its
    neighbours.
    """
    if not verts:
        return
    data = points.data
    free_list = sorted(verts)
    x = _laplacian_least_squares(
        topology,
        _least_squares_plan(topology, free_list),
        _host(data, wp.vec3),
        _host(data.reshape(-1), wp.float32),
        3,
        cotan,
        device,
    )
    data[np.array(free_list)] = x.astype(np.float32)


def smooth_patch(
    topology: Topology,
    points: Points,
    new_verts: list[int],
    new_faces: set[int],
    smooth_rim: bool,
    natural: bool,
    cotan: bool,
    device: wp.DeviceLike = None,
) -> None:
    """Smooth the refined patch's new interior vertices, and its collar when ``natural``."""
    verts = _verts_off_holes(topology, new_verts)
    umbrella_fixed_rim(topology, points, verts, device)
    if not smooth_rim:
        return
    cotan_fairing(topology, points, verts, cotan, device)
    if not natural:
        return
    incident: set[int] = set()
    for f in new_faces:
        e0 = topology.edge_per_face[f]
        if e0 < 0:
            continue
        for e in left_ring(topology, e0):
            g = topology.lft[e ^ 1]
            if g >= 0 and g not in new_faces:
                incident.add(topology.org[e])
                incident.add(topology.org[e ^ 1])
    incident = expand_verts(topology, incident, 5)
    incident = shrink_verts(topology, incident, 2)
    # Leave out every connected component lying wholly inside the set.
    partial = set(incident)
    seen: set[int] = set()
    for v in sorted(incident):
        if v in seen:
            continue
        component = {v}
        stack = [v]
        while stack:
            x = stack.pop()
            for d in _neighbours(topology, x):
                if d not in component:
                    component.add(d)
                    stack.append(d)
        seen |= component
        if component <= incident:
            partial -= component
    incident = partial
    if incident:
        verts = _verts_off_holes(topology, incident)
        umbrella_fixed_rim(topology, points, verts, device)
        cotan_fairing(topology, points, verts, cotan, device)


# ---------------------------------------------------------------------------------------------
# Stitching two holes with a band: a best-first search over rim position pairs
# ---------------------------------------------------------------------------------------------


def stitch_holes(topology: Topology, points: Points, a0: int, b0: int, metric: Metric) -> list[int]:
    """Join the holes left of ``a0`` and ``b0`` with a band of triangles; return its faces."""
    new_faces: list[int] = []
    if topology.lft[a0] >= 0 or topology.lft[b0] >= 0:
        return new_faces
    if a0 < b0:
        a0, b0 = b0, a0
    data = points.data
    org = topology.org
    a_loop = hole_loop(topology, a0)
    b_loop = hole_loop(topology, b0)
    a_at = np.array([org[e] for e in a_loop], dtype=np.int32)
    b_at = np.array([org[e] for e in b_loop], dtype=np.int32)
    closest = np.empty(2, dtype=np.int32)
    distance_sq = np.empty(1)
    from ordito.kernels import holes as kernel_holes

    wp.launch(
        kernel_holes.serial_closest_pair,
        dim=1,
        inputs=[_host(data, wp.vec3), _host(a_at), _host(b_at)],
        outputs=[_host(closest), _host(distance_sq, wp.float64)],
        device="cpu",
    )
    best = float(distance_sq[0])
    ac, bc = a_loop[closest[0]], b_loop[closest[1]]
    na, nb = len(a_loop), len(b_loop)
    a_map: list[int] = []
    a = ac
    for _ in range(na):
        a_map.append(a)
        a = topology.prv[a ^ 1]
    b_map: list[int] = []
    b = bc
    for _ in range(nb):
        b_map.append(b)
        b = topology.nxt[b] ^ 1

    start = float(np.sqrt(best))
    native = None
    if metric.band_id >= 0:
        # The ``(2, 2)`` band-closing edge terms: a last step on loop ``k``, after a first step on
        # A or not. The term ``_band_closing`` adds when the band reaches ``(na, nb)``; its
        # vertices depend only on the loop of the last step and on whether the band's first step
        # advanced on A.
        closing = np.zeros((2, 2))
        if metric.edge is not None:
            for k, last_from in enumerate((org[a_map[(na - 1) % na]], org[b_map[(nb - 1) % nb]])):
                for j, last in enumerate((org[a_map[1 % na]], org[b_map[1 % nb]])):
                    closing[k, j] = _scalar(
                        metric.edge, org[a_map[0]], org[b_map[0]], last_from, last
                    )
        native = _band_search_native(
            topology, data, a_map, b_map, start, closing, metric.band_id, metric.up
        )
    if native is not None:
        prev_a, prev_b = native
    else:
        terms = _band_terms(topology, a_map, b_map, metric)
        prev_a, prev_b = (
            np.array(t, dtype=np.int32)
            for t in _band_search(na, nb, start, terms, metric, topology, a_map, b_map)
        )

    first = topology.size("edge_per_face")
    topology.reserve(n_half=2 * (na + nb + 1), n_faces=na + nb + 1)
    wp.launch(
        kernel_holes.serial_add_strip,
        dim=1,
        inputs=[
            topology.native(),
            _host(np.array(a_map, dtype=np.int32)),
            bc,
            _host(np.ascontiguousarray(prev_a)),
            _host(np.ascontiguousarray(prev_b)),
        ],
        device="cpu",
    )
    _take_new_faces(topology, first, new_faces)
    return new_faces


class _BandTerms(NamedTuple):
    """
    Every metric term the band search can add, by state ``(a, b)``, as ``(.., na + 1, nb + 1)``.

    ``tri[k]`` is the triangle made by advancing on loop ``k`` (0 for A, 1 for B);
    ``closing[2 k + j]`` the edge term against the triangle the state was reached by, a step on
    loop ``j``; ``opening[k]`` the edge term against the existing triangle across the rim edge
    passed, where ``has_opening[k]``. A metric with no triangle (edge) term has ``tri`` (the
    others) ``None``.
    """

    tri: np.ndarray | None
    closing: np.ndarray | None
    opening: np.ndarray | None
    has_opening: np.ndarray | None


def _band_terms(
    topology: Topology, a_map: list[int], b_map: list[int], metric: Metric
) -> _BandTerms:
    na, nb = len(a_map), len(b_map)
    org = topology.org
    av = np.array([org[e] for e in a_map], dtype=np.int64)
    bv = np.array([org[e] for e in b_map], dtype=np.int64)
    ga, gb = np.meshgrid(np.arange(na + 1), np.arange(nb + 1), indexing="ij")
    a0, b0 = av[ga % na], bv[gb % nb]
    a1, b1 = av[(ga + 1) % na], bv[(gb + 1) % nb]
    triangle, edge = metric.triangle, metric.edge
    tri = closing = opening = has_opening = None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if triangle is not None:
            tri = np.stack((triangle(a0, b0, a1), triangle(a0, b0, b1)))
        if edge is not None:
            from_a = av[(ga - 1) % na]
            from_b = bv[(gb - 1) % nb]
            closing = np.stack(
                (
                    edge(a0, b0, from_a, a1),
                    edge(a0, b0, from_b, a1),
                    edge(a0, b0, from_a, b1),
                    edge(a0, b0, from_b, b1),
                )
            )

            def across(loop: list[int], idx: np.ndarray) -> np.ndarray:
                vert = np.array(
                    [org[topology.prv[e] ^ 1] if topology.lft[e ^ 1] >= 0 else -1 for e in loop],
                    dtype=np.int64,
                )
                return vert[idx]

            op_a = across(a_map, ga % na)
            op_b = across(b_map, (gb + 1) % nb)
            opening = np.stack(
                (edge(a1, a0, np.maximum(op_a, 0), b0), edge(b0, b1, np.maximum(op_b, 0), a0))
            )
            has_opening = np.stack((op_a >= 0, op_b >= 0))
    return _BandTerms(tri, closing, opening, has_opening)


def _band_search_native(
    topology: Topology,
    points: np.ndarray,
    a_map: list[int],
    b_map: list[int],
    start: float,
    close_terms: np.ndarray,
    metric_id: int,
    up: tuple[float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Run the band search natively (``kernels/holes.serial_band_search``), in one CPU thread.

    The kernel forms each metric term as the search reaches its state. Returns each state's
    predecessor tables, or ``None`` when the queue outgrew its capacity.
    """
    from ordito.kernels import holes as kernel_holes

    org = topology.org
    na, nb = len(a_map), len(b_map)
    shape = (na + 1, nb + 1)

    def across(loop: list[int]) -> np.ndarray:
        return np.array(
            [org[topology.prv[e] ^ 1] if topology.lft[e ^ 1] >= 0 else -1 for e in loop],
            dtype=np.int32,
        )

    q = kernel_holes.BandSearch()
    q.points = wp.array(points, dtype=wp.vec3, device="cpu")
    q.a_vert = wp.array(np.array([org[e] for e in a_map], dtype=np.int32), device="cpu")
    q.b_vert = wp.array(np.array([org[e] for e in b_map], dtype=np.int32), device="cpu")
    q.a_across = wp.array(across(a_map), device="cpu")
    q.b_across = wp.array(across(b_map), device="cpu")
    q.a_normal = _host(np.empty((na, 3), dtype=np.float32), wp.vec3)
    q.b_normal = _host(np.empty((nb, 3), dtype=np.float32), wp.vec3)
    q.metric = metric_id
    u = np.asarray(up if up is not None else (0.0, 0.0, 1.0), dtype=np.float32).astype(np.float64)
    length = float(np.sqrt(_lsq(u)))
    unit = u * (1.0 / length) if length > 0 else np.zeros(3)
    q.up = wp.vec3d(*(float(x) for x in unit))
    q.close_term = wp.array(close_terms, dtype=wp.float64, device="cpu")
    weight = np.full(shape, _DBL_MAX)
    prev_a = np.full(shape, -1, dtype=np.int32)
    prev_b = np.full(shape, -1, dtype=np.int32)
    q.weight = wp.array(weight, dtype=wp.float64, device="cpu", copy=False)
    q.prev_a = wp.array(prev_a, dtype=wp.int32, device="cpu", copy=False)
    q.prev_b = wp.array(prev_b, dtype=wp.int32, device="cpu", copy=False)
    capacity = 4 * (na + 1) * (nb + 1) + 16
    q.heap = _host(np.empty((capacity, 2)), wp.vec2d)
    status = np.zeros(2, dtype=np.int32)
    q.status = wp.array(status, dtype=wp.int32, device="cpu", copy=False)
    wp.launch(kernel_holes.serial_band_search, dim=1, inputs=[q, float(start)], device="cpu")
    if status[1] != 0:
        return None
    return prev_a, prev_b


def _band_search(
    na: int,
    nb: int,
    start: float,
    terms: _BandTerms,
    metric: Metric,
    topology: Topology,
    a_map: list[int],
    b_map: list[int],
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Search the band best first from ``(0, 0)`` to ``(na, nb)``: each state's predecessor.

    A state is updated only by a strictly lighter path, and the queue holds snapshots.
    """
    weight = [[_DBL_MAX] * (nb + 1) for _ in range(na + 1)]
    prev_a = [[-1] * (nb + 1) for _ in range(na + 1)]
    prev_b = [[-1] * (nb + 1) for _ in range(na + 1)]
    weight[0][0] = start
    tri = terms.tri.tolist() if terms.tri is not None else None
    closing = None
    opening = None
    if terms.closing is not None and terms.opening is not None and terms.has_opening is not None:
        closing = [[terms.closing[2 * k + j].tolist() for j in (0, 1)] for k in (0, 1)]
        opening = [
            [
                [t if ok else None for t, ok in zip(row_t, row_ok, strict=True)]
                for row_t, row_ok in zip(
                    terms.opening[k].tolist(), terms.has_opening[k].tolist(), strict=True
                )
            ]
            for k in (0, 1)
        ]
    use_max = metric.use_max
    heap: list[_HeapItem] = []
    _heap_push(heap, (start, 0, 0, -1, -1))
    while heap:
        w, a, b, pa, pb = _heap_pop(heap)
        if a == na and b == nb:
            break
        came = -1
        if pa != -1 and pb != -1:
            if pa % na != a % na:
                came = 0
            elif pb % nb != b % nb:
                came = 1
        for k in (0, 1):
            xa, xb = (a + 1, b) if k == 0 else (a, b + 1)
            if xa > na or xb > nb or (xa == na and xb == 0) or (xb == nb and xa == 0):
                continue
            total = w
            if tri is not None:
                t = tri[k][a][b]
                total = max(total, t) if use_max else total + t
            if closing is not None and opening is not None:
                if came >= 0:
                    t = closing[k][came][a][b]
                    total = max(total, t) if use_max else total + t
                t = opening[k][a][b]
                if t is not None:  # the rim edge passed has a triangle across it
                    total = max(total, t) if use_max else total + t
            if total >= weight[xa][xb]:
                continue
            weight[xa][xb] = total
            prev_a[xa][xb] = a
            prev_b[xa][xb] = b
            if xa == na and xb == nb and metric.edge is not None:
                total = _band_closing(
                    weight, prev_a, prev_b, topology, a_map, b_map, metric, k, a, b
                )
                weight[xa][xb] = total
            _heap_push(heap, (total, xa, xb, a, b))
    return prev_a, prev_b


# The band search's queue is a list kept as a binary heap by the two functions below, a min-heap on
# the weight whose sifts are ``std::priority_queue``'s, so equal weights pop in the order the
# reference pops them, which the band search's result can depend on. ``heapq`` sifts the same way
# but orders by the whole tuple, breaking a weight tie on the state, which no key added to the
# items can undo: the reference's tie order is a property of the heap's shape, not of the items.
_HeapItem = tuple[float, int, int, int, int]  # (weight, a, b, prev_a, prev_b)


def _heap_push(c: list[_HeapItem], value: _HeapItem) -> None:
    c.append(value)
    _sift_up(c, len(c) - 1, value)


def _heap_pop(c: list[_HeapItem]) -> _HeapItem:
    """Remove and return the lightest item."""
    top = c[0]
    last = len(c) - 1
    value = c[last]
    c[last] = c[0]
    length = last
    hole = 0
    second = 0
    while second < (length - 1) // 2:
        second = 2 * (second + 1)
        if c[second][0] > c[second - 1][0]:
            second -= 1
        c[hole] = c[second]
        hole = second
    if (length & 1) == 0 and second == (length - 2) // 2:
        second = 2 * (second + 1)
        c[hole] = c[second - 1]
        hole = second - 1
    _sift_up(c, hole, value)
    c.pop()
    return top


def _sift_up(c: list[_HeapItem], hole: int, value: _HeapItem) -> None:
    parent = (hole - 1) // 2
    while hole > 0 and c[parent][0] > value[0]:
        c[hole] = c[parent]
        hole = parent
        parent = (hole - 1) // 2
    c[hole] = value


def _band_closing(
    weight: list[list[float]],
    prev_a: list[list[int]],
    prev_b: list[list[int]],
    topology: Topology,
    a_map: list[int],
    b_map: list[int],
    metric: Metric,
    k: int,
    a: int,
    b: int,
) -> float:
    """Add the edge term where the band closes, between its last and its first triangle."""
    na, nb = len(a_map), len(b_map)
    org = topology.org
    # The last step's vertex on the loop it advanced from: A's after advancing on A, else B's.
    b_vert = org[a_map[a % na]] if k == 0 else org[b_map[b % nb]]
    spin = (-1, -1)
    x, y = a, b
    while prev_a[x][y] != -1 and prev_b[x][y] != -1:
        spin = (x, y)
        x, y = prev_a[x][y], prev_b[x][y]
    last = org[a_map[1]] if spin[0] == 1 else org[b_map[1]]
    term = _scalar(metric.edge, org[a_map[0]], org[b_map[0]], b_vert, last)
    w = weight[na][nb]
    return float(max(w, term) if metric.use_max else w + term)


def _scalar(fn: Term | None, *verts: int) -> float:
    assert fn is not None
    return float(fn(*(np.array([v]) for v in verts))[0])


# ---------------------------------------------------------------------------------------------
# A smooth bridge between two rim edges: a quadrangle split along a fitted spline
# ---------------------------------------------------------------------------------------------


def _is_left_quad(topology: Topology, e: int) -> bool:
    a = topology.prv[e ^ 1]
    if a == e:
        return False
    b = topology.prv[a ^ 1]
    if b == e:
        return False
    c = topology.prv[b ^ 1]
    if c == e:
        return False
    return topology.prv[c ^ 1] == e


def _quad_bridge(topology: Topology, a: int, b: int, new_faces: list[int]) -> tuple[int, int]:
    """Join rim edges ``a`` and ``b`` with one face; return the two new rim edges (``-1`` none)."""
    na = nb = -1
    if a == b:
        return na, nb
    swapped = False
    if topology.prv[b ^ 1] == a:
        swapped = True
        a, b = b, a
    if topology.prv[a ^ 1] == b:
        if not is_left_tri(topology, a):
            b_dest = topology.org[b ^ 1]
            i = topology.nxt[a]
            while i != a:
                if topology.org[i ^ 1] == b_dest:
                    return na, nb
                i = topology.nxt[i]
            e = topology.make_edge()
            topology.splice(a, e)
            topology.splice(topology.prv[b ^ 1], e ^ 1)
            if swapped:
                nb = e
            else:
                na = e
        f = topology.add_face()
        topology.set_left(a, f)
        new_faces.append(f)
        return na, nb
    b_org, b_dest = topology.org[b], topology.org[b ^ 1]
    for start in (a, a ^ 1):
        for e in org_ring(topology, start):
            if topology.org[e ^ 1] in (b_org, b_dest):
                return na, nb
    c = topology.make_edge()
    e = topology.make_edge()
    topology.splice(topology.prv[a ^ 1], c)
    topology.splice(a, e ^ 1)
    na = e ^ 1
    topology.splice(topology.prv[b ^ 1], e)
    topology.splice(b, c ^ 1)
    nb = c ^ 1
    f = topology.add_face()
    topology.set_left(a, f)
    new_faces.append(f)
    return na, nb


def _resample(
    contour: list[np.ndarray], marks: list[bool], step: np.float32, normals: list[np.ndarray]
) -> tuple[list[np.ndarray], list[bool], list[np.ndarray]]:
    out = [contour[0]]
    out_marks = [True]
    out_normals = [normals[0]]
    i = 0
    while i + 1 < len(contour):
        i1 = i
        distance = F32(0)
        i1 += 1
        while i1 < len(contour):
            distance = distance + np.sqrt(_lsq(contour[i1 - 1] - contour[i1]))
            if marks[i1]:
                break
            i1 += 1
        mid = int(distance / step)
        if mid > 0:
            sub = distance / F32(mid + 1)
            remaining = sub
            i2 = i
            p = contour[i2]
            n = normals[i2]
            while i2 < i1:
                seg = np.sqrt(_lsq(contour[i2 + 1] - p))
                if seg <= remaining:
                    remaining = remaining - seg
                    i2 += 1
                    p = contour[i2]
                    n = normals[i2]
                    continue
                t = remaining / seg
                p = (F32(1) - t) * p + t * contour[i2 + 1]
                out.append(p)
                out_marks.append(False)
                n = _normalized((F32(1) - t) * n + t * normals[i2 + 1])
                out_normals.append(n)
                remaining = sub
        i = i1
        out.append(contour[i])
        out_marks.append(True)
        out_normals.append(normals[i])
    return out, out_marks, out_normals


def smooth_bridge(topology: Topology, points: Points, a: int, b: int, step: float) -> list[int]:
    """Bridge rim edges ``a`` and ``b`` with a strip split along a spline; return its faces."""
    new_faces: list[int] = []
    na, nb = _quad_bridge(topology, a, b, new_faces)
    if na < 0 and nb < 0:
        return new_faces
    data = points.data
    step_f = F32(step)

    def center(e: int) -> np.ndarray:
        return F32(0.5) * data[topology.org[e ^ 1]] + F32(0.5) * data[topology.org[e]]

    def edge_vector(e: int) -> np.ndarray:
        return data[topology.org[e ^ 1]] - data[topology.org[e]]

    def left_tangent(e: int) -> np.ndarray:
        x, y, z = tri_verts(topology, e)
        normal = _normalized(_cross(data[y] - data[x], data[z] - data[x]))
        return _cross(normal, _normalized(edge_vector(e)))

    center_a, center_b = center(a), center(b)
    tangent_a, tangent_b = left_tangent(a ^ 1), left_tangent(b ^ 1)
    dir_a = _normalized(edge_vector(a))
    dir_b = _normalized(edge_vector(b ^ 1))
    tangent_step = F32(0.99) * step_f
    control = [
        center_a + tangent_step * tangent_a,
        center_a,
        center_b,
        center_b + tangent_step * tangent_b,
    ]
    normals = [dir_a, dir_a, dir_b, dir_b]
    contour = list(control)
    marks = [True] * 4
    for it in range(3):
        if it > 0:
            k = 0
            for j, m in enumerate(marks):
                if m:
                    contour[j] = control[k]
                    k += 1
        contour, marks, normals = _resample(contour, marks, step_f, normals)
        # Fair the polyline in the least-squares sense: zero second differences, the marked points
        # held with weight 10.
        size = len(contour)
        rows: list[np.ndarray] = []
        rhs: list[np.ndarray] = []
        for i in range(size - 2):
            row = np.zeros(size)
            row[i], row[i + 1], row[i + 2] = -0.5, 1.0, -0.5
            rows.append(row)
            rhs.append(np.zeros(3))
        for i in range(size):
            if marks[i]:
                row = np.zeros(size)
                row[i] = 10.0
                rows.append(row)
                rhs.append((F32(10.0) * contour[i]).astype(np.float64))
        c = np.array(rows)
        r = np.array(rhs)
        x = np.linalg.solve(c.T @ c, c.T @ r)
        contour = [x[i].astype(np.float32) for i in range(size)]

    ca = na
    region = set(new_faces)
    mid = len(normals) - 4
    if mid > 0:
        len_a = np.sqrt(_lsq(edge_vector(a)))
        len_b = np.sqrt(_lsq(edge_vector(b)))
        for i in range(mid):
            u = F32(i + 1) / F32(mid + 1)
            length = (F32(1) - u) * len_a + u * len_b
            if ca >= 0:
                p = contour[i + 2] - (F32(0.5) * length) * normals[i + 2]
                e = topology.split_edge(ca, region)
                set_point(points, topology.org[ca], p)
                if topology.vertex_rows is not None:
                    topology.vertex_rows.replaced[topology.org[ca]] = {}
                if i == 0:
                    na = e
            if nb >= 0:
                p = contour[i + 2] + (F32(0.5) * length) * normals[i + 2]
                topology.split_edge(nb ^ 1, region)
                set_point(points, topology.org[nb ^ 1], p)
                if topology.vertex_rows is not None:
                    topology.vertex_rows.replaced[topology.org[nb ^ 1]] = {}
    new_faces = sorted(region)
    if ca >= 0 and _is_left_quad(topology, ca ^ 1):
        # Split the quadrangle left of ``ca ^ 1`` along a new diagonal.
        q = topology.prv[ca]
        d = topology.make_edge()
        topology.splice(topology.prv[q ^ 1], d)
        topology.splice(topology.nxt[q] ^ 1, d ^ 1)
        f = topology.add_face()
        topology.set_left(d ^ 1, f)
        new_faces.append(f)
    return new_faces


# ---------------------------------------------------------------------------------------------
# Straightening a region's rim: band flips, then a harmonic field's zero set
# ---------------------------------------------------------------------------------------------


def smooth_region_rim(
    topology: Topology,
    points: Points,
    sides: np.ndarray,
    region: np.ndarray,
    iterations: int,
    device: wp.DeviceLike = None,
) -> None:
    """
    Flip the rim band of the face ``region``, then slide its vertices onto a level set.

    ``region`` is ``(n_faces,)`` ``int32`` flags, and ``sides`` each vertex's bits: 1 with a face in
    the region, 2 with a face outside it. The steps read the band's vertices, their first ring and
    the faces around either, and flip edges between those vertices only.
    """
    from ordito.kernels import holes as kernel_holes

    free = (sides == 3).astype(np.int32)
    if iterations <= 0 or not free.any():
        return
    field = np.where(sides & 1, F32(-1), F32(1)).astype(np.float32)
    # A component whose every vertex is free would leave the system singular: fix it. A component
    # holding a fixed vertex is one where some free vertex has a fixed neighbour, so the search
    # stays inside the free set.
    free_wp = _host(free)
    wp.launch(
        kernel_holes.serial_pin_free_components,
        dim=1,
        inputs=[topology.native(), free_wp, _host(np.empty(free.size, dtype=np.int32))],
        device="cpu",
    )
    free_list = np.flatnonzero(free).astype(np.int32)
    if not free_list.size:
        return
    mesh = _native_mesh(topology, points, region)
    free_list_wp = _host(free_list)
    wp.launch(
        kernel_holes.serial_rim_flips, dim=1, inputs=[mesh, free_wp, free_list_wp], device="cpu"
    )
    data = points.data
    field_wp = _host(field, wp.float32)
    moved = np.empty((free_list.size, 3), dtype=np.float32)
    moved_wp = _host(moved, wp.vec3)
    # Every iteration solves over the same pattern: only the cotangents move.
    plan = _least_squares_plan(topology, free_list.tolist())
    reuse = _HeldFactor()
    for _ in range(iterations):
        # The least-squares cotangent-harmonic values of ``field`` at the free vertices, the rest
        # fixed.
        x = _laplacian_least_squares(topology, plan, mesh.points, field_wp, 1, True, device, reuse)
        field[free_list] = x[:, 0].astype(np.float32)
        wp.launch(
            kernel_holes.rim_slide,
            dim=free_list.size,
            inputs=[mesh, field_wp, free_list_wp],
            outputs=[moved_wp],
            device="cpu",
        )
        data[free_list] = data[free_list] + F32(0.75) * (moved - data[free_list])


# ---------------------------------------------------------------------------------------------
# Replacing a face region: its boundary loops, the deletion, a fill of each loop
# ---------------------------------------------------------------------------------------------


def region_boundary_loops(topology: Topology, region: set[int]) -> list[list[int]]:
    """Return the region's left boundary loops (leftmost turns), cut at repeated vertices."""
    reported: set[int] = set()
    loops: list[list[int]] = []
    # The left boundary edges, found in one vectorized pass: a left face in the region, the right
    # face not. Only these start a loop, in increasing id order as the full scan met them.
    lft = topology.array("lft").astype(np.int64)
    in_region = np.zeros(topology.size("edge_per_face") + 1, dtype=bool)
    in_region[np.fromiter(region, dtype=np.int64, count=len(region))] = True
    left_in = in_region[lft]  # an empty face (-1) reads the trailing False slot
    left_boundary = left_in & ~left_in[np.arange(lft.size) ^ 1]
    starts = np.flatnonzero(left_boundary)
    for e in starts.tolist():
        if e in reported:
            continue
        loop = []
        x = e
        while True:
            loop.append(x)
            reported.add(x)
            x = topology.prv[x ^ 1]
            while not left_boundary[x]:
                x = topology.prv[x]
            if x == e:
                break
        loops.append(loop)
    out: list[list[int]] = []
    for loop in loops:
        while True:
            seen: dict[int, int] = {}
            split = False
            for i, x in enumerate(loop):
                v = topology.org[x]
                if v in seen:
                    out.append(loop[seen[v] : i])
                    del loop[seen[v] : i]
                    split = True
                    break
                seen[v] = i
            if not split:
                out.append(loop)
                break
    return out


def delete_region_keep_rims(topology: Topology, region: set[int]) -> list[list[int]]:
    """Delete the faces of ``region`` keeping its rims; return the rims with a face outside."""
    loops = region_boundary_loops(topology, region)
    kept: list[list[int]] = []
    keep_edges: set[int] = set()
    lft = topology.lft
    for loop in loops:
        if all(lft[x ^ 1] < 0 for x in loop):
            continue
        keep_edges.update(x >> 1 for x in loop)
        kept.append(loop)
    from ordito.kernels import holes as kernel_holes

    faces = np.array(sorted(region), dtype=np.int32)
    if faces.size:
        keep = np.zeros(topology.size("nxt") // 2, dtype=np.int32)
        keep[np.fromiter(keep_edges, dtype=np.int64, count=len(keep_edges))] = 1
        wp.launch(
            kernel_holes.serial_delete_faces,
            dim=1,
            inputs=[
                _native_mesh(topology, None),
                wp.array(faces, dtype=wp.int32, device="cpu"),
                wp.array(keep, dtype=wp.int32, device="cpu"),
            ],
            device="cpu",
        )
    return kept


# ---------------------------------------------------------------------------------------------
# Whole operations, from host arrays to host arrays
# ---------------------------------------------------------------------------------------------


class Result(NamedTuple):
    """An edited mesh on the host: positions, triangles, the patch and where things came from."""

    vertices: np.ndarray
    faces: np.ndarray
    patch: np.ndarray
    sources: np.ndarray | None
    weights: np.ndarray | None
    face_source: np.ndarray | None


def _result(
    topology: Topology, points: Points, patch: set[int], n_input: int, was_valid: np.ndarray
) -> Result:
    """
    Export the edited mesh: faces and vertices in id order.

    A vertex the edit deleted is dropped; an input vertex no face ever used is kept.
    """
    keep = topology.array("edge_per_vertex") >= 0
    n_total = keep.size
    keep[:n_input] |= ~was_valid
    tris = triangles(topology)
    valid_face = tris[:, 0] >= 0
    faces = tris if valid_face.all() else tris[valid_face]
    if not keep.all():
        faces = (np.cumsum(keep, dtype=np.int32) - 1)[faces]
    vertices = points.data[: points.size][:n_total][keep].copy()
    in_patch = np.zeros(valid_face.size, dtype=bool)
    in_patch[np.fromiter(patch, dtype=np.int64, count=len(patch))] = True
    patch_mask = in_patch[valid_face]
    sources = weights = face_source = None
    if topology.vertex_rows is not None and topology.face_source is not None:
        # ``(n_kept, width)`` sources (``-1`` padded) and weights of the kept rows.
        rows = topology.vertex_rows
        kept = np.flatnonzero(keep)
        replaced = {r: rows.replaced[v] for r, v in enumerate(kept.tolist()) if v in rows.replaced}
        width = max(1, max((len(row) for row in replaced.values()), default=1))
        sources = np.full((kept.size, width), -1, dtype=np.int32)
        weights = np.zeros((kept.size, width), dtype=np.float32)
        own = kept < rows.n_identity
        sources[own, 0] = kept[own]
        weights[own, 0] = 1.0
        for r, row in replaced.items():
            sources[r] = -1
            weights[r] = 0.0
            for k, (v, w) in enumerate(sorted(row.items())):
                sources[r, k] = v
                weights[r, k] = w
        face_source = np.array(topology.face_source, dtype=np.int32)[valid_face]
    return Result(vertices, faces, patch_mask, sources, weights, face_source)


def _start(
    vertices: np.ndarray, faces: np.ndarray, track: bool, device: wp.DeviceLike = None
) -> tuple[Topology, Points, np.ndarray]:
    """
    Build the half-edge structure of the input, on ``device`` where that pays, and its positions.

    Raises
    ------
    ValueError
        If a face cannot be linked: a repeated corner, an edge shared by three or more faces or
        by two wound the same way, or a vertex whose faces form several separate fans.
    """
    n = vertices.shape[0]
    topology = build(faces, n, device)
    epf = topology.array("edge_per_face")
    unplaced = int(np.count_nonzero(epf < 0)) + faces.shape[0] - epf.shape[0]
    if unplaced:
        raise ValueError(
            f"method='meshlib' needs an oriented manifold mesh: {unplaced} face(s) cannot be "
            "linked (a repeated corner, an edge in three or more faces or wound the same way "
            "twice, or a vertex whose faces form separate fans)"
        )
    if track:
        topology.vertex_rows = _VertexRows(topology.size("edge_per_vertex"), {})
        topology.face_source = list(range(topology.size("edge_per_face")))
    was_valid = topology.array("edge_per_vertex")[:n] >= 0
    return topology, point_table(vertices), was_valid


def _refine_and_smooth(
    topology: Topology,
    points: Points,
    new_faces: list[int],
    max_edge: float,
    max_splits: int,
    max_angle: float,
    smooth_curvature: bool,
    smooth_rim: bool,
    natural: bool,
    cotan: bool,
    device: wp.DeviceLike,
) -> set[int]:
    region = set(new_faces)
    new_verts: list[int] = []
    subdivide(topology, points, region, max_edge, max_splits, max_angle, new_verts)
    if smooth_curvature:
        smooth_patch(topology, points, new_verts, region, smooth_rim, natural, cotan, device)
    return region


def _loop_length(topology: Topology, data: np.ndarray, loop: list[int]) -> float:
    start, end = _edge_ends(topology, data, loop)
    # A running sum: its terms add in loop order.
    return float(np.cumsum(np.sqrt(_lsq(end - start)), dtype=np.float64)[-1])


def _edge_ends(
    topology: Topology, data: np.ndarray, edges: Iterable[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions each half-edge of ``edges`` runs from and to."""
    ids = np.array(list(edges), dtype=np.int64)
    org = topology.array("org")
    return data[org[ids]], data[org[ids ^ 1]]


def fill_holes(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    metric: str,
    triangulate_only: bool,
    max_edge: float | None,
    max_splits: int,
    max_angle: float,
    smooth_curvature: bool,
    natural: bool,
    cotan: bool,
    avoid_existing: bool,
    smooth_rim: bool,
    preserve_largest: bool,
    track: bool,
    device: wp.DeviceLike = None,
) -> Result:
    """Fill every hole one at a time in rim id order: triangulate, refine, smooth."""
    topology, points, was_valid = _start(vertices, faces, track, device)
    holes = hole_representatives(topology)
    loops = [hole_loop(topology, h) for h in holes]
    if preserve_largest:
        fillable = [i for i, loop in enumerate(loops) if len(loop) >= 3]
        if fillable:
            lengths = [_loop_length(topology, points.data, loops[i]) for i in fillable]
            drop = fillable[int(np.argmax(lengths))]
            holes = holes[:drop] + holes[drop + 1 :]
            loops = loops[:drop] + loops[drop + 1 :]
    target = max_edge
    if target is None:
        edges = [x for loop in loops if len(loop) >= 3 for x in loop]
        target = _loop_length(topology, points.data, edges) / len(edges) if edges else 0.0
    patch: set[int] = set()
    for a0 in holes:
        new_faces = fill_hole(topology, points, a0, metric, smooth_rim, avoid_existing, device)
        if triangulate_only or not new_faces:
            patch.update(new_faces)
            continue
        patch |= _refine_and_smooth(
            topology,
            points,
            new_faces,
            target,
            max_splits,
            max_angle,
            smooth_curvature,
            smooth_rim,
            natural,
            cotan,
            device,
        )
    return _result(topology, points, patch, vertices.shape[0], was_valid)


def refill(
    vertices: np.ndarray,
    faces: np.ndarray,
    region_mask: np.ndarray,
    *,
    metric: str,
    triangulate_only: bool,
    max_edge: float | None,
    smooth_curvature: bool,
    track: bool,
    device: wp.DeviceLike = None,
) -> Result:
    """Delete the face region, then fill each rim it opened from that rim's first edge."""
    topology, points, was_valid = _start(vertices, faces, track, device)
    loops = delete_region_keep_rims(topology, set(np.flatnonzero(region_mask).tolist()))
    patch: set[int] = set()
    for loop in loops:
        target = max_edge
        if target is None or target <= 0:
            target = float(F32(_loop_length(topology, points.data, loop) / len(loop)) * F32(1.5))
        if topology.lft[loop[0]] >= 0:
            continue
        new_faces = fill_hole(topology, points, loop[0], metric, True, True, device)
        if triangulate_only or not new_faces:
            patch.update(new_faces)
            continue
        patch |= _refine_and_smooth(
            topology,
            points,
            new_faces,
            target,
            1000,
            float(F32(30) * _PI_F / F32(180)),
            smooth_curvature,
            True,
            False,
            True,
            device,
        )
    return _result(topology, points, patch, vertices.shape[0], was_valid)


def stitch(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_vertices_a: int,
    *,
    metric: str,
    up: tuple[float, float, float] | None,
    triangulate_only: bool,
    max_edge: float | None,
    max_splits: int,
    max_angle: float,
    smooth_curvature: bool,
    natural: bool,
    cotan: bool,
    track: bool,
    device: wp.DeviceLike = None,
) -> Result:
    """Band the one hole of the first ``n_vertices_a`` vertices to the hole of the rest."""
    topology, points, was_valid = _start(vertices, faces, track, device)
    holes = hole_representatives(topology)
    a0 = next(h for h in holes if topology.org[h] < n_vertices_a)
    b0 = next(h for h in holes if topology.org[h] >= n_vertices_a)
    target = max_edge
    if target is None:
        edges = hole_loop(topology, a0) + hole_loop(topology, b0)
        target = _loop_length(topology, points.data, edges) / len(edges)
    new_faces = stitch_holes(
        topology, points, a0, b0, stitch_metric(metric, points.data[: points.size], up)
    )
    patch = set(new_faces)
    if not triangulate_only and new_faces:
        patch = _refine_and_smooth(
            topology,
            points,
            new_faces,
            target,
            max_splits,
            max_angle,
            smooth_curvature,
            True,
            natural,
            cotan,
            device,
        )
    return _result(topology, points, patch, vertices.shape[0], was_valid)


def _rim_half_edge(topology: Topology, u: int, v: int) -> int:
    e = find_edge(topology, u, v)
    if e >= 0 and topology.lft[e] < 0:
        return e
    e = find_edge(topology, v, u)
    return e if e >= 0 and topology.lft[e] < 0 else -1


def bridge(
    vertices: np.ndarray,
    faces: np.ndarray,
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    step: float,
    *,
    track: bool,
    device: wp.DeviceLike = None,
) -> Result:
    """Bridge the rim edges ``edge_a`` and ``edge_b`` (vertex pairs) with a smooth strip."""
    topology, points, was_valid = _start(vertices, faces, track, device)
    a = _rim_half_edge(topology, *edge_a)
    b = _rim_half_edge(topology, *edge_b)
    patch = set(smooth_bridge(topology, points, a, b, step)) if a >= 0 and b >= 0 else set()
    return _result(topology, points, patch, vertices.shape[0], was_valid)


def rim_smooth(
    vertices: wp.array[Any], faces: wp.array[Any], region: wp.array[Any], iterations: int
) -> tuple[wp.array[Any], wp.array[Any]]:
    """
    Straighten the rim of the face region: band flips, then level-set slides.

    The steps run on the host, each flip rewriting the rings the next one walks. From
    ``_MIN_CORNER_BUILD`` faces on a CUDA device, which numbers the edges itself, only the faces
    around the rim are read back and written.
    """
    from ordito._common import read_array

    device = wp.get_device(faces.device)
    if device.is_cuda and faces.size // 3 >= _MIN_CORNER_BUILD:
        smoothed = _rim_smooth_piece(vertices, faces, region, iterations)
        if smoothed is not None:
            return smoothed
    # The host steps walk the whole mesh here.
    positions = read_array(vertices)
    tris = read_array(faces).reshape(-1, 3)
    topology, points, _ = _start(positions, tris, False, device)
    selected = read_array(region)
    sides = np.zeros(topology.size("edge_per_vertex"), dtype=np.int32)
    sides[tris[selected].reshape(-1)] = 1
    outside = np.zeros(sides.size, dtype=bool)
    outside[tris[~selected].reshape(-1)] = True
    sides[outside] |= 2
    smooth_region_rim(topology, points, sides, selected.astype(np.int32), iterations, device)
    return (
        wp.array(points.data[: vertices.size], dtype=wp.vec3, device=device),
        wp.array(triangles(topology).reshape(-1), dtype=wp.int32, device=device),
    )


def _rim_smooth_piece(  # cuda only
    vertices: wp.array[Any], faces: wp.array[Any], region: wp.array[Any], iterations: int
) -> tuple[wp.array[Any], wp.array[Any]] | None:
    """
    ``rim_smooth`` over the faces around the rim alone, cut out of the mesh's records on the device.

    The cut keeps every id order, so the answer is the whole mesh's. ``None`` where the device does
    not build the records (``_records_on_device``).
    """
    from ordito import _launch
    from ordito._common import read_array, read_scalar
    from ordito.kernels import halfedge as kernel_halfedge
    from ordito.kernels.algorithms import mesh_builder as kernel_mesh_builder

    device = faces.device
    n_vertices, n_faces = vertices.size, faces.size // 3
    built = _records_on_device(faces, n_vertices)
    if built is None:
        return None
    records, n_half = built
    n_edges = n_half // 2
    marks = wp.zeros(2 * n_vertices, dtype=wp.int32, device=device)
    sides, ring = _launch.view(marks, 0, n_vertices), _launch.view(marks, n_vertices, marks.size)
    _launch.launch(
        kernel_mesh_builder.mark_vertex_sides,
        dim=n_faces,
        inputs=[faces, region],
        outputs=[sides],
        device=device,
    )
    _launch.launch(
        kernel_mesh_builder.mark_rim_ring,
        dim=n_faces,
        inputs=[faces, sides],
        outputs=[ring],
        device=device,
    )
    slots = wp.zeros(n_edges + n_vertices + n_faces + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_mesh_builder.mark_rim_piece,
        dim=n_faces,
        inputs=[records, faces, ring, n_edges],
        outputs=[slots],
        device=device,
    )
    _launch.array_scan(slots, slots, inclusive=False)
    # How much of the mesh the host is handed: it sizes the piece's buffers.
    kept_edges = int(read_scalar(slots, n_edges))
    kept_vertices = int(read_scalar(slots, n_edges + n_vertices)) - kept_edges
    kept_faces = int(read_scalar(slots)) - kept_edges - kept_vertices
    if kept_faces == 0 or iterations == 0:
        return _launch.clone(vertices), _launch.clone(faces)
    sizes = [2 * kept_edges] * 4 + [kept_vertices, kept_faces] + [kept_vertices] * 2 + [kept_faces]
    bounds = np.cumsum([0, *sizes]).tolist()
    packed = wp.empty(bounds[-1], dtype=wp.int32, device=device)
    parts = [_launch.view(packed, lo, hi) for lo, hi in itertools.pairwise(bounds)]
    piece = kernel_halfedge.HalfEdges()
    for name, part in zip(_RECORD_FIELD, parts, strict=False):
        setattr(piece, name, part)
    piece.count = records.count
    piece_vertices = wp.empty(kept_vertices, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_mesh_builder.write_rim_piece,
        dim=max(n_edges, n_vertices, n_faces),
        inputs=[records, vertices, region, sides, slots, n_edges, piece],
        outputs=[piece_vertices, *parts[6:]],
        device=device,
    )
    # The host steps edit the piece.
    packed_np = read_array(packed)
    held = [packed_np[lo:hi] for lo, hi in itertools.pairwise(bounds)]
    points = Points(read_array(piece_vertices), kept_vertices)
    topology = Topology(2 * kept_edges, kept_vertices, kept_faces)
    topology.counts[:3] = 2 * kept_edges, kept_vertices, kept_faces
    for name, values in zip(_RECORD_FIELD.values(), held, strict=False):
        topology.array(name)[:] = values
    vertex_ids, vertex_sides, face_region = held[6:]
    smooth_region_rim(topology, points, vertex_sides, face_region, iterations, device)
    out_vertices = wp.empty(n_vertices, dtype=wp.vec3, device=device)
    out_faces = wp.empty(faces.size, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_mesh_builder.place_rim_piece,
        dim=max(n_vertices, n_faces),
        inputs=[
            vertices,
            faces,
            slots,
            n_edges,
            wp.array(points.data, dtype=wp.vec3, device=device),
            wp.array(vertex_ids[triangles(topology)].reshape(-1), dtype=wp.int32, device=device),
        ],
        outputs=[out_vertices, out_faces],
        device=device,
    )
    return out_vertices, out_faces
