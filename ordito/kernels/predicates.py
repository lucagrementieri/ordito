"""
Precision-generic geometric predicates and the small triangle quantities they share.

These are the standard triangle quantities -- double area, circumcircle and minimum-enclosing-
circle diameters, aspect ratio, dihedral angle. Each `@wp.func` here is generic over the scalar
type, so one definition instantiates at whatever precision the calling kernel uses; before this
module existed the same quantities were duplicated per precision across three kernel modules.

The rule that keeps arrivals coming here is: a general geometric quantity
must not live in a module that owns an *algorithm*, or unrelated modules import the algorithm to
reach the geometry. ``triangle_aabb``, ``triangle_double_area``, ``circumcircle_diameter``,
``point_plane_dot`` and ``triangle_aabb_overlap`` all arrived that way.

Degenerate inputs return [`float_inf`][ordito.kernels.predicates.float_inf] -- an actual infinity,
so callers detect the case with ``wp.isinf`` rather than by comparing against a magic large value.

!!! note
    Vector parameters are annotated ``Any`` rather than a concrete ``wp.vec3`` / ``wp.vec3d``:
    Warp has no generic vector annotation, and ``Any`` lets the kernel's own vector type flow
    through. Scalars use ``wp.Float``. Literals inside these functions must be built with
    ``type(x)(...)`` so they instantiate at the caller's precision.
"""

import math
from typing import Any

import warp as wp

from ordito.constants import FLOAT64_INF_CONSTANT, TOLERANCE_ZERO_CONSTANT
from ordito.kernels import array as kernel_array
from ordito.kernels.array import (
    cross2,
    declare_lazy_kernels,
    declare_map_signatures,
    map_probe,
    sort3,
)
from ordito.kernels.halfedge import halfedge_next, next3

wp.set_module_options({"enable_backward": False})

# Full turn in ``float64``; ``type(x)(TWO_PI_F64)`` narrows it to the caller's precision, and at
# ``float32`` that is bit-identical to ``2 * wp.PI`` (verified on both devices, Warp 1.20).
TWO_PI_F64 = wp.float64(2.0 * math.pi)

# Relative rounding allowance of a float64 plane distance ``dot(n, p - a)`` over float32 corners,
# in units of ``|n| * |p - a|``: 64 float64 ulps. The exact distance of a float32 point to the plane
# of three others is either zero or far above this (a float32 offset is ~1e-7 of the coordinates);
# what lands below it is rounding -- and on CUDA, where the dot products fuse into FMAs, an exactly
# coplanar pair reads distances of ~1e-19 with mixed signs instead of zeros.
PLANE_DISTANCE_ROUNDING = wp.float64(64.0 * 2.0**-52)


@wp.func
def float_inf(sample: wp.Float) -> wp.Float:
    # Positive infinity at ``sample``'s precision: the degenerate-case sentinel for every predicate
    # below. Callers test it with ``wp.isinf``.
    return type(sample)(wp.INF)


@wp.func
def ordered_dot(a: Any, b: Any):
    # A 3-vector dot product summed in component order, as C++ ports' own ``dot`` (vcg's
    # ``Point3``, libigl's serial fill) form it: three products of ``-0.0`` sum to ``-0.0``.
    # Manifold's linalg starts from zero instead (``linalg_dot``).
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@wp.func
def linalg_dot(a: Any, b: Any):
    # Manifold's ``la::dot``: ``sum(a * b)``, a fold from ``T(0)``, so ``((0 + x) + y) + z``. It
    # differs from ``ordered_dot`` only where every product is ``-0.0``: the sum is then ``+0.0``,
    # a sign ``rotation_quat``'s ``copysign`` carries into a frame.
    return type(a[0])(0.0) + a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@wp.func
def ordered_length_sq(v: Any):
    # ``ordered_dot(v, v)``: a squared length in the ports' component order.
    return ordered_dot(v, v)


@wp.func
def complex_product(a: wp.vec2d, b: wp.vec2d) -> wp.vec2d:
    # Two 2-vectors multiplied as complex numbers: ``b`` rotated and scaled by ``a``.
    return wp.vec2d(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@wp.func
def orient2d(a: Any, b: Any, c: Any):
    # Twice the signed area of triangle ABC in 2D: > 0 when C is left of the directed line A->B.
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


@wp.func
def newell_term(a: Any, b: Any, origin: Any):
    # One edge's term of Newell's sum, ``(a - o) x (b - o)``, taken about a point ``o`` of its own
    # ring. Around a closed ring the sum is the same for any ``o``, but only in exact arithmetic:
    # about the coordinate origin it subtracts cross products of the size ``|p|^2`` to leave a
    # ring area that can be orders smaller, so a 3-edge needle hole at coordinates near 4 came out
    # 6.3e-5 off in ``float32``. About a ring point every term is of the ring's own size.
    return wp.cross(a - origin, b - origin)


@wp.func
def widest_corner_edges(a: Any, b: Any, c: Any) -> tuple[Any, Any, Any]:
    # The corner of triangle ABC opposite its longest edge and the edge vectors from it to the next
    # corner and the one after, in ABC's winding: where the triangle's quantities are best
    # conditioned. At any corner the two edge vectors are near-parallel exactly when that corner's
    # angle is small, and what is formed from them then cancels; the largest angle is at least 60
    # degrees, whatever the shape.
    ab = b - a
    bc = c - b
    ca = a - c
    l_ab = wp.length_sq(ab)
    l_bc = wp.length_sq(bc)
    l_ca = wp.length_sq(ca)
    if l_bc >= l_ca and l_bc >= l_ab:
        return a, ab, -ca
    if l_ca >= l_ab:
        return b, bc, -ab
    return c, ca, -bc


@wp.func
def triangle_area_vector(a: Any, b: Any, c: Any):
    # ``cross(b - a, c - a)`` -- twice the vector area of triangle ABC -- formed at the corner
    # opposite the longest edge (``widest_corner_edges``), which is the same vector in exact
    # arithmetic and the well-conditioned one in floating point: at another corner the error is
    # ``eps / sin(angle)`` relative, i.e. ``eps`` times the aspect ratio on a needle, and there a
    # few ``eps``. Measured on ``saddle_graded``'s aspect-4 900 needles: unit normals off
    # ``float64`` by 6.7e-5 at the first corner on CUDA (FMA contraction of the cancelling products
    # makes it 10x the CPU's 7.0e-6), 1.2e-7 here on both devices.
    #
    # The tie-break also keeps a face with a repeated vertex exactly zero on CUDA: one of the two
    # edges at the chosen corner is then the zero vector, where the first-corner form left FMA's
    # ~1e-8 residue.
    _corner, u, w = widest_corner_edges(a, b, c)
    return wp.cross(u, w)


@wp.func
def triangle_normal(a: Any, b: Any, c: Any):
    # Unit normal of triangle ABC, or the zero vector when the triangle is degenerate. Warp's
    # ``kEps`` is 0, so ``normalize`` already returns the zero vector for a zero-length input.
    return wp.normalize(triangle_area_vector(a, b, c))


@wp.func
def plane_basis(normal: Any):
    # An arbitrary orthonormal in-plane basis for the plane perpendicular to ``normal``. Kernel-
    # scope mirror of ``ordito.points.plane_basis``, for callers that hold the normal in device
    # memory and must not read it back to build the frame -- a general geometric helper with no
    # point-cloud dependency, which is why it lives here rather than in ``kernels/points.py``: it
    # is reached from unrelated kernel modules (``kernels/smoothing.py``, ``kernels/polyline.py``,
    # ``kernels/points.py``), the same "reached from a second module" trigger already applied to
    # ``triangle_aabb``/``triangle_double_area``/``circumcircle_diameter``. Generic over the
    # precision: it is geometry-central's ``Vector3::buildTangentBasis`` rule, which the point-cloud
    # frames (``points.cloud_frame``) take in ``float64``.
    zero = type(normal[0])(0.0)
    one = type(normal[0])(1.0)
    unit_normal = wp.normalize(normal)
    axis = type(normal)(one, zero, zero)
    if wp.abs(unit_normal[0]) > type(normal[0])(0.9):
        axis = type(normal)(zero, one, zero)
    u = wp.normalize(wp.cross(axis, unit_normal))
    v = wp.cross(unit_normal, u)
    return u, v


@wp.func
def largest_entry(a: Any):
    # The largest magnitude among a 3x3 matrix's entries.
    return wp.max(wp.max(wp.max(wp.abs(a[0])), wp.max(wp.abs(a[1]))), wp.max(wp.abs(a[2])))


@wp.func
def scaled_svd3(a: Any):
    # ``wp.svd3`` of ``a`` over its largest entry, the singular values scaled back. The builtin
    # drops every rotation whose pivot is under an absolute ``1e-6`` (``1e-12`` in ``float64``), so
    # on a covariance that small -- a part a millimetre across, in metres -- its bases are noise.
    largest = largest_entry(a)
    scale = wp.where(largest > type(largest)(0.0), largest, type(largest)(1.0))
    u, sigma, v = wp.svd3(a / scale)
    return u, sigma * scale, v


@wp.func
def givens_pair(c: wp.float32, s: wp.float32, x: Any, y: Any):
    # ``(x, y)`` turned by the rotation of cosine ``c`` and sine ``s``.
    return c * x - s * y, s * x + c * y


@wp.func
def jacobi_rotation(
    gap: wp.float32, off_diagonal: wp.float32
) -> tuple[wp.float32, wp.float32, wp.float32]:
    # The tangent, cosine and sine of the rotation that clears ``off_diagonal`` between two
    # diagonal entries ``gap = a_qq - a_pp`` apart, by the smaller of its two angles.
    tangent = wp.float32(0.0)
    if off_diagonal != wp.float32(0.0):
        ratio = wp.float32(0.5) * gap / off_diagonal
        tangent = wp.float32(1.0) / (wp.abs(ratio) + wp.sqrt(ratio * ratio + wp.float32(1.0)))
        if ratio < wp.float32(0.0):
            tangent = -tangent
    c = wp.float32(1.0) / wp.sqrt(wp.float32(1.0) + tangent * tangent)
    return tangent, c, tangent * c


@wp.func
def descending_pair(x: Any, y: Any, a: wp.vec3, b: wp.vec3):
    # Two values, the larger first, and the vectors that go with them.
    if x < y:
        return y, x, b, a
    return x, y, a, b


# A sum of ``float32`` products carried in the bits of a ``float64``. ``float64`` runs at a
# sixty-fourth of the ``float32`` rate on CUDA, so there the bits are two ``float32``s, the sum and
# what it has lost: a product's rounding error is a fused multiply-add away and an addition's six
# operations (Dekker, Knuth), and the pair holds ~48 bits where ``float64`` holds 53. The CPU, whose
# ``float64`` is as fast, sums in it. Zero bits are zero either way. The products keep ``float32``'s
# range: offsets between ``1e-15`` and ``1e19``.
_ADD_OFFSET_PRODUCT = """
#if defined(__CUDA_ARCH__)
// Each offset exactly, as its rounded value and that value's error.
const float ah = __fsub_rn(a, a0);
const float av = __fsub_rn(ah, a);
const float al = __fsub_rn(__fsub_rn(a, __fsub_rn(ah, av)), __fadd_rn(a0, av));
const float bh = __fsub_rn(b, b0);
const float bv = __fsub_rn(bh, b);
const float bl = __fsub_rn(__fsub_rn(b, __fsub_rn(bh, bv)), __fadd_rn(b0, bv));
const float product = __fmul_rn(ah, bh);
const float low = __fmaf_rn(ah, bl, __fmaf_rn(al, bh, __fmaf_rn(ah, bh, -product)));
const float total = __int_as_float(__double2hiint(carried));
const float next = __fadd_rn(total, product);
const float added = __fsub_rn(next, total);
const float lost = __fadd_rn(__fsub_rn(total, __fsub_rn(next, added)), __fsub_rn(product, added));
const float rest = __fadd_rn(__int_as_float(__double2loint(carried)), __fadd_rn(lost, low));
return __hiloint2double(__float_as_int(next), __float_as_int(rest));
#else
return carried + (double(a) - double(a0)) * (double(b) - double(b0));
#endif
"""

_PRODUCT_SUM_VALUE = """
#if defined(__CUDA_ARCH__)
return double(__int_as_float(__double2hiint(carried)))
    + double(__int_as_float(__double2loint(carried)));
#else
return carried;
#endif
"""


@wp.func_native(_ADD_OFFSET_PRODUCT)
def add_offset_product(
    carried: wp.float64, a: wp.float32, a0: wp.float32, b: wp.float32, b0: wp.float32
) -> wp.float64:
    # ``carried + (a - a0) * (b - b0)`` in the carried form (``product_sum_value`` reads it).
    ...


@wp.func_native(_PRODUCT_SUM_VALUE)
def product_sum_value(carried: wp.float64) -> wp.float64: ...


# As ``_ADD_OFFSET_PRODUCT``, of a carried number and a ``float32`` or of two carried numbers.
_ADD_CARRIED_PRODUCT = """
#if defined(__CUDA_ARCH__)
const float ah = __int_as_float(__double2hiint(a));
const float al = __int_as_float(__double2loint(a));
{factor}
const float product = __fmul_rn(ah, bh);
const float low = {low};
const float total = __int_as_float(__double2hiint(carried));
const float next = __fadd_rn(total, product);
const float added = __fsub_rn(next, total);
const float lost = __fadd_rn(__fsub_rn(total, __fsub_rn(next, added)), __fsub_rn(product, added));
const float rest = __fadd_rn(__int_as_float(__double2loint(carried)), __fadd_rn(lost, low));
return __hiloint2double(__float_as_int(next), __float_as_int(rest));
#else
return carried + a * double(b);
#endif
"""


@wp.func_native(
    _ADD_CARRIED_PRODUCT.format(
        factor="const float bh = b;", low="__fmaf_rn(al, bh, __fmaf_rn(ah, bh, -product))"
    )
)
def add_scaled_carried(carried: wp.float64, a: wp.float64, b: wp.float32) -> wp.float64:
    # ``carried + a * b``, ``a`` carried.
    ...


@wp.func_native(
    _ADD_CARRIED_PRODUCT.format(
        factor="""const float bh = __int_as_float(__double2hiint(b));
const float bl = __int_as_float(__double2loint(b));""",
        low="__fmaf_rn(ah, bl, __fmaf_rn(al, bh, __fmaf_rn(ah, bh, -product)))",
    )
)
def add_carried_product(carried: wp.float64, a: wp.float64, b: wp.float64) -> wp.float64:
    # ``carried + a * b``, both carried.
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const float high = __fmul_rn(a, b);
return __hiloint2double(__float_as_int(high), __float_as_int(__fmaf_rn(a, b, -high)));
#else
return double(a) * double(b);
#endif
""")
def exact_product(a: wp.float32, b: wp.float32) -> wp.float64:
    # ``a * b``, carried, with no rounding.
    ...


# Arithmetic on numbers in that carried form, for a chain of ``float64`` operations that is most of
# a CUDA kernel's time (``curvature.meyer_curvatures``): 6 to 11 ``float32`` operations each, to a
# few units in ``2**-46`` of the operands. The range is ``float32``'s, for the pair's low half too:
# a caller first scales its lengths by a power of two (``power_of_two_below``). Never apply an
# operator to a carried number: only these functions, ``wp.where`` and a copy are defined on it.
_CARRIED_HALVES = """
const float ah = __int_as_float(__double2hiint(a));
const float al = __int_as_float(__double2loint(a));
"""
_CARRIED_HALVES_B = """
const float bh = __int_as_float(__double2hiint(b));
const float bl = __int_as_float(__double2loint(b));
"""
# ``high + low``, the second much the smaller, as a pair again.
_CARRIED_RETURN = """
const float sum = __fadd_rn(high, low);
return __hiloint2double(__float_as_int(sum), __float_as_int(__fsub_rn(low, __fsub_rn(sum, high))));
"""


def _carried_snippet(cuda: str, cpu: str) -> str:
    return f"#if defined(__CUDA_ARCH__)\n{cuda}\n#else\n{cpu}\n#endif\n"


@wp.func_native(
    _carried_snippet(
        """
const float high = __fsub_rn(a, b);
const float moved = __fsub_rn(high, a);
const float low = __fsub_rn(__fsub_rn(a, __fsub_rn(high, moved)), __fadd_rn(b, moved));
"""
        + _CARRIED_RETURN,
        "return double(a) - double(b);",
    )
)
def carried_difference(a: wp.float32, b: wp.float32) -> wp.float64:
    # ``a - b``, exactly.
    ...


@wp.func_native(
    _carried_snippet(
        _CARRIED_HALVES
        + _CARRIED_HALVES_B
        + """
const float high = __fadd_rn(ah, bh);
const float moved = __fsub_rn(high, ah);
const float lost = __fadd_rn(__fsub_rn(ah, __fsub_rn(high, moved)), __fsub_rn(bh, moved));
const float low = __fadd_rn(lost, __fadd_rn(al, bl));
"""
        + _CARRIED_RETURN,
        "return a + b;",
    )
)
def carried_sum(a: wp.float64, b: wp.float64) -> wp.float64: ...


@wp.func_native(
    _carried_snippet(
        _CARRIED_HALVES
        + _CARRIED_HALVES_B
        + """
const float high = __fmul_rn(ah, bh);
const float low = __fmaf_rn(ah, bl, __fmaf_rn(al, bh, __fmaf_rn(ah, bh, -high)));
"""
        + _CARRIED_RETURN,
        "return a * b;",
    )
)
def carried_product(a: wp.float64, b: wp.float64) -> wp.float64: ...


@wp.func_native(
    _carried_snippet(
        _CARRIED_HALVES
        + """
return __hiloint2double(
    __float_as_int(__fmul_rn(ah, factor)), __float_as_int(__fmul_rn(al, factor)));
""",
        "return a * double(factor);",
    )
)
def carried_scaled(a: wp.float64, factor: wp.float32) -> wp.float64:
    # ``a`` times a power of two, or its negative.
    ...


@wp.func_native(
    _carried_snippet(
        _CARRIED_HALVES
        + """
// One Newton step, to second order, off the ``float32`` root's own residual.
const float high = rsqrtf(ah);
const float square = __fmul_rn(ah, high);
const float rest = __fmaf_rn(al, high, __fmaf_rn(ah, high, -square));
const float residual = __fmaf_rn(-high, rest, __fmaf_rn(-high, square, 1.0f));
const float low = __fmul_rn(__fmul_rn(high, residual), __fmaf_rn(0.375f, residual, 0.5f));
"""
        + _CARRIED_RETURN,
        "return 1.0 / ::sqrt(a);",
    )
)
def carried_reciprocal_root(a: wp.float64) -> wp.float64:
    # ``1 / sqrt(a)`` of a positive ``a``.
    ...


@wp.func_native(
    _carried_snippet(
        _CARRIED_HALVES
        + _CARRIED_HALVES_B
        + """
const float inverse = __frcp_rn(bh);
const float high = __fmul_rn(ah, inverse);
const float rest = __fmaf_rn(-high, bl, al);
const float low = __fmul_rn(__fadd_rn(__fmaf_rn(-high, bh, ah), rest), inverse);
"""
        + _CARRIED_RETURN,
        "return a / b;",
    )
)
def carried_quotient(a: wp.float64, b: wp.float64) -> wp.float64:
    # ``a / b``, ``b`` not zero.
    ...


@wp.func_native(_carried_snippet("return __int_as_float(__double2hiint(a));", "return (float)a;"))
def carried_high(a: wp.float64) -> wp.float32:
    # ``a`` rounded to ``float32``: its sign and size, for a branch.
    ...


@wp.func_native(
    _carried_snippet(
        "const float high = (float)a;\nconst float low = (float)(a - double(high));"
        + _CARRIED_RETURN,
        "return a;",
    )
)
def carried(a: wp.float64) -> wp.float64:
    # An ordinary ``float64`` in the carried form.
    ...


@wp.func
def carried_dot(a: wp.vec3d, b: wp.vec3d) -> wp.float64:
    return carried_sum(
        carried_sum(carried_product(a[0], b[0]), carried_product(a[1], b[1])),
        carried_product(a[2], b[2]),
    )


@wp.func
def add_carried_products(sums: wp.vec3d, a: wp.vec3d, b: wp.float64) -> wp.vec3d:
    # ``sums + a * b``, a component at a time, all carried (``product_sum_values`` reads it).
    return wp.vec3d(
        add_carried_product(sums[0], a[0], b),
        add_carried_product(sums[1], a[1], b),
        add_carried_product(sums[2], a[2], b),
    )


@wp.func
def add_carried_vectors(sums: wp.vec3d, a: wp.vec3d) -> wp.vec3d:
    # ``sums + a``, both carried.
    return wp.vec3d(
        add_scaled_carried(sums[0], a[0], wp.float32(1.0)),
        add_scaled_carried(sums[1], a[1], wp.float32(1.0)),
        add_scaled_carried(sums[2], a[2], wp.float32(1.0)),
    )


@wp.func
def add_scaled_carrieds(sums: wp.vec3d, a: wp.float64, b: wp.vec3) -> wp.vec3d:
    # ``sums + a * b``, ``sums`` and ``a`` carried.
    return wp.vec3d(
        add_scaled_carried(sums[0], a, b[0]),
        add_scaled_carried(sums[1], a, b[1]),
        add_scaled_carried(sums[2], a, b[2]),
    )


@wp.func
def product_sum_values(sums: wp.vec3d) -> wp.vec3d:
    return wp.vec3d(
        product_sum_value(sums[0]), product_sum_value(sums[1]), product_sum_value(sums[2])
    )


@wp.func
def carried_vector(a: wp.vec3d) -> wp.vec3d:
    return wp.vec3d(carried(a[0]), carried(a[1]), carried(a[2]))


@wp.func
def carried_cross(a: wp.vec3d, b: wp.vec3d) -> wp.vec3d:
    return wp.vec3d(
        carried_sum(carried_product(a[1], b[2]), carried_scaled(carried_product(a[2], b[1]), -1.0)),
        carried_sum(carried_product(a[2], b[0]), carried_scaled(carried_product(a[0], b[2]), -1.0)),
        carried_sum(carried_product(a[0], b[1]), carried_scaled(carried_product(a[1], b[0]), -1.0)),
    )


# Step ``j`` of a turn's 64 as ``float32`` pairs: its cosine, high and low, and its sine.
_TURN_STEP = """
#if defined(__CUDA_ARCH__)
static __constant__ const float steps[9][4] = {
    {1.0f, 0.0f, 0.0f, 0.0f},
    {0.99518472f, 7.10966619e-09f, 0.0980171412f, -8.93393193e-10f},
    {0.980785251f, 2.97394731e-08f, 0.195090324f, -1.67047143e-09f},
    {0.956940353f, -1.7184508e-08f, 0.290284663f, 1.38156651e-08f},
    {0.923879504f, 2.83074897e-08f, 0.382683426f, 6.22335072e-09f},
    {0.881921291f, -2.70029634e-08f, 0.471396744f, -7.42525375e-09f},
    {0.831469595f, 1.68702634e-08f, 0.555570245f, -1.17695214e-08f},
    {0.773010433f, 2.06425526e-08f, 0.634393275f, 9.37955758e-09f},
    {0.707106769f, 1.21016175e-08f, 0.707106769f, 1.21016175e-08f}};
return __hiloint2double(
    __float_as_int(steps[j][2 * sine]), __float_as_int(steps[j][2 * sine + 1]));
#else
return 0.0;
#endif
"""


# Formed at Python scope: a quotient in kernel scope is a ``float32``.
_MINUS_THIRD = wp.float64(-1.0 / 3.0)
_STEP_ANGLE = wp.float64(math.pi / 32.0)
_QUARTER_TURN = wp.float64(0.5 * math.pi)
_HALF_TURN = wp.float64(math.pi)


@wp.func_native(_TURN_STEP)
def _turn_step(j: wp.int32, sine: wp.int32) -> wp.float64: ...


@wp.func_native(_carried_snippet("return true;", "return false;"))
def _carried_in_pairs() -> wp.bool: ...


@wp.func
def carried_angle(y: wp.float64, x: wp.float64) -> wp.float64:
    # ``atan2(y, x)`` to ``2**-42`` of itself, not both zero: the vector is folded into the first
    # eighth of a turn, turned back by the nearest of nine steps of ``pi / 32``, and the rest read
    # off the arctangent's series, whose first two terms alone need the pair.
    if not _carried_in_pairs():
        return wp.atan2(y, x)
    up = wp.where(carried_high(y) < wp.float32(0.0), carried_scaled(y, -1.0), y)
    right = wp.where(carried_high(x) < wp.float32(0.0), carried_scaled(x, -1.0), x)
    steep = carried_high(up) > carried_high(right)
    s = wp.where(steep, right, up)
    c = wp.where(steep, up, right)
    ratio = carried_high(s) / carried_high(c)
    # Within 0.004 of the arctangent.
    near = ratio * (wp.float32(0.7853982) + wp.float32(0.273) * (wp.float32(1.0) - ratio))
    j = wp.int32(near * wp.float32(10.185916) + wp.float32(0.5))
    cosine = _turn_step(j, 0)
    sine = _turn_step(j, 1)
    t = carried_quotient(
        carried_sum(carried_product(s, cosine), carried_scaled(carried_product(c, sine), -1.0)),
        carried_sum(carried_product(c, cosine), carried_product(s, sine)),
    )
    square = carried_product(t, t)
    q = carried_high(square)
    tail = q * q * (wp.float32(0.2) - q * (wp.float32(1.0 / 7.0) - q * wp.float32(1.0 / 9.0)))
    series = carried_sum(carried_product(square, carried(_MINUS_THIRD)), exact_product(tail, 1.0))
    angle = carried_sum(t, carried_product(t, series))
    angle = carried_sum(
        carried_product(exact_product(wp.float32(j), 1.0), carried(_STEP_ANGLE)), angle
    )
    if steep:
        angle = carried_sum(carried(_QUARTER_TURN), carried_scaled(angle, -1.0))
    if carried_high(x) < wp.float32(0.0):
        angle = carried_sum(carried(_HALF_TURN), carried_scaled(angle, -1.0))
    return wp.where(carried_high(y) < wp.float32(0.0), carried_scaled(angle, -1.0), angle)


# ``2**(-j / 16)`` as ``float32`` pairs, high and low.
_DECAY_STEP = """
#if defined(__CUDA_ARCH__)
static __constant__ const float steps[16][2] = {
    {1.0f, 0.0f}, {0.957603276f, 4.92266405e-09f},
    {0.917004049f, -5.61963898e-09f}, {0.878126085f, -4.61788519e-09f},
    {0.840896428f, -1.23776633e-08f}, {0.805245161f, 4.91810859e-09f},
    {0.771105409f, 4.03545242e-09f}, {0.738413095f, -2.25044943e-08f},
    {0.707106769f, 1.21016175e-08f}, {0.677127779f, -5.06167463e-09f},
    {0.648419797f, -2.00949977e-08f}, {0.620928884f, 2.24841905e-08f},
    {0.594603539f, 1.89881764e-08f}, {0.56939429f, 2.69311116e-08f},
    {0.545253873f, -6.53876997e-09f}, {0.522136867f, 2.41673508e-08f}};
return __hiloint2double(__float_as_int(steps[j][0]), __float_as_int(steps[j][1]));
#else
return 0.0;
#endif
"""
_DECAY_STEP_LOG = wp.float64(math.log(2.0) / 16.0)


@wp.func_native(_DECAY_STEP)
def _decay_step(j: wp.int32) -> wp.float64: ...


@wp.func
def carried_decay(a: wp.float64) -> wp.float64:
    # ``exp(-a)``, ``a >= 0``, to ``2**-40`` of itself up to ``a = 60`` and zero past 87 on CUDA:
    # a power of two, the nearest of sixteen steps to the next one, and the series of what is left,
    # whose first two terms alone need the pair.
    if not _carried_in_pairs():
        return wp.exp(-a)
    size = carried_high(a)
    if not (size < wp.float32(87.0)):
        return wp.float64(0.0)
    n = wp.int32(size * wp.float32(23.083120) + wp.float32(0.5))
    t = carried_sum(
        a,
        carried_scaled(
            carried_product(exact_product(wp.float32(n), 1.0), carried(_DECAY_STEP_LOG)), -1.0
        ),
    )
    x = carried_high(t)
    tail = (
        x
        * x
        * x
        * (wp.float32(1.0 / 6.0) - x * (wp.float32(1.0 / 24.0) - x * wp.float32(1.0 / 120.0)))
    )
    rest = carried_sum(
        carried_scaled(t, -1.0),
        carried_sum(carried_scaled(carried_product(t, t), 0.5), exact_product(tail, -1.0)),
    )
    step = _decay_step(n & 15)
    power = wp.cast((127 - (n >> 4)) << 23, wp.float32)
    return carried_scaled(carried_sum(step, carried_product(step, rest)), power)


@wp.func
def power_of_two_below(x: wp.float32) -> wp.float32:
    # The largest power of two not above ``|x|``; zero for zero and a subnormal.
    return wp.cast(wp.cast(x, wp.int32) & 0x7F800000, wp.float32)


@wp.func
def symmetric_eigen(a: Any):
    # Eigenvectors, as columns, and eigenvalues, descending, of a symmetric 3x3 matrix of any
    # scale: what ``wp.svd3`` gives for a covariance. In ``float64`` a tenth of its CUDA time (14 M
    # matrices 32 -> 3.2 ms) and at par on the CPU.
    #
    # ``svd3`` and ``eig3`` iterate in the matrix's own precision, and ``float64`` runs at a
    # sixty-fourth of the ``float32`` rate. Here ``float32`` finds the frame, one congruence in the
    # matrix's precision measures what it left off the diagonal, and that rest, a millionth of the
    # matrix, needs only ``float32``'s relative precision to be turned away: two sweeps, since a
    # pair of near-equal eigenvalues may turn by any angle. Residuals are ~1e-10 of the largest
    # entry in ``float64``. The columns are unit and orthogonal to ~1e-7: normalize one that is used
    # in ``float64``. ``svd3`` in ``float32`` squares the matrix, and tilts a thin sheet's normal.
    #
    # The frame ``float32`` finds is made an exact rotation through its quaternion, whose squared
    # norm is one to rounding, so one Newton step inverts it.
    largest = largest_entry(a)
    one = type(largest)(1.0)
    two = type(largest)(2.0)
    # The matrix over a power of two near its largest entry: a division of each entry was most of
    # the ``float64`` arithmetic. Only a size out of ``float32``'s range takes one.
    size = wp.float32(largest)
    unit = power_of_two_below(size)
    scale = type(largest)(unit)
    inverse = type(largest)(wp.float32(1.0) / unit)
    if not (size > wp.float32(1e-30) and size < wp.float32(1e30)):
        scale = wp.where(largest > type(largest)(0.0), largest, one)
        inverse = one / scale
    a = a * inverse
    rough, _values = wp.eig3(wp.mat33(a))
    turn = wp.quat_from_matrix(rough)
    x = type(largest)(turn[0])
    y = type(largest)(turn[1])
    z = type(largest)(turn[2])
    w = type(largest)(turn[3])
    g = two * (two - (x * x + y * y + z * z + w * w))
    q0 = type(a[0])(one - g * (y * y + z * z), g * (x * y + z * w), g * (x * z - y * w))
    q1 = type(a[0])(g * (x * y - z * w), one - g * (x * x + z * z), g * (y * z + x * w))
    q2 = type(a[0])(g * (x * z + y * w), g * (y * z - x * w), one - g * (x * x + y * y))
    a0 = a * q0
    a1 = a * q1
    a2 = a * q2
    d0 = wp.dot(q0, a0)
    d1 = wp.dot(q1, a1)
    d2 = wp.dot(q2, a2)
    e01 = wp.float32(wp.dot(q0, a1))
    e02 = wp.float32(wp.dot(q0, a2))
    e12 = wp.float32(wp.dot(q1, a2))
    r0 = wp.vec3(1.0, 0.0, 0.0)
    r1 = wp.vec3(0.0, 1.0, 0.0)
    r2 = wp.vec3(0.0, 0.0, 1.0)
    for _sweep in range(2):
        t, c, s = jacobi_rotation(wp.float32(d1 - d0), e01)
        d0 -= type(largest)(t * e01)
        d1 += type(largest)(t * e01)
        r0, r1 = givens_pair(c, s, r0, r1)
        e02, e12 = givens_pair(c, s, e02, e12)
        t, c, s = jacobi_rotation(wp.float32(d2 - d0), e02)
        d0 -= type(largest)(t * e02)
        d2 += type(largest)(t * e02)
        r0, r2 = givens_pair(c, s, r0, r2)
        e01, e12 = givens_pair(c, s, wp.float32(0.0), e12)
        t, c, s = jacobi_rotation(wp.float32(d2 - d1), e12)
        d1 -= type(largest)(t * e12)
        d2 += type(largest)(t * e12)
        r1, r2 = givens_pair(c, s, r1, r2)
        e01, e02 = givens_pair(c, s, e01, wp.float32(0.0))
        e12 = wp.float32(0.0)
    d0, d1, r0, r1 = descending_pair(d0, d1, r0, r1)
    d1, d2, r1, r2 = descending_pair(d1, d2, r1, r2)
    d0, d1, r0, r1 = descending_pair(d0, d1, r0, r1)
    q = wp.matrix_from_cols(q0, q1, q2)
    v0 = q * type(a[0])(r0)
    v1 = q * type(a[0])(r1)
    v2 = q * type(a[0])(r2)
    return wp.matrix_from_cols(v0, v1, v2), type(a[0])(d0, d1, d2) * scale


@wp.func
def any_perpendicular(normal: Any):
    # A unit vector perpendicular to ``normal`` with no other direction to take it from (a vertex
    # with no ring, a point with no reference neighbour). Crosses the normal with x or y --
    # whichever of those two the normal is *less* aligned with -- so the cross product is never
    # degenerate: at most one of x and y can be nearly parallel to a unit vector. Generic over the
    # precision, ``float32`` and ``float64`` alike.
    #
    # This never returns z, and that is deliberate rather than an oversight in the comparison. The
    # contract is "some unit vector perpendicular to ``normal``", not "the most numerically
    # comfortable one", and a three-way argmin would satisfy the contract while returning a
    # *different* tangent for every z-dominant normal -- rotating the frames that
    # ``tangent_space.vertex_tangent_basis`` builds and the hemisphere bundles ``visibility`` builds
    # on them. ``plane_basis`` above is a different rule (it crosses x first and switches at
    # ``0.9``), so the two are not interchangeable.
    zero = type(normal[0])(0.0)
    one = type(normal[0])(1.0)
    axis = type(normal)(one, zero, zero)
    if wp.abs(normal[0]) > wp.abs(normal[1]):
        axis = type(normal)(zero, one, zero)
    return wp.normalize(wp.cross(normal, axis))


@wp.func
def triangle_double_area(a: Any, b: Any, c: Any) -> wp.Float:
    # Twice the area of triangle ABC: the norm of the edge cross product.
    # Kept undivided because most callers either compare it against zero or fold the half into a
    # constant of their own.
    return wp.length(triangle_area_vector(a, b, c))


@wp.func
def triangle_double_area_selected(a: Any, b: Any, c: Any) -> wp.Float:
    # ``triangle_double_area`` with the corner of ``widest_corner_edges`` chosen by selects: the
    # same value to the bit, for a kernel that takes it of every lane of a warp round after round
    # (``holes.fill_dp_area_rows``, 0.8x), where the branches serialize the three corners. The two
    # signs that corner's edges carry cancel in the length.
    ab = b - a
    bc = c - b
    ca = a - c
    l_ab = wp.length_sq(ab)
    l_bc = wp.length_sq(bc)
    l_ca = wp.length_sq(ca)
    at_a = l_bc >= l_ca and l_bc >= l_ab
    at_b = l_ca >= l_ab
    u = wp.where(at_a, ab, wp.where(at_b, bc, ca))
    w = wp.where(at_a, ca, wp.where(at_b, ab, bc))
    return wp.length(wp.cross(u, w))


@wp.func
def doublearea_from_lengths(l0: wp.Float, l1: wp.Float, l2: wp.Float) -> wp.Float:
    # Twice the area of a triangle from its three side lengths -- the *intrinsic* counterpart of
    # ``triangle_double_area``, for callers holding an edge-length table rather than positions.
    #
    # Kahan's rearrangement of Heron's formula, ``(a + (b + c))(c - (a - b))(c + (a - b))
    # (a + (b - c))`` with ``a >= b >= c``: the *largest* side first. ``sort3`` sorts ascending, so
    # ``a`` is ``l2``. With the order reversed (the smallest side as ``a``, as this read until
    # 2026-10-08) the parentheses no longer pair sides whose difference is exact, and a needle's
    # area came out 1.2e-4 off in ``float32`` on ``saddle_graded`` (1.6e-7 in this order). The
    # ``wp.max`` clamps a slightly negative product from round-off, and the ``isnan`` catches what
    # the clamp does not.
    c, b, a = sort3(l0, l1, l2)
    arg = (a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c))
    dbl_area = type(l0)(0.5) * wp.sqrt(wp.max(arg, type(l0)(0.0)))
    if wp.isnan(dbl_area):
        return type(l0)(0.0)
    return dbl_area


@wp.func
def squared_edge_lengths(a: Any, b: Any, c: Any) -> tuple[wp.Float, wp.Float, wp.Float]:
    # Squared side lengths of triangle ABC, each *opposite* the corner of the same index -- the
    # ``igl`` intrinsic convention, and the input every law-of-cosines form below expects.
    return wp.length_sq(b - c), wp.length_sq(c - a), wp.length_sq(a - b)


@wp.func
def side_lengths(a: Any, b: Any, c: Any) -> tuple[wp.Float, wp.Float, wp.Float]:
    # Side lengths of triangle ABC, same opposite-corner convention as ``squared_edge_lengths``.
    #
    # Three ``wp.length`` calls rather than three square roots of that one: ``length`` is a single
    # ``sqrt`` of the same sum, so the composed spelling would add nothing but a name. The two
    # exist as a pair because the callers genuinely split -- an intrinsic law-of-cosines form wants
    # the squares, a radius ratio or an aspect ratio wants the lengths.
    return wp.length(b - c), wp.length(c - a), wp.length(a - b)


@wp.func
def law_of_cosines_angle(
    adjacent_a: wp.Float, adjacent_b: wp.Float, opposite: wp.Float
) -> wp.Float:
    # Angle between two adjacent sides of a triangle, from its three side lengths alone -- the
    # single-corner form of ``corner_cosines_from_l2``, for the intrinsic algorithms that hold an
    # edge-length table and never a vertex position.
    #
    # Not a call to ``corner_cosines_from_l2``: that one takes *squared* lengths, and it has no
    # degenerate guard because its callers disagree about the policy. This one does have one, and
    # returning 0 for a vanishing ``2ab`` is what ``remesh``'s intrinsic flip is written against.
    denominator = type(adjacent_a)(2.0) * adjacent_a * adjacent_b
    if denominator <= type(adjacent_a)(TOLERANCE_ZERO_CONSTANT):
        return type(adjacent_a)(0.0)
    cosine = (adjacent_a * adjacent_a + adjacent_b * adjacent_b - opposite * opposite) / denominator
    return wp.acos(cosine)  # wp.acos auto-clamps to [-1, 1]


@wp.func
def corner_cosines_from_l2(
    l2_0: wp.Float, l2_1: wp.Float, l2_2: wp.Float
) -> tuple[wp.Float, wp.Float, wp.Float]:
    # The three corner cosines of a triangle from its squared side lengths alone: the law of
    # cosines, ``cos(C) = (a^2 + b^2 - c^2) / 2ab``, with ``l2_e`` opposite corner ``e``.
    #
    # **No degenerate guard, deliberately.** The callers' policies differ and both are considered:
    # ``energies.internal_angles_and_sums`` wants the ``wp.acos`` of these and lets its clamp
    # report 0 or pi for a sliver, where ``remesh.law_of_cosines_angle`` returns 0 for a vanishing
    # denominator. Folding either policy in here would silently change the other caller's answer,
    # so the division by zero stays visible at the call site that has to decide about it.
    two = type(l2_0)(2.0)
    l0 = wp.sqrt(l2_0)
    l1 = wp.sqrt(l2_1)
    l2 = wp.sqrt(l2_2)
    return (
        (l2_1 + l2_2 - l2_0) / (two * l1 * l2),
        (l2_2 + l2_0 - l2_1) / (two * l2 * l0),
        (l2_0 + l2_1 - l2_2) / (two * l0 * l1),
    )


@wp.func
def triangle_aabb(a: Any, b: Any, c: Any) -> tuple[Any, Any]:
    # Lower and upper corners of triangle ABC's axis-aligned bounding box. ``wp.min`` / ``wp.max``
    # on vectors are element-wise.
    return wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))


@wp.func
def segment_aabb(a: Any, b: Any) -> tuple[Any, Any]:
    # Lower and upper corners of segment AB's axis-aligned bounding box -- the input a *segment*
    # BVH is built from, as ``triangle_aabb`` is for a face BVH. Element-wise for the same reason.
    return wp.min(a, b), wp.max(a, b)


@wp.func
def aabbs_meet(a_lower: wp.vec3, a_upper: wp.vec3, b_lower: wp.vec3, b_upper: wp.vec3) -> wp.bool:
    # Whether two closed boxes share a point, spelt as Warp's own ``intersect_aabb_aabb`` (which its
    # BVH walks apply to every node) so a NaN corner answers "meet" here exactly as it does there.
    separated = (
        a_lower[0] > b_upper[0]
        or a_lower[1] > b_upper[1]
        or a_lower[2] > b_upper[2]
        or a_upper[0] < b_lower[0]
        or a_upper[1] < b_lower[1]
        or a_upper[2] < b_lower[2]
    )
    return not separated


@wp.func
def is_in_aabb(point: Any, min_bound: Any, max_bound: Any) -> wp.bool:
    # Is the point inside an axis-aligned box, boundary included? The containment counterpart of
    # ``triangle_aabb`` above: that one builds a box, this one tests against it.
    #
    # Six explicit comparisons rather than the shorter ``wp.min(point, min_bound) == min_bound``,
    # which is the same predicate on finite input and the *wrong* one on a ``nan`` coordinate:
    # ``wp.min`` returns the other operand for a ``nan`` (measured), so the vector form reports a
    # ``nan`` point as inside every box. Each ``>=`` / ``<=`` here is false for a ``nan`` instead,
    # which is both the honest answer and the reference convention -- open3d's
    # ``GetPointIndicesWithinBoundingBox`` compares component-wise for exactly this reason.
    #
    # Generic over the scalar type but fixed at three components: a vector has no readable
    # component count in kernel scope (the same restriction a matrix's ``.shape``
    # has), so a rank-free spelling would have to go back through
    # ``wp.min`` and give up the ``nan`` answer.
    return (
        point[0] >= min_bound[0]
        and point[0] <= max_bound[0]
        and point[1] >= min_bound[1]
        and point[1] <= max_bound[1]
        and point[2] >= min_bound[2]
        and point[2] <= max_bound[2]
    )


@wp.func
def is_strictly_inside_aabb(point: Any, min_bound: Any, max_bound: Any) -> wp.bool:
    # The open-box twin of ``is_in_aabb`` above: every comparison is strict, so a point exactly on
    # the boundary reports outside rather than inside. Same six-explicit-comparisons shape and the
    # same reason -- a ``nan`` coordinate reports false either way, where a ``wp.min``-based
    # shortcut would not.
    return (
        point[0] > min_bound[0]
        and point[0] < max_bound[0]
        and point[1] > min_bound[1]
        and point[1] < max_bound[1]
        and point[2] > min_bound[2]
        and point[2] < max_bound[2]
    )


@wp.func
def is_in_obb(point: Any, rotation: Any, min_bound: Any, max_bound: Any) -> wp.bool:
    # Is the point inside an oriented box, boundary included? Exactly ``is_in_aabb`` in box
    # coordinates -- ``rotation`` is the world-to-box frame whose *rows* are the box axes, the
    # convention ``bounds.oriented_bounding_box`` returns -- so the two share one predicate and one
    # boundary rule rather than spelling the six comparisons twice.
    return is_in_aabb(rotation * point, min_bound, max_bound)


@wp.func
def point_plane_dot(point: Any, plane_normal: Any, plane_origin: Any) -> wp.Float:
    # Signed, *unnormalized* distance from a point to the plane through ``plane_origin`` with
    # normal ``plane_normal``: positive on the normal's side, zero on the plane. Unnormalized
    # because every caller either only reads the sign (``points.half_space_mask``, the slice
    # classifiers) or divides by ``wp.length(plane_normal)`` itself
    # (``points.point_plane_distance``), so normalizing here would be a square root two of the
    # three call paths throw away.
    return wp.dot(point - plane_origin, plane_normal)


# Moller's tribox3, the 13-axis separating-axis test between a triangle and an axis-aligned box,
# and the three helpers it is built from. Concrete ``float32`` rather than scalar-generic like most
# of this module: the box-axis sweep needs a unit vector per axis and a vector literal cannot be
# built at the caller's precision without threading a type witness through all four signatures,
# which "no speculative generality" rules out while ``voxels.mark_surface_voxels``
# remains the only caller and is ``float32``. Generalize when a ``float64`` caller appears.
@wp.func
def axis_interval_projection(axis: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3) -> wp.vec2:
    p = wp.vec3(wp.dot(axis, v0), wp.dot(axis, v1), wp.dot(axis, v2))
    # Single-argument wp.min / wp.max reduce a vector to its extreme element.
    return wp.vec2(wp.min(p), wp.max(p))


@wp.func
def unit_axis(axis: wp.int32) -> wp.vec3:
    if axis == 0:
        return wp.vec3(1.0, 0.0, 0.0)
    if axis == 1:
        return wp.vec3(0.0, 1.0, 0.0)
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def edge_axes_separate(
    edge: wp.vec3, half: wp.vec3, a0: wp.vec3, a1: wp.vec3, a2: wp.vec3
) -> wp.bool:
    # The three cross-product axes ``e_i x edge`` of Moller's tribox3, written out rather than
    # crossed with a unit vector: ``e_x x (x, y, z) == (0, -z, y)`` and cyclically. A degenerate
    # edge gives a zero axis, whose intervals are both ``[0, 0]`` and therefore never separate.
    axis_x = wp.vec3(0.0, -edge[2], edge[1])
    axis_y = wp.vec3(edge[2], 0.0, -edge[0])
    axis_z = wp.vec3(-edge[1], edge[0], 0.0)
    for a in range(3):
        axis = axis_x
        if a == 1:
            axis = axis_y
        elif a == 2:
            axis = axis_z
        # The two endpoints of ``edge`` project to the same value on ``e_i x edge``, so projecting
        # all three vertices gives the identical interval the AXISTEST_* macros compute from two.
        interval = axis_interval_projection(axis, a0, a1, a2)
        radius = wp.abs(axis[0]) * half[0] + wp.abs(axis[1]) * half[1] + wp.abs(axis[2]) * half[2]
        if interval[0] > radius or interval[1] < -radius:
            return True
    return False


@wp.func
def triangle_aabb_overlap(
    center: wp.vec3, half: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3
) -> wp.bool:
    # Moller's tribox3, the 13-axis separating-axis test between a triangle and an axis-aligned
    # box: the three box face normals, the triangle's own plane, and the nine edge-cross axes. No
    # epsilon, matching Open3D's ``IntersectionTest::TriangleAABB`` (which runs it in ``float64``,
    # so tangency within ``float32`` rounding is where the two can disagree).
    a0 = v0 - center
    a1 = v1 - center
    a2 = v2 - center

    for axis in range(3):
        interval = axis_interval_projection(unit_axis(axis), a0, a1, a2)
        if interval[0] > half[axis] or interval[1] < -half[axis]:
            return False

    edge0 = a1 - a0
    edge1 = a2 - a1
    edge2 = a0 - a2
    if edge_axes_separate(edge0, half, a0, a1, a2):
        return False
    if edge_axes_separate(edge1, half, a0, a1, a2):
        return False
    if edge_axes_separate(edge2, half, a0, a1, a2):
        return False

    # Moller's ``planeBoxOverlap``: the triangle's plane ``dot(normal, x) == offset`` meets the box
    # ``[-half, half]`` iff ``|offset|`` is within the box's support along ``normal``.
    normal = wp.cross(edge0, edge1)
    support = (
        wp.abs(normal[0]) * half[0] + wp.abs(normal[1]) * half[1] + wp.abs(normal[2]) * half[2]
    )
    return wp.abs(wp.dot(normal, a0)) <= support


@wp.func
def vec3_equal(a: wp.vec3, b: wp.vec3) -> wp.bool:
    # Exact equality of two positions, component by component (``-0.0`` equals ``0.0``).
    return a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


@wp.func
def vector_angle(a: Any, b: Any) -> wp.Float:
    # Unsigned angle in [0, pi] between two vectors, as ``atan2(|a x b|, a . b)`` rather than
    # ``acos(a . b)``.
    #
    # The atan2 form is the accurate one and the reason this is the single spelling in the tree.
    # ``acos`` has an infinite derivative at +-1, so for nearly-parallel vectors -- the *common*
    # case here: two coplanar faces across an edge, a straight run of a polyline, two near-collinear
    # endpoint normals -- it amplifies the round-off already in the dot product, while the cross
    # product carries the small angle directly. Against a float64 reference on float32 face normals
    # the acos form's worst error over a coplanar cap fan lands *past* the 1e-5 the parity tests
    # compare at, so the old spelling was one fixture away from failing rather than merely less
    # tidy. It is also scale-free, so callers may pass unnormalized vectors
    # (``reconstruction.edge_removal_weight`` passes raw cross products) and a zero-length input
    # gives ``atan2(0, 0) == 0`` rather than the spurious pi/2 that ``acos`` of a zeroed
    # ``normalize`` returns.
    return wp.atan2(wp.length(wp.cross(a, b)), wp.dot(a, b))


@wp.func
def dihedral_angle(left_normal: Any, right_normal: Any, edge_vector: Any) -> wp.Float:
    # Signed angle between the two face normals about the shared edge.
    edge_direction = wp.normalize(edge_vector)
    sine = wp.dot(edge_direction, wp.cross(left_normal, right_normal))
    cosine = wp.dot(left_normal, right_normal)
    return wp.atan2(sine, cosine)


@wp.func
def _circumdiameter_sq_from_sides(
    a: Any, b: Any, c: Any, bc: wp.Float, ca: wp.Float, ab: wp.Float
) -> wp.Float:
    # Shared tail of circumcircle_diameter_sq and mincircle_diameter_sq once the caller's own
    # degenerate-side dispatch has ruled out a repeated vertex: the squared circumdiameter from the
    # three squared side lengths and the doubled-area cross product. Zero area (collinear, distinct
    # vertices) means no circumcircle at all.
    f = wp.length_sq(triangle_area_vector(a, b, c))
    if f <= type(ab)(0.0):
        return float_inf(ab)
    return ab * ca * bc / f


@wp.func
def circumcircle_diameter_sq(a: Any, b: Any, c: Any) -> wp.Float:
    # Squared diameter of triangle ABC's circumcircle.
    # A zero-length side collapses to the opposite side -- this is the exact limit of the
    # circumdiameter as that side shrinks to zero (the two endpoints coincide and the circumcircle
    # degenerates to the segment to the third vertex), not a stand-in for "undefined"; only a
    # zero-*area* triangle with distinct vertices has no circumcircle and returns float_inf.
    bc, ca, ab = squared_edge_lengths(a, b, c)
    zero = type(ab)(0.0)
    if ab <= zero:
        return ca
    if ca <= zero:
        return bc
    if bc <= zero:
        return ab
    return _circumdiameter_sq_from_sides(a, b, c, bc, ca, ab)


@wp.func
def circumcircle_diameter(a: Any, b: Any, c: Any) -> wp.Float:
    # Diameter (not squared) of triangle ABC's circumcircle; +inf when degenerate, which the
    # square root preserves.
    return wp.sqrt(circumcircle_diameter_sq(a, b, c))


@wp.func
def circumcircle_center(u: Any, w: Any) -> Any:
    # Centre of the circumcircle through the origin, ``u`` and ``w``, relative to the origin: the
    # triangle ``(a, a + u, a + w)``'s circumcentre minus ``a``. Collinear (or repeated) corners
    # have no circumcircle and give a non-finite vector.
    normal = wp.cross(u, w)
    return wp.cross(wp.length_sq(u) * w - wp.length_sq(w) * u, normal) / (
        type(u[0])(2.0) * wp.length_sq(normal)
    )


@wp.func
def delone_metrics(a: Any, b: Any, c: Any, d: Any) -> tuple[wp.Float, wp.Float]:
    # For quadrangle ABCD, the pair of Delone metrics compared when deciding whether to flip the
    # diagonal AC to BD: each is the larger circumcircle of the two triangles that diagonal makes.
    # Either may be infinite (a degenerate triangle), so callers test with ``wp.isinf`` rather than
    # subtracting blindly.
    metric_ac = wp.max(circumcircle_diameter_sq(a, c, d), circumcircle_diameter_sq(c, a, b))
    metric_bd = wp.max(circumcircle_diameter_sq(b, d, a), circumcircle_diameter_sq(d, b, c))
    return metric_ac, metric_bd


@wp.func
def mincircle_diameter_sq(a: Any, b: Any, c: Any) -> wp.Float:
    # Squared diameter of the smallest circle enclosing triangle ABC: for an obtuse triangle that
    # is the circle on the longest side, otherwise it is the circumcircle.
    bc, ca, ab = squared_edge_lengths(a, b, c)
    if ca >= bc + ab:
        return ca
    if bc >= ab + ca:
        return bc
    if ab >= ca + bc:
        return ab
    return _circumdiameter_sq_from_sides(a, b, c, bc, ca, ab)


@wp.func
def triangle_aspect_ratio(a: Any, b: Any, c: Any) -> wp.Float:
    # Circum-radius over twice the in-radius, ``abc / (8 (s - a)(s - b)(s - c))``. Grows without
    # bound for slivers, so a degenerate triangle returns +inf.
    #
    # The Heron product is formed as ``8 A^2 / s`` from the area vector rather than from the
    # differences ``s - a``: on a needle those cancel, and in float32 that read
    # ``saddle_graded``'s aspect-2 400 faces up to 0.22 % off float64 (3.7e-7 now; the reciprocal
    # ``triangles.triangle_radius_ratio`` 3.4e-5 before). ``8 A^2`` is ``2 |area vector|^2``.
    bc, ca, ab = side_lengths(a, b, c)
    double_area_sq = wp.length_sq(triangle_area_vector(a, b, c))
    if double_area_sq <= type(bc)(0.0):
        return float_inf(bc)
    half_perimeter = (bc + ca + ab) / type(bc)(2.0)
    return bc * ca * ab * half_perimeter / (type(bc)(2.0) * double_area_sq)


@wp.func
def unfold_on_plane(b: Any, c: Any, d: Any, to_left: wp.bool):
    # Place ``c`` in the plane relative to the already-placed 2D point ``d``, preserving the angle
    # and length of the 3D pair (b, c).
    dot_bc = wp.dot(b, c)
    cross_bc = wp.length(wp.cross(b, c))
    dd = wp.length_sq(d)
    zero = type(dd)(0.0)
    if dd <= zero:
        return d * zero
    # Initialised before the branch: a variable assigned only inside an ``if`` is uninitialised in
    # Warp when the branch is not taken.
    orthogonal = type(d)(-d[1], d[0])
    if not to_left:
        orthogonal = type(d)(d[1], -d[0])
    return (dot_bc * d + cross_bc * orthogonal) / dd


@wp.func
def line_isect(b: Any, c: Any, d: Any) -> wp.Float:
    # Parameter along segment 0->B where it meets line C-D.
    c1 = cross2(d, c)
    c2 = cross2(c - b, d - b)
    zero = type(c1)(0.0)
    if c1 == zero and c2 == zero:
        bb = wp.length_sq(b)
        if bb == zero:
            return zero
        return (wp.dot(c, b) + wp.dot(d, b)) / (type(c1)(2.0) * bb)
    cc = c1 + c2
    if cc == zero:
        return zero
    return c1 / cc


@wp.func
def is_unfold_quadrangle_convex(a: Any, b: Any, c: Any, d: Any) -> wp.bool:
    # Unfold triangles ABC and ACD into a common plane; the quadrangle is convex exactly when the
    # shortest B->D path crosses diagonal AC strictly between A and C. ``wp.vector`` seeds B's 2D
    # image at the caller's precision, which is how this stays generic despite mapping
    # vec3 -> vec2 / vec3d -> vec2d.
    unfold_b = wp.vector(wp.length(b - a), type(a[0])(0.0))
    unfold_c = unfold_on_plane(b - a, c - a, unfold_b, wp.bool(True))
    unfold_d = unfold_on_plane(c - a, d - a, unfold_c, wp.bool(True))
    x = line_isect(unfold_c, unfold_b, unfold_d)
    # Clamping ``x`` to [0, 1] first is a common formulation and cannot change this strict test,
    # so it is dropped.
    return x > type(x)(0.0) and x < type(x)(1.0)


@wp.func
def project_out_normal(vector: Any, normal: Any):
    # Component of ``vector`` in the plane orthogonal to unit ``normal``.
    return vector - wp.dot(vector, normal) * normal


@wp.func
def unit_tangent(vector: Any, normal: Any, tolerance: Any) -> tuple[Any, wp.Float]:
    # Project ``vector`` into the plane orthogonal to unit ``normal`` and normalize it, returning
    # the projection's length alongside.
    #
    # The length is returned rather than folded into a fallback because every caller wants a
    # different one when it is degenerate: keep a precomputed perpendicular, return the unprojected
    # input, skip the contribution entirely, or report failure. Callers compare the length against
    # their own tolerance and branch; when it is above tolerance the first result is the unit
    # tangent, and when it is not the first result is the *unnormalized* projection.
    tangential = project_out_normal(vector, normal)
    length = wp.length(tangential)
    if length > tolerance:
        return tangential / length, length
    return tangential, length


@wp.func
def reference_tangent(direction: Any, normal: Any, tolerance: Any) -> tuple[Any, wp.Float]:
    # A tangent frame's first axis: ``direction`` projected into the plane orthogonal to unit
    # ``normal`` and normalized, or ``any_perpendicular(normal)`` where that projection's length
    # is not above ``tolerance`` (the reference point sits on the normal line). The projection's
    # length is returned alongside, as ``unit_tangent`` returns it.
    axis = any_perpendicular(normal)
    tangential, length = unit_tangent(direction, normal, tolerance)
    if length > tolerance:
        axis = tangential
    return axis, length


@wp.func
def world_to_tangent(value: Any, basis_x: Any, basis_y: Any):
    # A world-space vector's components in a vertex's (orthonormal) tangent basis.
    #
    # Sits beside ``project_out_normal`` / ``unit_tangent`` because it is the third member of the
    # same family: those two take a vector *to* the tangent plane, this one names it *in* the
    # plane's own coordinates. Three callers had the two dot products spelled out --
    # ``heat.splat_curve_normals`` (widened to float64 for the vector-diffusion source),
    # ``heat.world_to_tangent_unit`` (normalized) and ``geodesic_walk.start_direction_at_vertex``
    # (read as a polar angle) -- and the component *order* is the decision they share: it fixes
    # the sign of every angle taken against the frame, and a transposed copy still returns a
    # plausible tangent vector.
    #
    # No normalization and no tolerance: each caller floors against a different thing (a relative
    # fraction of its own field maximum, or nothing at all), so the guard is theirs. Generic over
    # the precision for the usual reason -- the callers hold float32 frames and want a float32
    # result, and widening is ``array.to_vec2d`` afterwards rather than a second body.
    #
    # The inverse is [`heat.tangent_to_world`][ordito.kernels.heat.tangent_to_world], which stays
    # in the module that publishes it as a ``wp.map`` op.
    return wp.vector(wp.dot(value, basis_x), wp.dot(value, basis_y))


@wp.func
def polar_unit(angle: wp.float64) -> wp.vec2d:
    # The unit tangent vector at polar ``angle``, as the complex number ``exp(i angle)``; also a
    # halfedge's transport rotation, whose 2x2 form re-expresses a tangent vector in a
    # neighbour's frame (``tangent_space.halfedge_transport_rotations``, ``wp.map``'d over a
    # caller's transport angles; read by ``laplacian.connection_offdiagonal``).
    return wp.vec2d(wp.cos(angle), wp.sin(angle))


@wp.func
def normalize_or_zero(v: Any, tolerance: Any):
    length = wp.length(v)
    if length <= tolerance:
        return type(v)()
    return v / length


@wp.func
def stable_length(v: Any):
    """
    ``length(v)`` without underflow: the vector is scaled by its largest component first.

    ``wp.length`` squares the components, so any vector shorter than about ``1e-154`` in
    ``float64`` reads as zero. The heat method's far field is far smaller than that -- its
    diffused values fall by a near-constant factor per ring of vertices -- and
    ``igl::heat_geodesics_solve`` takes the same max-scaled norm for the same reason.
    """
    largest = wp.max(wp.abs(v))
    if largest == type(largest)(0.0):
        return largest
    return largest * wp.length(v / largest)


@wp.func
def stable_normalize(v: Any):
    """``normalize(v)`` without underflow (``stable_length``); zero for an exactly zero ``v``."""
    largest = wp.max(wp.abs(v))
    if largest == type(largest)(0.0):
        return type(v)()
    return wp.normalize(v / largest)


@wp.func
def angle_defect(angle_sum: wp.Float) -> wp.Float:
    """Angle defect at a vertex: a full turn minus the incident corner angles."""
    return type(angle_sum)(TWO_PI_F64) - angle_sum


@wp.func
def barycentric_2d(q0: wp.vec2, q1: wp.vec2, q2: wp.vec2, p: wp.vec2) -> wp.vec3:
    """
    Barycentric coordinates ``(b0, b1, b2)`` of ``p`` in the 2D triangle ``(q0, q1, q2)``.

    Returns a vector with a negative component for degenerate triangles, so a caller testing
    ``min(b) >= -eps`` for containment rejects them without a separate area check.
    """
    # Cramer's rule on the Gram system of the triangle's two edge vectors. Not a 3-D barycentric
    # solve: the Gram determinant is the ill-conditioned form of the squared area (its two terms
    # cancel as a corner angle closes), which ``triangles.point_barycentric`` forms as
    # ``|e0 x e1|^2`` instead. Here ``p`` and the triangle are coplanar by construction and the
    # degenerate case is one the caller wants reported.
    e0 = q1 - q0
    e1 = q2 - q0
    w = p - q0
    d00 = wp.length_sq(e0)
    d01 = wp.dot(e0, e1)
    d11 = wp.length_sq(e1)
    d20 = wp.dot(w, e0)
    d21 = wp.dot(w, e1)
    n1 = d11 * d20 - d01 * d21
    n2 = d00 * d21 - d01 * d20
    denom = d00 * d11 - d01 * d01
    if wp.abs(denom) < wp.float32(1e-20):
        return wp.vec3(-1.0, -1.0, -1.0)
    inverse_denominator = 1.0 / denom
    b1 = n1 * inverse_denominator
    b2 = n2 * inverse_denominator
    b0 = 1.0 - b1 - b2
    return wp.vec3(b0, b1, b2)


@wp.func
def plane_crossing_span(distance: wp.vec3d, coordinate: wp.vec3d) -> tuple[wp.bool, wp.vec2d]:
    # Where a triangle meets the other triangle's plane, as an interval along the two planes'
    # intersection line. ``distance`` holds its three vertices' signed distances to that plane and
    # ``coordinate`` their positions along the line's direction; each edge whose endpoints straddle
    # the plane contributes one crossing, interpolated at the same ratio.
    #
    # A vertex exactly *on* the plane contributes itself, which only matters for a configuration the
    # caller has already excluded -- it early-outs unless the distances genuinely straddle -- so it
    # is here for the one live case: a vertex on the plane with the other two on opposite sides,
    # which is a real crossing.
    lo = FLOAT64_INF_CONSTANT
    hi = -FLOAT64_INF_CONSTANT
    zero = wp.float64(0.0)
    for i in range(3):
        j = (i + 1) % 3
        first = distance[i]
        second = distance[j]
        if first == zero:
            lo = wp.min(lo, coordinate[i])
            hi = wp.max(hi, coordinate[i])
        if first * second < zero:
            weight = first / (first - second)
            crossing = coordinate[i] + weight * (coordinate[j] - coordinate[i])
            lo = wp.min(lo, crossing)
            hi = wp.max(hi, crossing)
    return lo <= hi, wp.vec2d(lo, hi)


@wp.func
def plane_distances_d(
    normal: wp.vec3d, origin: wp.vec3d, p0: wp.vec3d, p1: wp.vec3d, p2: wp.vec3d
) -> wp.vec3d:
    # Signed distances (scaled by ``|normal|``) of three points to the plane through ``origin``,
    # with every one inside the rounding of its own computation snapped to exactly zero. Without
    # the snap a coplanar pair is decided by FMA contraction: CUDA reads mixed signs of ~1e-19,
    # the pair "straddles", and the interval test then runs on a vanishing line direction and
    # reports an intersection between two disjoint triangles. CPU happens to read exact zeros.
    distances = wp.vec3d()
    scale = wp.length(normal) * PLANE_DISTANCE_ROUNDING
    points = wp.mat33d(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])
    for i in range(3):
        offset = points[i] - origin
        distance = wp.dot(normal, offset)
        if wp.abs(distance) <= scale * wp.length(offset):
            distance = wp.float64(0.0)
        distances[i] = distance
    return distances


@wp.func
def _triangles_intersect_d(
    da0: wp.vec3d, da1: wp.vec3d, da2: wp.vec3d, db0: wp.vec3d, db1: wp.vec3d, db2: wp.vec3d
) -> wp.bool:
    # Moller's interval test itself, taking the already-widened float64 corners. Split out of
    # triangles_intersect so a caller that needs those corners afterward regardless of the verdict
    # (triangle_triangle_distance_sq, which falls through to a float64 distance solve on a `False`)
    # converts its six vertices once rather than once per call.
    zero = wp.float64(0.0)

    normal_a = wp.cross(da1 - da0, da2 - da0)
    distance_b = plane_distances_d(normal_a, da0, db0, db1, db2)
    # Entirely in one closed half-space of A's plane: separated, coplanar, or touching at most.
    if wp.min(distance_b) >= zero or wp.max(distance_b) <= zero:
        return False

    normal_b = wp.cross(db1 - db0, db2 - db0)
    distance_a = plane_distances_d(normal_b, db0, da0, da1, da2)
    if wp.min(distance_a) >= zero or wp.max(distance_a) <= zero:
        return False

    # Both straddle, so the planes are neither parallel nor coincident and this cannot vanish.
    direction = wp.cross(normal_a, normal_b)
    valid_a, span_a = plane_crossing_span(
        distance_a, wp.vec3d(wp.dot(direction, da0), wp.dot(direction, da1), wp.dot(direction, da2))
    )
    valid_b, span_b = plane_crossing_span(
        distance_b, wp.vec3d(wp.dot(direction, db0), wp.dot(direction, db1), wp.dot(direction, db2))
    )
    if not valid_a or not valid_b:
        return False
    return span_a[0] <= span_b[1] and span_b[0] <= span_a[1]


@wp.func
def triangles_intersect(
    a0: wp.vec3, a1: wp.vec3, a2: wp.vec3, b0: wp.vec3, b1: wp.vec3, b2: wp.vec3
) -> wp.bool:
    # Do two triangles cross transversally? Moller's interval test: each triangle is cut by the
    # other's plane into an interval along the planes' intersection line, and they intersect exactly
    # when those two intervals overlap. Coplanar and merely touching configurations are **not**
    # intersections here, which is the "contact is not intersection" convention
    # ``validation.face_self_intersecting_mask`` documents.
    #
    # **Not a separating-axis test, and the reason is exactness rather than speed.** SAT over two
    # triangles is only exact while every axis is non-degenerate, and an edge-edge cross product
    # **vanishes for parallel edges** -- which a regular grid is full of. Projecting onto the zero
    # axis collapses every interval to ``[0, 0]``, which reads as "overlapping", so a pair separated
    # only along such an axis is reported as intersecting: against an exact float64 arbiter that was
    # half the flagged faces on a self-intersecting torus. This is slightly *slower* than the SAT
    # (a data-dependent edge loop in ``plane_crossing_span`` against straight-line arithmetic), and
    # that is the right trade: both sit on the launch floor at real candidate counts, and the faster
    # one was answering a different question.
    #
    # **The arithmetic is float64 on float32 inputs**, and that is load-bearing. Widening a float32
    # is lossless, so this is the same geometry; what the extra precision buys is the *decisions* --
    # the sign of a plane distance, and the comparison of two intervals. Audited pair by pair over a
    # self-intersecting surface's broad-phase candidates, the float32 kernel disagreed with this
    # same algorithm in float64 several times more often than two float32 implementations with
    # different association orders disagreed with each other, which is what says the residual was
    # arithmetic and not logic. It roughly doubles this kernel and is a few percent end to end, the
    # narrow phase being a small share of ``face_self_intersecting_mask``.
    return _triangles_intersect_d(
        kernel_array.to_vec3d(a0),
        kernel_array.to_vec3d(a1),
        kernel_array.to_vec3d(a2),
        kernel_array.to_vec3d(b0),
        kernel_array.to_vec3d(b1),
        kernel_array.to_vec3d(b2),
    )


@wp.func
def segment_parameter(ap: Any, ab: Any) -> wp.Float:
    """
    Clamped projection parameter in ``[0, 1]`` of ``p`` onto segment ``a -> b``.

    Given ``p - a`` and ``b - a``, at the vectors' precision; ``0`` for a segment of zero length.
    The one parameter every closest-point-on-segment form shares. The guard is an exact zero, not
    a floor: a floor on the squared length is a length^2 in the caller's units, so a segment
    shorter than its square root had its parameter pulled toward ``a``.
    """
    length_sq = wp.length_sq(ab)
    zero = type(length_sq)(0.0)
    t = zero
    if length_sq > zero:
        t = wp.clamp(wp.dot(ab, ap) / length_sq, zero, type(length_sq)(1.0))
    return t


@wp.func
def segment_coordinate(a: Any, b: Any, p: Any) -> wp.Float:
    """Clamped projection parameter of ``p`` onto segment ``a -> b`` in ``[0, 1]``."""
    return segment_parameter(p - a, b - a)


@wp.func
def closest_point_on_segment(a: Any, b: Any, p: Any) -> Any:
    """Point on segment ``a -> b`` closest to ``p``."""
    return wp.lerp(a, b, segment_coordinate(a, b, p))


@wp.func
def point_to_segment_distance(a: Any, b: Any, p: Any) -> wp.Float:
    """Euclidean distance from ``p`` to the closest point on segment ``a -> b``."""
    return wp.length(p - closest_point_on_segment(a, b, p))


@wp.func
def segment_segment_distance_sq(
    p0: wp.vec3d, p1: wp.vec3d, q0: wp.vec3d, q1: wp.vec3d
) -> wp.float64:
    # Squared distance between two closed segments (Ericson, *Real-Time Collision Detection*). The
    # clamped two-parameter solve rather than the closest-point pair, because every caller here
    # wants the magnitude and the pair costs two more lerps.
    #
    # The tolerances are scale-free: a segment is a point only below ``1e-30`` squared length, and
    # the segments are parallel only when ``|d0|^2 |d1|^2 sin^2`` is exactly zero (Ericson's own
    # test). An absolute ``1e-12`` on that length^4 treated every skew pair of millimetre edges as
    # parallel and returned the distance from ``p0``, an overestimate.
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    eps = wp.float64(1e-30)
    d0 = p1 - p0
    d1 = q1 - q0
    r = p0 - q0
    a = wp.dot(d0, d0)
    e = wp.dot(d1, d1)
    f = wp.dot(d1, r)
    s = zero
    t = zero
    if a <= eps and e <= eps:
        return wp.length_sq(r)  # both degenerate to points
    if a <= eps:
        t = wp.clamp(f / e, zero, one)
    else:
        c = wp.dot(d0, r)
        if e <= eps:
            s = wp.clamp(-c / a, zero, one)
        else:
            b = wp.dot(d0, d1)
            denominator = a * e - b * b
            if denominator != zero:
                s = wp.clamp((b * f - c * e) / denominator, zero, one)
            t = (b * s + f) / e
            # Clamping ``t`` moves the optimum, so ``s`` is re-solved against the clamped value --
            # skipping this is the classic parallel-segment error.
            if t < zero:
                t = zero
                s = wp.clamp(-c / a, zero, one)
            elif t > one:
                t = one
                s = wp.clamp((b - c) / a, zero, one)
    return wp.length_sq((p0 + d0 * s) - (q0 + d1 * t))


@wp.func
def point_segment_offset(ap: Any, ab: Any) -> Any:
    # ``p`` minus its closest point on the segment from ``a`` to ``b``, given ``p - a`` and
    # ``b - a`` (``segment_parameter``); a zero-length segment is its point.
    return ap - ab * segment_parameter(ap, ab)


@wp.func
def point_triangle_offset(p: Any, a: Any, b: Any, c: Any) -> Any:
    # ``p`` minus its closest point on a closed triangle, by the seven-region barycentric test. A
    # degenerate triangle falls through to its edges, which is why the vertex and edge regions are
    # tested before the interior one rather than after. The offset rather than the point, so the
    # distance below is formed from the same differences it always was. Either
    # precision: ``float64`` where the distance decides, ``float32`` for the directions
    # ``triangles_farther_than`` tries.
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    zero = type(d1)(0.0)
    if d1 <= zero and d2 <= zero:
        return ap

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return bp

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return cp

    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        return ap - ab * (d1 / (d1 - d3))
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        return ap - ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
        return bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))

    # ``va + vb + vc`` is ``|ab x ac|^2``, so the degeneracy test is relative to the edges: an
    # absolute one treated every triangle under ~1e-3 across as degenerate (a scan's faces,
    # ``dragon``'s at 4e-4 included) and returned ``ap``, 1.5x the true distance there. A sliver
    # whose corner angle's sine is under 1e-6 takes its nearest edge: its interior is within
    # rounding of its edges, and the quotients below would divide rounding by rounding.
    denominator = va + vb + vc
    if not (denominator > type(va)(1e-12) * wp.length_sq(ab) * wp.length_sq(ac)):
        to_ab = point_segment_offset(ap, ab)
        to_ac = point_segment_offset(ap, ac)
        to_bc = point_segment_offset(bp, c - b)
        best = wp.where(wp.length_sq(to_ac) < wp.length_sq(to_ab), to_ac, to_ab)
        return wp.where(wp.length_sq(to_bc) < wp.length_sq(best), to_bc, best)
    return ap - ab * (vb / denominator) - ac * (vc / denominator)


@wp.func
def point_triangle_distance_sq(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d) -> wp.float64:
    """Squared distance from ``p`` to the closed triangle ``a, b, c``."""
    return wp.length_sq(point_triangle_offset(p, a, b, c))


@wp.func
def triangle_triangle_distance_sq(
    a0: wp.vec3, a1: wp.vec3, a2: wp.vec3, b0: wp.vec3, b1: wp.vec3, b2: wp.vec3
) -> wp.float32:
    # Squared distance between two closed triangles: zero when they cross, otherwise the smallest of
    # nine edge-edge distances and six point-triangle distances. Those fifteen are exhaustive for
    # *disjoint* triangles and all strictly positive for *crossing* ones, which is why the
    # intersection test is not an optimization -- without it a pair that genuinely meets reports the
    # distance between their boundaries instead of zero.
    #
    # ``float64`` inside on ``float32`` input, the same choice ``triangles_intersect`` documents and
    # for the same reason: widening is lossless, and what the precision buys is the *decisions* --
    # here the region tests and the clamped parameter solves, each of which is a comparison of
    # differences of products.
    #
    # Converted once: calling ``triangles_intersect`` here would widen all six corners a second
    # time on the common disjoint-triangle path (the intersection test itself already widens and
    # discards its own copies), so the intersection test runs on these corners via
    # ``_triangles_intersect_d`` instead of going through the ``wp.vec3``-taking wrapper. This is a
    # duplication fix and not a measured speedup -- the kernel's cost is the broad-phase BVH walk
    # and the fifteen edge/point distance solves, not six scalar casts.
    p0 = kernel_array.to_vec3d(a0)
    p1 = kernel_array.to_vec3d(a1)
    p2 = kernel_array.to_vec3d(a2)
    q0 = kernel_array.to_vec3d(b0)
    q1 = kernel_array.to_vec3d(b1)
    q2 = kernel_array.to_vec3d(b2)
    if _triangles_intersect_d(p0, p1, p2, q0, q1, q2):
        return wp.float32(0.0)

    best = segment_segment_distance_sq(p0, p1, q0, q1)
    best = wp.min(best, segment_segment_distance_sq(p0, p1, q1, q2))
    best = wp.min(best, segment_segment_distance_sq(p0, p1, q2, q0))
    best = wp.min(best, segment_segment_distance_sq(p1, p2, q0, q1))
    best = wp.min(best, segment_segment_distance_sq(p1, p2, q1, q2))
    best = wp.min(best, segment_segment_distance_sq(p1, p2, q2, q0))
    best = wp.min(best, segment_segment_distance_sq(p2, p0, q0, q1))
    best = wp.min(best, segment_segment_distance_sq(p2, p0, q1, q2))
    best = wp.min(best, segment_segment_distance_sq(p2, p0, q2, q0))

    best = wp.min(best, point_triangle_distance_sq(p0, q0, q1, q2))
    best = wp.min(best, point_triangle_distance_sq(p1, q0, q1, q2))
    best = wp.min(best, point_triangle_distance_sq(p2, q0, q1, q2))
    best = wp.min(best, point_triangle_distance_sq(q0, p0, p1, p2))
    best = wp.min(best, point_triangle_distance_sq(q1, p0, p1, p2))
    best = wp.min(best, point_triangle_distance_sq(q2, p0, p1, p2))
    return wp.float32(best)


@wp.func
def separation_exceeds(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    b0: wp.vec3,
    b1: wp.vec3,
    b2: wp.vec3,
    direction: wp.vec3,
    rounding: wp.float32,
    limit_sq: wp.float32,
) -> wp.bool:
    # Whether the slab between the two triangles across ``direction`` is wider than
    # ``sqrt(limit_sq)`` by more than ``rounding``, the bound on the ``float32`` projections' error.
    # The slab's width is a lower bound on the triangles' distance, whatever the direction.
    norm = wp.length(direction)
    nearest_b = wp.min(wp.dot(b0, direction), wp.min(wp.dot(b1, direction), wp.dot(b2, direction)))
    farthest_a = wp.max(wp.dot(a0, direction), wp.max(wp.dot(a1, direction), wp.dot(a2, direction)))
    width = nearest_b - farthest_a - rounding * norm
    return width > wp.float32(0.0) and width * width > limit_sq * norm * norm * wp.float32(
        1.0 + 1e-6
    )


@wp.func
def triangles_farther_than(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    b0: wp.vec3,
    b1: wp.vec3,
    b2: wp.vec3,
    limit_sq: wp.float32,
) -> wp.bool:
    # Whether two triangles are certainly farther apart than ``sqrt(limit_sq)``, in ``float32``: the
    # filter ahead of ``triangle_triangle_distance_sq``'s fifteen ``float64`` cases, a hundred times
    # its cost. ``True`` is a proof (``separation_exceeds``, whose bound holds along any direction);
    # ``False`` says nothing. The directions tried are the one between the centroids, tight for
    # triangles far apart for their size, and those between the closest points of two rounds of
    # alternating projections, which head for the closest pair's own, where the bound is the
    # distance. A third round certified no more pairs on the scan meshes.
    #
    # Coordinates are taken about ``a``'s centroid, so the projections' error follows the pair's
    # extent and not its place: under ``4e-7`` of the widest coordinate of each triangle.
    centre = (a0 + a1 + a2) / wp.float32(3.0)
    p0 = a0 - centre
    p1 = a1 - centre
    p2 = a2 - centre
    q0 = b0 - centre
    q1 = b1 - centre
    q2 = b2 - centre
    reach_a = wp.max(wp.max(wp.abs(p0)), wp.max(wp.max(wp.abs(p1)), wp.max(wp.abs(p2))))
    reach_b = wp.max(wp.max(wp.abs(q0)), wp.max(wp.max(wp.abs(q1)), wp.max(wp.abs(q2))))
    rounding = wp.float32(1e-6) * (reach_a + reach_b)
    on_a = wp.vec3(0.0, 0.0, 0.0)
    direction = (q0 + q1 + q2) / wp.float32(3.0)
    for _round in range(2):
        if separation_exceeds(p0, p1, p2, q0, q1, q2, direction, rounding, limit_sq):
            return True
        on_b = on_a - point_triangle_offset(on_a, q0, q1, q2)
        direction = point_triangle_offset(on_b, p0, p1, p2)
        on_a = on_b - direction
    return separation_exceeds(p0, p1, p2, q0, q1, q2, direction, rounding, limit_sq)


# Exact orientation signs
# -----------------------
# A ``float64`` determinant with a static forward error bound decides almost every call; the rest
# go to an exact evaluation that is exact *because of where the coordinates come from*, not by
# general expansion arithmetic. Every coordinate must carry at most 24 significant bits (a
# ``float32`` widened to ``float64``), except that one of the four points of an ``orient3d`` may
# carry 28 (a kernel point rounded by ``round_to_28_bits``). Then the determinant
# ``-sum sgn(p, q, r, s) x_p y_q z_r`` over the 24 permutations is a sum of exact doubles: each
# ``x_p * y_q`` has at most 52 significant bits, so it is exact, and splitting it by a bit mask into
# its top 25 bits and a remainder of at most 27 leaves two parts whose products with ``z_r`` fit 53
# bits as well. No product is ever rounded, so the exact path does not depend on whether a compiler
# fuses a multiply and an add, and both devices return the same sign. The 48 exact terms are summed
# into a zero-eliminated expansion (Shewchuk's ``grow_expansion``), whose largest component has the
# sign of the sum. The filter is Shewchuk's ``o3derrboundA`` doubled, which also covers an FMA
# contracting the filter's own products.
ORIENT3D_FILTER_BOUND = wp.float64(2.0e-15)
ORIENT2D_FILTER_BOUND = wp.float64(1.0e-15)
# Clearing the low 28 explicit mantissa bits of a double keeps its top 25 significant bits.
_PRODUCT_SPLIT_MASK = wp.int64(-(1 << 28))
# Clearing the low 25 keeps 28.
_KERNEL_POINT_MASK = wp.int64(-(1 << 25))
_Expansion48 = wp.types.vector(length=48, dtype=wp.float64)
_Expansion6 = wp.types.vector(length=6, dtype=wp.float64)


@wp.func
def round_to_28_bits(value: wp.vec3d) -> wp.vec3d:
    # Truncate each coordinate to 28 significant bits: the one point per ``orient3d_sign`` call the
    # exact path admits beyond ``float32`` precision.
    x = wp.cast(wp.cast(value[0], wp.int64) & _KERNEL_POINT_MASK, wp.float64)
    y = wp.cast(wp.cast(value[1], wp.int64) & _KERNEL_POINT_MASK, wp.float64)
    z = wp.cast(wp.cast(value[2], wp.int64) & _KERNEL_POINT_MASK, wp.float64)
    return wp.vec3d(x, y, z)


@wp.func
def expansion_grow(e: Any, n: wp.int32, term: wp.float64):
    # Add one double to a nonoverlapping expansion of ``n`` components in increasing magnitude
    # (``grow_expansion_zeroelim``); returns the expansion and its new length. ``orient3d_exact``
    # inlines this loop (see there); the six-term ``orient2d_exact`` calls it.
    big = term
    k = wp.int32(0)
    for i in range(n):
        small = e[i]
        total = big + small
        big_virtual = total - big
        small_virtual = total - big_virtual
        error = (big - small_virtual) + (small - big_virtual)
        big = total
        if error != wp.float64(0.0):
            e[k] = error
            k += 1
    if big != wp.float64(0.0) or k == 0:
        e[k] = big
        k += 1
    return e, k


@wp.func
def expansion_sign(e: Any, n: wp.int32) -> wp.int32:
    # The sign of an expansion is its largest component's.
    top = e[n - 1]
    return wp.where(top > wp.float64(0.0), 1, wp.where(top < wp.float64(0.0), -1, 0))


@wp.func
def _select4(index: wp.int32, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.vec3d:
    chosen = d
    if index == 0:
        chosen = a
    elif index == 1:
        chosen = b
    elif index == 2:
        chosen = c
    return chosen


@wp.func
def orient3d_exact(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    # Exact sign of ``det(b - a, c - a, d - a)`` under the bit budget above. The 24 permutations are
    # walked as the distinct triples of a dynamic 64-step loop, so the body is compiled once rather
    # than unrolled 24 times into every kernel that might reach it.
    #
    # ``expansion_grow``'s loop is inlined rather than called: passing the 48-component expansion
    # to a ``@wp.func`` by value made this 3-7x slower (6.4 ms against 0.9-2.0 ms over 1 M calls)
    # and by ``wp.ref`` 6-12x, on coplanar and generic corners alike.
    e = _Expansion48()
    n = wp.int32(0)
    steps = wp.int32(64)
    for step in range(steps):
        p = step & 3
        q = (step >> 2) & 3
        r = (step >> 4) & 3
        if p != q and q != r and p != r:
            s = 6 - p - q - r
            inversions = wp.int32(0)
            inversions += wp.where(p > q, 1, 0) + wp.where(p > r, 1, 0) + wp.where(p > s, 1, 0)
            inversions += wp.where(q > r, 1, 0) + wp.where(q > s, 1, 0) + wp.where(r > s, 1, 0)
            xy = _select4(p, a, b, c, d)[0] * _select4(q, a, b, c, d)[1]
            z = _select4(r, a, b, c, d)[2]
            # det(b - a, c - a, d - a) is minus the permutation sum, so an even permutation
            # contributes with its sign flipped.
            if (inversions & 1) == 0:
                z = -z
            high = wp.cast(wp.cast(xy, wp.int64) & _PRODUCT_SPLIT_MASK, wp.float64)
            for part in range(2):
                big = high * z
                if part == 1:
                    big = (xy - high) * z
                k = wp.int32(0)
                for i in range(n):
                    small = e[i]
                    total = big + small
                    big_virtual = total - big
                    small_virtual = total - big_virtual
                    error = (big - small_virtual) + (small - big_virtual)
                    big = total
                    if error != wp.float64(0.0):
                        e[k] = error
                        k += 1
                if big != wp.float64(0.0) or k == 0:
                    e[k] = big
                    k += 1
                n = k
    return expansion_sign(e, n)


@wp.func
def determinant_and_permanent(u: Any, v: Any, w: Any) -> tuple[wp.Float, wp.Float]:
    # ``det(u, v, w)`` expanded along ``u`` over the six 2x2 minor products, and its permanent: the
    # same expansion over the products' magnitudes, which scales the rounding error the filters
    # bound. One operation order for the ``float64`` filter and the ``float32`` stage alike.
    m1 = v[1] * w[2]
    m2 = v[2] * w[1]
    m3 = v[2] * w[0]
    m4 = v[0] * w[2]
    m5 = v[0] * w[1]
    m6 = v[1] * w[0]
    det = u[0] * (m1 - m2) + u[1] * (m3 - m4) + u[2] * (m5 - m6)
    permanent = (
        wp.abs(u[0]) * (wp.abs(m1) + wp.abs(m2))
        + wp.abs(u[1]) * (wp.abs(m3) + wp.abs(m4))
        + wp.abs(u[2]) * (wp.abs(m5) + wp.abs(m6))
    )
    return det, permanent


@wp.func
def orient3d_filtered(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.vec2d:
    # ``(det(b - a, c - a, d - a), bound)``: the determinant's sign is certain when its magnitude
    # exceeds ``bound``. The value doubles as a distance proxy, six times the signed volume.
    u = b - a
    v = c - a
    w = d - a
    det, permanent = determinant_and_permanent(u, v, w)
    return wp.vec2d(det, ORIENT3D_FILTER_BOUND * permanent)


@wp.func
def filtered_sign(filtered: wp.vec2d) -> wp.int32:
    # The sign ``orient3d_filtered`` certifies, or ``0`` where only the exact path can decide.
    return wp.where(filtered[0] > filtered[1], 1, wp.where(filtered[0] < -filtered[1], -1, 0))


@wp.func
def orient3d_sign(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, d: wp.vec3d) -> wp.int32:
    # Exact sign of ``det(b - a, c - a, d - a)``: positive when ``d`` lies on the side of the plane
    # of ``(a, b, c)`` its normal ``(b - a) x (c - a)`` points to. Under the bit budget above.
    sign = filtered_sign(orient3d_filtered(a, b, c, d))
    if sign == 0:
        sign = orient3d_exact(a, b, c, d)
    return sign


# The ``float32`` stage ahead of the ``float64`` filter. On ``float32`` input every difference is a
# rounded difference of exact inputs, which is the situation ``o3derrboundA`` is derived for, so
# ``(7 + 56 eps) eps`` with ``eps = 2**-24`` bounds the error, and the bound here doubles it. A
# permanent below ``_FLOAT32_FILTER_FLOOR`` (products that may have underflowed) or a non-finite one
# (overflow) certifies nothing and falls through. ``float32`` because the device this targets runs
# ``float64`` at 1/64 of its ``float32`` rate: the flip round of a hull, a handful of warps each
# walking a chain of these tests, was latency-bound on ``float64``.
ORIENT3D_FILTER_BOUND_F32 = wp.float32(1.0e-6)
_FLOAT32_FILTER_FLOOR = wp.float32(1.0e-30)


@wp.func
def _orient3d_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.vec4:
    # ``(det, permanent, |u|_1 |v|_1 + |v|_1 |w|_1 + |w|_1 |u|_1, 0)`` of the ``float32``
    # determinant of ``u, v, w = b - a, c - a, d - a``. The third entry bounds the 1-norm of
    # ``u x v + v x w + w x u``, the gradient a shift of ``a`` moves the determinant along.
    u = b - a
    v = c - a
    w = d - a
    det, permanent = determinant_and_permanent(u, v, w)
    nu = wp.abs(u[0]) + wp.abs(u[1]) + wp.abs(u[2])
    nv = wp.abs(v[0]) + wp.abs(v[1]) + wp.abs(v[2])
    nw = wp.abs(w[0]) + wp.abs(w[1]) + wp.abs(w[2])
    return wp.vec4(det, permanent, nu * nv + nv * nw + nw * nu, wp.float32(0.0))


@wp.func
def _float32_certified(det: wp.float32, permanent: wp.float32, bound: wp.float32) -> wp.int32:
    # The sign a ``float32`` determinant certifies against its bound, or ``0``.
    usable = wp.isfinite(bound) and permanent > _FLOAT32_FILTER_FLOOR
    return wp.where(usable and det > bound, 1, wp.where(usable and det < -bound, -1, 0))


@wp.func
def orient3d_filtered_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.vec2:
    # ``(det, sign)`` of the ``float32`` filter: the determinant (a distance proxy, as for
    # ``orient3d_filtered``) and the sign it certifies, ``0`` where a later stage must decide.
    filtered = _orient3d_f32(a, b, c, d)
    sign = _float32_certified(filtered[0], filtered[1], ORIENT3D_FILTER_BOUND_F32 * filtered[1])
    return wp.vec2(filtered[0], wp.float32(sign))


@wp.func
def orient3d_sign_f32(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.int32:
    # ``orient3d_sign`` of four ``float32`` points, through the ``float32`` filter first.
    sign = wp.int32(orient3d_filtered_f32(a, b, c, d)[1])
    if sign == 0:
        sign = orient3d_sign(
            kernel_array.to_vec3d(a),
            kernel_array.to_vec3d(b),
            kernel_array.to_vec3d(c),
            kernel_array.to_vec3d(d),
        )
    return sign


# Two triangles that share one corner ``p`` and nothing else cross where the cones they span at
# ``p`` do: along a segment from ``p``, whatever the triangles' reach. With ``(a, b)`` and
# ``(c, d)`` their other corners, seen from ``p``, that is two great-circle arcs crossing, which
# four orientations decide: ``det(a, c, b)``, ``det(c, b, d)``, ``det(b, d, a)`` and
# ``det(d, a, c)`` have one sign and none is zero. A zero is contact, an edge or a corner in the
# other's plane, and does not cross.
#
# ``fans_apart(a, b, c, d)`` proves in ``float32`` that they do not, from the sides' directions
# alone. Any plane through ``p`` with a cone strictly on either side does; the one midway between
# the cones' bisectors settles nearly every pair of a ring, flat or curved, and costs no cross
# product. Then two certified orientations that differ, and for flat fans of unlike widths, where
# all four are rounding, the planes through the bisector of a gap between two sides, upright on
# either triangle.
#
# The bounds: scaling a side to unit length is one more rounding of each coordinate, so an
# orientation is off by ten roundings (2**-24) of its permanent where ``orient3d_filtered_f32``'s
# is by seven, and ``1e-6`` is seventeen. A projection on ``w`` is off by at most five of
# ``|w|_1``; twelve leaves a margin. A side too short to scale comes out zero and proves nothing.
FANS_APART = """
const auto fans_apart = [](wp::vec3 a, wp::vec3 b, wp::vec3 c, wp::vec3 d) {
    a = wp::normalize(a);
    b = wp::normalize(b);
    c = wp::normalize(c);
    d = wp::normalize(d);
    const auto parts = [&](const wp::vec3& w) {
        const float s0 = wp::dot(w, a), s1 = wp::dot(w, b);
        const float t0 = wp::dot(w, c), t1 = wp::dot(w, d);
        const float slack
            = 12.0f * 5.9604645e-8f * (wp::abs(w[0]) + wp::abs(w[1]) + wp::abs(w[2])) + 1e-36f;
        return (wp::min(s0, s1) > slack && wp::max(t0, t1) < -slack)
            || (wp::max(s0, s1) < -slack && wp::min(t0, t1) > slack);
    };
    if (parts(wp::normalize(a + b) - wp::normalize(c + d)))
        return true;
    bool above = false, below = false;
    const auto vote = [&](const wp::vec3& u, const wp::vec3& v, const wp::vec3& x, float side) {
        const wp::vec3 s = wp::abs(u), t = wp::abs(v), y = wp::abs(x);
        const float permanent = y[0] * (s[1] * t[2] + s[2] * t[1])
            + y[1] * (s[2] * t[0] + s[0] * t[2]) + y[2] * (s[0] * t[1] + s[1] * t[0]);
        const float det = side * wp::dot(x, wp::cross(u, v));
        const bool usable = permanent > 1.0e-30f;
        above |= usable && det > 1.0e-6f * permanent;
        below |= usable && det < -1.0e-6f * permanent;
    };
    vote(a, b, c, -1.0f);
    vote(a, b, d, 1.0f);
    vote(c, d, a, 1.0f);
    vote(c, d, b, -1.0f);
    if (above && below)
        return true;
    for (int k = 0; k < 4; ++k) {
        const wp::vec3 gap = (k < 2 ? a : b) + ((k & 1) ? d : c);
        if (parts(wp::cross(wp::cross(a, b), gap)) || parts(wp::cross(wp::cross(c, d), gap)))
            return true;
    }
    return false;
};
"""


@wp.func_native(FANS_APART + "return fans_apart(a, b, c, d);")
def corner_fans_apart(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.bool: ...


@wp.func
def corner_fans_cross(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> wp.bool:
    # Whether triangles ``(p, a, b)`` and ``(p, c, d)`` cross, exactly (``FANS_APART``'s four
    # orientations). One dynamic loop, so the exact evaluation is compiled once.
    if corner_fans_apart(a - p, b - p, c - p, d - p):
        return False
    first = wp.int32(0)
    steps = wp.int32(4)
    for step in range(steps):
        x = a
        y = c
        z = b
        if step == 1:
            x = c
            y = b
            z = d
        elif step == 2:
            x = b
            y = d
            z = a
        elif step == 3:
            x = d
            y = a
            z = c
        sign = orient3d_sign_f32(p, x, y, z)
        if sign == 0 or sign == -first:
            return False
        first = sign
    return True


@wp.func
def orient3d_certified_from(
    s_rounded: wp.vec3, s_error: wp.float32, x: wp.vec3, y: wp.vec3, p: wp.vec3
) -> wp.int32:
    # The sign of ``orient3d_sign_from`` where ``float32`` proves it, else ``0``. ``s_rounded`` is
    # ``s`` rounded to ``float32`` and ``s_error`` at least ``max |s - s_rounded|``. The determinant
    # is multilinear and its quadratic terms in the shift cancel, so exactly
    # ``det(x - s, ...) = det(x - r, ...) - (s - r) . N`` with ``N = (y - x) x (p - x)``;
    # ``s_error`` times the 1-norm bound on ``N`` covers the shift.
    filtered = _orient3d_f32(s_rounded, x, y, p)
    bound = ORIENT3D_FILTER_BOUND_F32 * filtered[1] + wp.float32(1.0001) * s_error * filtered[2]
    return _float32_certified(filtered[0], filtered[1], bound)


@wp.func
def orient3d_sign_from(
    s: wp.vec3d, s_rounded: wp.vec3, s_error: wp.float32, x: wp.vec3, y: wp.vec3, p: wp.vec3
) -> wp.int32:
    # ``orient3d_sign(s, x, y, p)`` for a 28-bit ``s`` and ``float32`` ``x, y, p``, through
    # ``orient3d_certified_from`` first.
    sign = orient3d_certified_from(s_rounded, s_error, x, y, p)
    if sign == 0:
        sign = orient3d_sign(
            s, kernel_array.to_vec3d(x), kernel_array.to_vec3d(y), kernel_array.to_vec3d(p)
        )
    return sign


@wp.func
def orient2d_exact(
    ax: wp.float64, ay: wp.float64, bx: wp.float64, by: wp.float64, cx: wp.float64, cy: wp.float64
) -> wp.int32:
    # Exact sign of ``(b - a) x (c - a)`` from raw coordinates of at most 26 significant bits: six
    # exact products, summed exactly.
    e = _Expansion6()
    n = wp.int32(0)
    e, n = expansion_grow(e, n, bx * cy)
    e, n = expansion_grow(e, n, -(by * cx))
    e, n = expansion_grow(e, n, -(ax * cy))
    e, n = expansion_grow(e, n, ay * cx)
    e, n = expansion_grow(e, n, ax * by)
    e, n = expansion_grow(e, n, -(ay * bx))
    return expansion_sign(e, n)


@wp.func
def orient2d_sign(
    ax: wp.float64, ay: wp.float64, bx: wp.float64, by: wp.float64, cx: wp.float64, cy: wp.float64
) -> wp.int32:
    # Exact sign of ``(b - a) x (c - a)``, filtered by Shewchuk's ``ccwerrboundA`` tripled.
    left = (bx - ax) * (cy - ay)
    right = (by - ay) * (cx - ax)
    sign = filtered_sign(
        wp.vec2d(left - right, ORIENT2D_FILTER_BOUND * (wp.abs(left) + wp.abs(right)))
    )
    if sign == 0:
        sign = orient2d_exact(ax, ay, bx, by, cx, cy)
    return sign


# Shewchuk's ``ccwerrboundA`` and ``iccerrboundA`` in ``float32``, tripled like the others.
ORIENT2D_FILTER_BOUND_F32 = wp.float32(9.1 * 2.0**-24)
INCIRCLE_FILTER_BOUND_F32 = wp.float32(30.1 * 2.0**-24)


@wp.func
def orient2d_certified_f32(a: wp.vec2, b: wp.vec2, c: wp.vec2) -> wp.int32:
    # The sign of ``(b - a) x (c - a)`` where ``float32`` proves it, else ``0``.
    left = (b[0] - a[0]) * (c[1] - a[1])
    right = (b[1] - a[1]) * (c[0] - a[0])
    permanent = wp.abs(left) + wp.abs(right)
    return _float32_certified(left - right, permanent, ORIENT2D_FILTER_BOUND_F32 * permanent)


@wp.func
def incircle_certified_f32(a: wp.vec2, b: wp.vec2, c: wp.vec2, d: wp.vec2) -> wp.int32:
    # The sign of the determinant with rows ``(p - d, |p - d|^2)`` for ``p = a, b, c`` -- positive
    # where ``d`` lies inside the circle through counterclockwise ``a, b, c`` -- where ``float32``
    # proves it, else ``0``.
    ad = a - d
    bd = b - d
    cd = c - d
    bc_left = bd[0] * cd[1]
    bc_right = bd[1] * cd[0]
    ca_left = cd[0] * ad[1]
    ca_right = cd[1] * ad[0]
    ab_left = ad[0] * bd[1]
    ab_right = ad[1] * bd[0]
    a_sq = wp.length_sq(ad)
    b_sq = wp.length_sq(bd)
    c_sq = wp.length_sq(cd)
    det = a_sq * (bc_left - bc_right) + b_sq * (ca_left - ca_right) + c_sq * (ab_left - ab_right)
    permanent = (
        a_sq * (wp.abs(bc_left) + wp.abs(bc_right))
        + b_sq * (wp.abs(ca_left) + wp.abs(ca_right))
        + c_sq * (wp.abs(ab_left) + wp.abs(ab_right))
    )
    return _float32_certified(det, permanent, INCIRCLE_FILTER_BOUND_F32 * permanent)


# -- exact predicates with symbolic perturbation (Manifold's ``boolean3.cpp``, ``shared.h``) -------
# Whether a vertex, edge or face of one closed mesh lies beyond one of another, a tie broken by a
# symbolic perturbation along the vertex and face normals, so that every crossing is decided
# consistently with every other (the Booleans, ``ray.segment_hits``). They compare interpolated
# coordinates for exact equality: call them only from kernels that build unfused (``fuse_fp``).


@wp.func
def shadows(p: wp.float64, q: wp.float64, direction: wp.float64) -> wp.bool:
    # ``Shadows``: p < q, a tie decided by the sign of the perturbation's direction.
    if p == q:
        return direction < wp.float64(0.0)
    return p < q


@wp.func
def with_sign(positive: wp.int32, v: wp.float64) -> wp.float64:
    return wp.where(positive != 0, v, wp.float64(0.0) - v)


@wp.func
def shadow_step(flag: wp.bool) -> wp.int32:
    return wp.where(flag, wp.int32(1), wp.int32(0))


@wp.func
def interpolate(a_left: wp.vec3d, a_right: wp.vec3d, x: wp.float64) -> wp.vec2d:
    # ``Interpolate``: the (y, z) of segment a_left-a_right at x, from the nearer end.
    dx_left = x - a_left[0]
    dx_right = x - a_right[0]
    use_left = wp.abs(dx_left) < wp.abs(dx_right)
    d = a_right - a_left
    lam = wp.where(use_left, dx_left, dx_right) / d[0]
    if not (wp.isfinite(lam) and wp.isfinite(d[1]) and wp.isfinite(d[2])):
        return wp.vec2d(a_left[1], a_left[2])
    y = lam * d[1] + wp.where(use_left, a_left[1], a_right[1])
    z = lam * d[2] + wp.where(use_left, a_left[2], a_right[2])
    return wp.vec2d(y, z)


@wp.func
def intersect(a_left: wp.vec3d, a_right: wp.vec3d, b_left: wp.vec3d, b_right: wp.vec3d) -> wp.vec4d:
    # ``Intersect``: where segments a and b, given over the same two x, cross in y; their z there.
    dy_left = b_left[1] - a_left[1]
    dy_right = b_right[1] - a_right[1]
    use_left = wp.abs(dy_left) < wp.abs(dy_right)
    dx = a_right[0] - a_left[0]
    lam = wp.where(use_left, dy_left, dy_right) / (dy_left - dy_right)
    if not wp.isfinite(lam):
        lam = wp.float64(0.0)
    x = lam * dx + wp.where(use_left, a_left[0], a_right[0])
    a_dy = a_right[1] - a_left[1]
    b_dy = b_right[1] - b_left[1]
    use_a = wp.abs(a_dy) < wp.abs(b_dy)
    y0 = wp.where(use_a, a_left[1], b_left[1])
    y1 = wp.where(use_a, a_right[1], b_right[1])
    y = lam * wp.where(use_a, a_dy, b_dy) + wp.where(use_left, y0, y1)
    z = lam * (a_right[2] - a_left[2]) + wp.where(use_left, a_left[2], a_right[2])
    w = lam * (b_right[2] - b_left[2]) + wp.where(use_left, b_left[2], b_right[2])
    return wp.vec4d(x, y, z, w)


@wp.func
def face_edge(
    faces: wp.array[wp.int32], mates: wp.array[wp.int32], tri: wp.int32, i: wp.int32
) -> wp.vec4i:
    # ``LoadFaceEdges``: edge ``i`` of ``tri`` as (forward halfedge, lower vertex, upper vertex,
    # whether the face's own halfedge is the forward one).
    h = 3 * tri + i
    start = faces[h]
    end = faces[3 * tri + next3(i)]
    if start < end:
        return wp.vec4i(h, start, end, 1)
    return wp.vec4i(mates[h], end, start, 0)


@wp.func
def shadow_vertex_edge(
    a0: wp.int32,
    b1: wp.int32,
    b1s: wp.int32,
    b1e: wp.int32,
    pos_a: wp.array[wp.vec3d],
    vnormal_a: wp.array[wp.vec3d],
    pos_b: wp.array[wp.vec3d],
    vnormal_b: wp.array[wp.vec3d],
    fnormal_b: wp.array[wp.vec3d],
    mates_b: wp.array[wp.int32],
    expand: wp.int32,
    forward: wp.int32,
) -> tuple[wp.int32, wp.vec2d, wp.bool]:
    # ``Shadow01``: whether vertex a0 shadows edge b1 (in x, then y), and the edge's (y, z) at the
    # vertex's x. The flag is Manifold's "yz01 is finite": the vertex's x lies within the edge's.
    a0x = pos_a[a0][0]
    b1sx = pos_b[b1s][0]
    b1ex = pos_b[b1e][0]
    a0xp = vnormal_a[a0][0]
    b1sxp = vnormal_b[b1s][0]
    b1exp = vnormal_b[b1e][0]
    s01 = wp.int32(0)
    if forward != 0:
        s01 = shadow_step(shadows(a0x, b1ex, with_sign(expand, a0xp) - b1exp)) - shadow_step(
            shadows(a0x, b1sx, with_sign(expand, a0xp) - b1sxp)
        )
    else:
        s01 = shadow_step(shadows(b1sx, a0x, with_sign(expand, b1sxp) - a0xp)) - shadow_step(
            shadows(b1ex, a0x, with_sign(expand, b1exp) - a0xp)
        )
    yz = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    valid = wp.bool(False)
    if s01 != 0:
        valid = True
        yz = interpolate(pos_b[b1s], pos_b[b1e], a0x)
        direction = fnormal_b[b1 // 3][1] + fnormal_b[mates_b[b1] // 3][1]
        if forward != 0:
            if not shadows(pos_a[a0][1], yz[0], wp.float64(0.0) - direction):
                s01 = wp.int32(0)
        else:
            if not shadows(yz[0], pos_a[a0][1], with_sign(expand, direction)):
                s01 = wp.int32(0)
    return s01, yz, valid


@wp.func
def shadow_edge_edge(
    p1: wp.int32,
    p1s: wp.int32,
    p1e: wp.int32,
    q1: wp.int32,
    q1s: wp.int32,
    q1e: wp.int32,
    pos_p: wp.array[wp.vec3d],
    vnormal_p: wp.array[wp.vec3d],
    fnormal_p: wp.array[wp.vec3d],
    mates_p: wp.array[wp.int32],
    pos_q: wp.array[wp.vec3d],
    vnormal_q: wp.array[wp.vec3d],
    fnormal_q: wp.array[wp.vec3d],
    mates_q: wp.array[wp.int32],
    expand: wp.int32,
) -> tuple[wp.int32, wp.vec4d, wp.bool]:
    # ``Kernel11``: whether edge p1 of P passes above or below edge q1 of Q where they cross in the
    # xy projection, and the crossing (x, y, z of p1, z of q1).
    k = wp.int32(0)
    s11 = wp.int32(0)
    flag = wp.bool(False)
    p_left = wp.vec3d()
    p_right = wp.vec3d()
    q_left = wp.vec3d()
    q_right = wp.vec3d()
    for i in range(2):
        p0 = wp.where(i == 0, p1s, p1e)
        s01, yz, ok = shadow_vertex_edge(
            p0, q1, q1s, q1e, pos_p, vnormal_p, pos_q, vnormal_q, fnormal_q, mates_q, expand, 1
        )
        if ok:
            s11 += s01 * wp.where(i == 0, wp.int32(-1), wp.int32(1))
            if k < 2 and (k == 0 or (s01 != 0) != flag):
                flag = s01 != 0
                p = pos_p[p0]
                q = wp.vec3d(p[0], yz[0], yz[1])
                if k == 0:
                    p_left = p
                    q_left = q
                else:
                    p_right = p
                    q_right = q
                k += 1
    for i in range(2):
        q0 = wp.where(i == 0, q1s, q1e)
        s10, yz, ok = shadow_vertex_edge(
            q0, p1, p1s, p1e, pos_q, vnormal_q, pos_p, vnormal_p, fnormal_p, mates_p, expand, 0
        )
        if ok:
            s11 += s10 * wp.where(i == 0, wp.int32(-1), wp.int32(1))
            if k < 2 and (k == 0 or (s10 != 0) != flag):
                flag = s10 != 0
                q = pos_q[q0]
                p = wp.vec3d(q[0], yz[0], yz[1])
                if k == 0:
                    p_left = p
                    q_left = q
                else:
                    p_right = p
                    q_right = q
                k += 1
    xyzz = wp.vec4d()
    if s11 == 0:
        return s11, xyzz, False
    xyzz = intersect(p_left, p_right, q_left, q_right)
    dir_p = fnormal_p[p1 // 3][2] + fnormal_p[mates_p[p1] // 3][2]
    dir_q = fnormal_q[q1 // 3][2] + fnormal_q[mates_q[q1] // 3][2]
    if not shadows(xyzz[2], xyzz[3], with_sign(expand, dir_p) - dir_q):
        s11 = wp.int32(0)
    return s11, xyzz, True


@wp.func
def shadow_vertex_face(
    a0: wp.int32,
    b2: wp.int32,
    pos_a: wp.array[wp.vec3d],
    vnormal_a: wp.array[wp.vec3d],
    faces_b: wp.array[wp.int32],
    pos_b: wp.array[wp.vec3d],
    vnormal_b: wp.array[wp.vec3d],
    fnormal_b: wp.array[wp.vec3d],
    mates_b: wp.array[wp.int32],
    expand: wp.int32,
    forward: wp.int32,
) -> tuple[wp.int32, wp.float64, wp.bool]:
    # ``Kernel02``: whether vertex a0 lies below (forward) or above face b2 in z, and the face's z
    # under the vertex.
    k = wp.int32(0)
    s02 = wp.int32(0)
    flag = wp.bool(False)
    yzz_left = wp.vec3d()
    yzz_right = wp.vec3d()
    for i in range(3):
        edge = face_edge(faces_b, mates_b, b2, i)
        s01, yz, ok = shadow_vertex_edge(
            a0,
            edge[0],
            edge[1],
            edge[2],
            pos_a,
            vnormal_a,
            pos_b,
            vnormal_b,
            fnormal_b,
            mates_b,
            expand,
            forward,
        )
        if ok:
            same = (forward != 0) == (edge[3] != 0)
            s02 += s01 * wp.where(same, wp.int32(-1), wp.int32(1))
            if k < 2 and (k == 0 or (s01 != 0) != flag):
                flag = s01 != 0
                yzz = wp.vec3d(yz[0], yz[1], yz[1])
                if k == 0:
                    yzz_left = yzz
                else:
                    yzz_right = yzz
                k += 1
    if s02 == 0:
        return s02, wp.float64(0.0), False
    a = pos_a[a0]
    z02 = interpolate(yzz_left, yzz_right, a[1])[1]
    if forward != 0:
        if not shadows(a[2], z02, wp.float64(0.0) - fnormal_b[b2][2]):
            s02 = wp.int32(0)
    else:
        if not shadows(z02, a[2], with_sign(expand, fnormal_b[b2][2])):
            s02 = wp.int32(0)
    return s02, z02, True


@wp.func
def shadow_edge_face(
    a1: wp.int32,
    b2: wp.int32,
    faces_a: wp.array[wp.int32],
    pos_a: wp.array[wp.vec3d],
    vnormal_a: wp.array[wp.vec3d],
    fnormal_a: wp.array[wp.vec3d],
    mates_a: wp.array[wp.int32],
    faces_b: wp.array[wp.int32],
    pos_b: wp.array[wp.vec3d],
    vnormal_b: wp.array[wp.vec3d],
    fnormal_b: wp.array[wp.vec3d],
    mates_b: wp.array[wp.int32],
    expand: wp.int32,
    forward: wp.int32,
) -> tuple[wp.int32, wp.vec3d]:
    # ``Kernel12``: the signed crossing of edge a1 (its forward halfedge) with face b2, and where.
    # A is P and B is Q when ``forward``, the other way round otherwise. Zero is no crossing.
    k = wp.int32(0)
    x12 = wp.int32(0)
    flag = wp.bool(False)
    lr0_left = wp.vec3d()
    lr0_right = wp.vec3d()
    lr1_left = wp.vec3d()
    lr1_right = wp.vec3d()
    edge_start = faces_a[a1]
    edge_end = faces_a[halfedge_next(a1)]
    for j in range(2):
        vert = wp.where(j == 0, edge_start, edge_end)
        s, z, ok = shadow_vertex_face(
            vert,
            b2,
            pos_a,
            vnormal_a,
            faces_b,
            pos_b,
            vnormal_b,
            fnormal_b,
            mates_b,
            expand,
            forward,
        )
        if ok:
            x12 += s * wp.where((j == 0) == (forward != 0), wp.int32(1), wp.int32(-1))
            if k < 2 and (k == 0 or (s != 0) != flag):
                flag = s != 0
                p = pos_a[vert]
                l0 = wp.vec3d(p[0], p[2], p[1])
                l1 = wp.vec3d(p[0], z, p[1])
                if k == 0:
                    lr0_left = l0
                    lr1_left = l1
                else:
                    lr0_right = l0
                    lr1_right = l1
                k += 1
    for i in range(3):
        edge = face_edge(faces_b, mates_b, b2, i)
        s = wp.int32(0)
        xyzz = wp.vec4d()
        ok = wp.bool(False)
        if forward != 0:
            s, xyzz, ok = shadow_edge_edge(
                a1,
                edge_start,
                edge_end,
                edge[0],
                edge[1],
                edge[2],
                pos_a,
                vnormal_a,
                fnormal_a,
                mates_a,
                pos_b,
                vnormal_b,
                fnormal_b,
                mates_b,
                expand,
            )
        else:
            s, xyzz, ok = shadow_edge_edge(
                edge[0],
                edge[1],
                edge[2],
                a1,
                edge_start,
                edge_end,
                pos_b,
                vnormal_b,
                fnormal_b,
                mates_b,
                pos_a,
                vnormal_a,
                fnormal_a,
                mates_a,
                expand,
            )
        if ok:
            x12 -= s * wp.where(edge[3] != 0, wp.int32(1), wp.int32(-1))
            if k < 2 and (k == 0 or (s != 0) != flag):
                flag = s != 0
                z0 = xyzz[2]
                z1 = xyzz[3]
                if forward == 0:
                    z0 = xyzz[3]
                    z1 = xyzz[2]
                l0 = wp.vec3d(xyzz[0], z0, xyzz[1])
                l1 = wp.vec3d(xyzz[0], z1, xyzz[1])
                if k == 0:
                    lr0_left = l0
                    lr1_left = l1
                else:
                    lr0_right = l0
                    lr1_right = l1
                k += 1
    v12 = wp.vec3d()
    if x12 != 0:
        xzyy = intersect(lr0_left, lr0_right, lr1_left, lr1_right)
        v12 = wp.vec3d(xzyy[0], xzyy[2], xzyy[1])
    return x12, v12


# -- Manifold v4.0.0's tie decisions: one consistent perturbation of both operands -----------------
# Coordinates within ``tol`` (the smaller operand's ``epsilon``, ``TieTol``) are ties, decided by
# how much one real displacement of the vertices (``Moved``) changes each side, so values equal up
# to rounding are taken as equal and every tie falls one way. The functions below are
# ``boolean3.cpp``'s ``Shadow01``, ``Kernel11``, ``Kernel02`` and ``Kernel12`` with ``shared.h``'s
# ``Interpolate``, ``InterpolateLine``, ``Intersect`` and ``IntersectZ``; like the ones above they
# compare interpolated coordinates exactly, so call them only from unfused kernels.


@wp.struct
class TieOperand:
    """
    One operand of the tie-deciding predicates: its faces, positions, mates and their ``Moved``.

    A vertex moves to ``positions[v] + move_scale * directions[v] + move_shift``
    (``positions[v] + move_shift`` when ``move_scale`` is zero, ``Moved::Still``): its
    ``Displacements`` for a Boolean operand, its pseudo-normal for a queried mesh (``Queried``).
    """

    faces: wp.array[wp.int32]
    positions: wp.array[wp.vec3d]
    mates: wp.array[wp.int32]
    directions: wp.array[wp.vec3d]
    move_scale: wp.float64
    move_shift: wp.vec3d


@wp.func
def tie_moved(m: TieOperand, v: wp.int32) -> wp.vec3d:
    # ``Moved::operator[]``.
    if m.move_scale == wp.float64(0.0):
        return m.positions[v] + m.move_shift
    return m.positions[v] + m.move_scale * m.directions[v] + m.move_shift


@wp.func
def tie_shadows(
    p: wp.float64, q: wp.float64, moved_p: wp.float64, moved_q: wp.float64, tol: wp.float64
) -> wp.bool:
    # ``Shadows``: p < q, or at a tie (within tol) whichever the moves change less.
    if wp.abs(p - q) > tol:
        return p < q
    return moved_p - p < moved_q - q


@wp.func
def tie_shadows_x(
    p: wp.float64,
    q: wp.float64,
    vp: wp.int32,
    vq: wp.int32,
    m_p: TieOperand,
    m_q: TieOperand,
    tol: wp.float64,
) -> wp.bool:
    # ``ShadowsX``: ``tie_shadows`` of two vertices' x, the moves formed only at a tie.
    if wp.abs(p - q) > tol:
        return p < q
    return tie_moved(m_p, vp)[0] - p < tie_moved(m_q, vq)[0] - q


@wp.func
def interpolate_clamped(a_left: wp.vec3d, a_right: wp.vec3d, x: wp.float64) -> wp.vec2d:
    # v4.0.0's ``Interpolate``: x clamped to the segment's span first, then as ``interpolate``.
    lo = wp.min(a_left[0], a_right[0])
    hi = wp.max(a_left[0], a_right[0])
    xc = wp.min(wp.max(x, lo), hi)
    return interpolate(a_left, a_right, xc)


@wp.func
def interpolate_line(a_left: wp.vec3d, a_right: wp.vec3d, x: wp.float64) -> wp.vec2d:
    # ``InterpolateLine``: the (y, z) of the whole line at x, always measured from a_left.
    dx = a_right[0] - a_left[0]
    t = wp.float64(0.5)
    if dx != wp.float64(0.0):
        t = (x - a_left[0]) / dx
    return wp.vec2d(
        a_left[1] + t * (a_right[1] - a_left[1]), a_left[2] + t * (a_right[2] - a_left[2])
    )


@wp.func
def intersect_snapped(
    a_left: wp.vec3d, a_right: wp.vec3d, b_left_in: wp.vec3d, b_right_in: wp.vec3d, tol: wp.float64
) -> wp.vec4d:
    # v4.0.0's ``Intersect``: b's ends snapped to a's y within tol, the parameter clamped to the
    # segment, then as ``intersect``.
    b_left = b_left_in
    b_right = b_right_in
    if wp.abs(b_left[1] - a_left[1]) <= tol:
        b_left = wp.vec3d(b_left[0], a_left[1], b_left[2])
    if wp.abs(b_right[1] - a_right[1]) <= tol:
        b_right = wp.vec3d(b_right[0], a_right[1], b_right[2])
    dy_left = b_left[1] - a_left[1]
    dy_right = b_right[1] - a_right[1]
    use_left = wp.abs(dy_left) < wp.abs(dy_right)
    dx = a_right[0] - a_left[0]
    lam = wp.where(use_left, dy_left, dy_right) / (dy_left - dy_right)
    if not wp.isfinite(lam):
        lam = wp.float64(0.0)
    if use_left:
        lam = wp.min(wp.max(lam, wp.float64(0.0)), wp.float64(1.0))
    else:
        lam = wp.min(wp.max(lam, wp.float64(-1.0)), wp.float64(0.0))
    x = lam * dx + wp.where(use_left, a_left[0], a_right[0])
    a_dy = a_right[1] - a_left[1]
    b_dy = b_right[1] - b_left[1]
    use_a = wp.abs(a_dy) < wp.abs(b_dy)
    y0 = wp.where(use_a, a_left[1], b_left[1])
    y1 = wp.where(use_a, a_right[1], b_right[1])
    y = lam * wp.where(use_a, a_dy, b_dy) + wp.where(use_left, y0, y1)
    z = lam * (a_right[2] - a_left[2]) + wp.where(use_left, a_left[2], a_right[2])
    w = lam * (b_right[2] - b_left[2]) + wp.where(use_left, b_left[2], b_right[2])
    return wp.vec4d(x, y, z, w)


@wp.func
def intersect_z(
    a_left: wp.vec3d, a_right: wp.vec3d, b_left: wp.vec3d, b_right: wp.vec3d
) -> wp.vec2d:
    # ``IntersectZ``: the two z of ``Intersect`` on the whole lines, measured from the left.
    dy_left = b_left[1] - a_left[1]
    dy_right = b_right[1] - a_right[1]
    t = wp.float64(0.5)
    if dy_left != dy_right:
        t = dy_left / (dy_left - dy_right)
    return wp.vec2d(
        a_left[2] + t * (a_right[2] - a_left[2]), b_left[2] + t * (b_right[2] - b_left[2])
    )


@wp.func
def tie_vertex_edge(
    a0: wp.int32,
    b1s: wp.int32,
    b1e: wp.int32,
    m_a: TieOperand,
    m_b: TieOperand,
    tol: wp.float64,
    forward: wp.int32,
) -> tuple[wp.int32, wp.vec2d, wp.bool]:
    # ``Shadow01``: whether vertex a0 shadows edge b1s-b1e (in x, then y), and the edge's (y, z)
    # at the vertex's x; the flag is "yz01 is finite", the vertex's x within the edge's.
    a0x = m_a.positions[a0][0]
    b1sx = m_b.positions[b1s][0]
    b1ex = m_b.positions[b1e][0]
    s01 = wp.int32(0)
    if forward != 0:
        s01 = shadow_step(tie_shadows_x(a0x, b1ex, a0, b1e, m_a, m_b, tol)) - shadow_step(
            tie_shadows_x(a0x, b1sx, a0, b1s, m_a, m_b, tol)
        )
    else:
        s01 = shadow_step(tie_shadows_x(b1sx, a0x, b1s, a0, m_b, m_a, tol)) - shadow_step(
            tie_shadows_x(b1ex, a0x, b1e, a0, m_b, m_a, tol)
        )
    yz = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    valid = wp.bool(False)
    if s01 != 0:
        valid = True
        ps = m_b.positions[b1s]
        pe = m_b.positions[b1e]
        yz = interpolate_clamped(ps, pe, a0x)
        ay = m_a.positions[a0][1]
        y = yz[0]
        may = ay
        myz = yz[0]
        if wp.abs(ay - yz[0]) <= tol:
            ma0 = tie_moved(m_a, a0)
            y = interpolate_line(ps, pe, a0x)[0]
            may = ma0[1]
            myz = interpolate_line(tie_moved(m_b, b1s), tie_moved(m_b, b1e), ma0[0])[0]
        shadows = wp.bool(False)
        if forward != 0:
            shadows = tie_shadows(ay, y, may, myz, tol)
        else:
            shadows = tie_shadows(y, ay, myz, may, tol)
        if not shadows:
            s01 = wp.int32(0)
    return s01, yz, valid


@wp.func
def tie_edge_edge(
    p1s: wp.int32,
    p1e: wp.int32,
    q1s: wp.int32,
    q1e: wp.int32,
    m_p: TieOperand,
    m_q: TieOperand,
    tol: wp.float64,
) -> tuple[wp.int32, wp.vec4d, wp.bool]:
    # ``Kernel11``: whether edge p1s-p1e of P passes above or below edge q1s-q1e of Q where they
    # cross in the xy projection, and the crossing (x, y, z of p, z of q).
    k = wp.int32(0)
    s11 = wp.int32(0)
    flag = wp.bool(False)
    p_left = wp.vec3d()
    p_right = wp.vec3d()
    q_left = wp.vec3d()
    q_right = wp.vec3d()
    # Which vertex each of the left and right came from, and whether it is P's.
    vert_left = wp.int32(0)
    vert_right = wp.int32(0)
    of_p_left = wp.bool(False)
    of_p_right = wp.bool(False)
    for i in range(2):
        p0 = wp.where(i == 0, p1s, p1e)
        s01, yz, ok = tie_vertex_edge(p0, q1s, q1e, m_p, m_q, tol, 1)
        if ok:
            s11 += s01 * wp.where(i == 0, wp.int32(-1), wp.int32(1))
            if k < 2 and (k == 0 or (s01 != 0) != flag):
                flag = s01 != 0
                p = m_p.positions[p0]
                q = wp.vec3d(p[0], yz[0], yz[1])
                if k == 0:
                    p_left = p
                    q_left = q
                    vert_left = p0
                    of_p_left = True
                else:
                    p_right = p
                    q_right = q
                    vert_right = p0
                    of_p_right = True
                k += 1
    for i in range(2):
        q0 = wp.where(i == 0, q1s, q1e)
        s10, yz, ok = tie_vertex_edge(q0, p1s, p1e, m_q, m_p, tol, 0)
        if ok:
            s11 += s10 * wp.where(i == 0, wp.int32(-1), wp.int32(1))
            if k < 2 and (k == 0 or (s10 != 0) != flag):
                flag = s10 != 0
                q = m_q.positions[q0]
                p = wp.vec3d(q[0], yz[0], yz[1])
                if k == 0:
                    p_left = p
                    q_left = q
                    vert_left = q0
                    of_p_left = False
                else:
                    p_right = p
                    q_right = q
                    vert_right = q0
                    of_p_right = False
                k += 1
    xyzz = wp.vec4d()
    if s11 == 0:
        return s11, xyzz, False
    xyzz = intersect_snapped(p_left, p_right, q_left, q_right, tol)
    z = xyzz[2]
    w = xyzz[3]
    mz = z
    mw = w
    if wp.abs(z - w) <= tol:
        # The crossing as it is and as moved, by the same formula.
        mp_left = wp.vec3d()
        mq_left = wp.vec3d()
        mp_right = wp.vec3d()
        mq_right = wp.vec3d()
        for j in range(2):
            vert = wp.where(j == 0, vert_left, vert_right)
            of_p = wp.where(j == 0, of_p_left, of_p_right)
            mp = wp.vec3d()
            mq = wp.vec3d()
            if of_p:
                mp = tie_moved(m_p, vert)
                yz = interpolate_line(tie_moved(m_q, q1s), tie_moved(m_q, q1e), mp[0])
                mq = wp.vec3d(mp[0], yz[0], yz[1])
            else:
                mq = tie_moved(m_q, vert)
                yz = interpolate_line(tie_moved(m_p, p1s), tie_moved(m_p, p1e), mq[0])
                mp = wp.vec3d(mq[0], yz[0], yz[1])
            if j == 0:
                mp_left = mp
                mq_left = mq
            else:
                mp_right = mp
                mq_right = mq
        zw = intersect_z(p_left, p_right, q_left, q_right)
        mzw = intersect_z(mp_left, mp_right, mq_left, mq_right)
        z = zw[0]
        w = zw[1]
        mz = mzw[0]
        mw = mzw[1]
    if not tie_shadows(z, w, mz, mw, tol):
        s11 = wp.int32(0)
    return s11, xyzz, True


@wp.func
def tie_vertex_face(
    a0: wp.int32, b2: wp.int32, m_a: TieOperand, m_b: TieOperand, tol: wp.float64, forward: wp.int32
) -> tuple[wp.int32, wp.float64, wp.bool]:
    # ``Kernel02``: whether vertex a0 lies below (forward) or above face b2 in z, and the face's z
    # under the vertex; the flag is "z02 is finite".
    k = wp.int32(0)
    s02 = wp.int32(0)
    flag = wp.bool(False)
    yzz_left = wp.vec3d()
    yzz_right = wp.vec3d()
    edge_left = wp.vec4i()
    edge_right = wp.vec4i()
    for i in range(3):
        edge = face_edge(m_b.faces, m_b.mates, b2, i)
        s01, yz, ok = tie_vertex_edge(a0, edge[1], edge[2], m_a, m_b, tol, forward)
        if ok:
            same = (forward != 0) == (edge[3] != 0)
            s02 += s01 * wp.where(same, wp.int32(-1), wp.int32(1))
            if k < 2 and (k == 0 or (s01 != 0) != flag):
                flag = s01 != 0
                yzz = wp.vec3d(yz[0], yz[1], yz[1])
                if k == 0:
                    yzz_left = yzz
                    edge_left = edge
                else:
                    yzz_right = yzz
                    edge_right = edge
                k += 1
    if s02 == 0:
        return s02, wp.float64(0.0), False
    a = m_a.positions[a0]
    z02 = interpolate_clamped(yzz_left, yzz_right, a[1])[1]
    z = z02
    maz = a[2]
    mz02 = z02
    if wp.abs(a[2] - z02) <= tol:
        # The face's z under the vertex as it is and as moved, by the same formula.
        ma = tie_moved(m_a, a0)
        yz_l = interpolate_line(m_b.positions[edge_left[1]], m_b.positions[edge_left[2]], a[0])
        yz_r = interpolate_line(m_b.positions[edge_right[1]], m_b.positions[edge_right[2]], a[0])
        myz_l = interpolate_line(tie_moved(m_b, edge_left[1]), tie_moved(m_b, edge_left[2]), ma[0])
        myz_r = interpolate_line(
            tie_moved(m_b, edge_right[1]), tie_moved(m_b, edge_right[2]), ma[0]
        )
        z = interpolate_line(
            wp.vec3d(yz_l[0], yz_l[1], yz_l[1]), wp.vec3d(yz_r[0], yz_r[1], yz_r[1]), a[1]
        )[1]
        maz = ma[2]
        mz02 = interpolate_line(
            wp.vec3d(myz_l[0], myz_l[1], myz_l[1]), wp.vec3d(myz_r[0], myz_r[1], myz_r[1]), ma[1]
        )[1]
    shadows = wp.bool(False)
    if forward != 0:
        shadows = tie_shadows(a[2], z, maz, mz02, tol)
    else:
        shadows = tie_shadows(z, a[2], mz02, maz, tol)
    if not shadows:
        s02 = wp.int32(0)
    return s02, z02, True


@wp.func
def tie_edge_face(
    a1: wp.int32, b2: wp.int32, m_a: TieOperand, m_b: TieOperand, tol: wp.float64, forward: wp.int32
) -> tuple[wp.int32, wp.vec3d]:
    # ``Kernel12``: the signed crossing of edge a1 (its forward halfedge) with face b2, and where.
    # A is P and B is Q when ``forward``, the other way round otherwise. Zero is no crossing.
    k = wp.int32(0)
    x12 = wp.int32(0)
    flag = wp.bool(False)
    lr0_left = wp.vec3d()
    lr0_right = wp.vec3d()
    lr1_left = wp.vec3d()
    lr1_right = wp.vec3d()
    edge_start = m_a.faces[a1]
    edge_end = m_a.faces[halfedge_next(a1)]
    for j in range(2):
        vert = wp.where(j == 0, edge_start, edge_end)
        s, z, ok = tie_vertex_face(vert, b2, m_a, m_b, tol, forward)
        if ok:
            x12 += s * wp.where((j == 0) == (forward != 0), wp.int32(1), wp.int32(-1))
            if k < 2 and (k == 0 or (s != 0) != flag):
                flag = s != 0
                p = m_a.positions[vert]
                l0 = wp.vec3d(p[0], p[2], p[1])
                l1 = wp.vec3d(p[0], z, p[1])
                if k == 0:
                    lr0_left = l0
                    lr1_left = l1
                else:
                    lr0_right = l0
                    lr1_right = l1
                k += 1
    for i in range(3):
        edge = face_edge(m_b.faces, m_b.mates, b2, i)
        s = wp.int32(0)
        xyzz = wp.vec4d()
        ok = wp.bool(False)
        if forward != 0:
            s, xyzz, ok = tie_edge_edge(edge_start, edge_end, edge[1], edge[2], m_a, m_b, tol)
        else:
            s, xyzz, ok = tie_edge_edge(edge[1], edge[2], edge_start, edge_end, m_b, m_a, tol)
        if ok:
            x12 -= s * wp.where(edge[3] != 0, wp.int32(1), wp.int32(-1))
            if k < 2 and (k == 0 or (s != 0) != flag):
                flag = s != 0
                z0 = xyzz[2]
                z1 = xyzz[3]
                if forward == 0:
                    z0 = xyzz[3]
                    z1 = xyzz[2]
                l0 = wp.vec3d(xyzz[0], z0, xyzz[1])
                l1 = wp.vec3d(xyzz[0], z1, xyzz[1])
                if k == 0:
                    lr0_left = l0
                    lr1_left = l1
                else:
                    lr0_right = l0
                    lr1_right = l1
                k += 1
    v12 = wp.vec3d()
    if x12 != 0:
        xzyy = intersect_snapped(lr0_left, lr0_right, lr1_left, lr1_right, tol)
        v12 = wp.vec3d(xzyy[0], xzyy[2], xzyy[1])
    return x12, v12


@wp.func
def project(normal: wp.vec3d, p: wp.vec3d) -> wp.vec2d:
    # ``GetAxisAlignedProjection``: drop the normal's dominant axis, keeping the polygon CCW.
    a = wp.vec3d(wp.abs(normal[0]), wp.abs(normal[1]), wp.abs(normal[2]))
    r = wp.vec2d(p[1], p[2])
    m = normal[0]
    if a[2] > a[0] and a[2] > a[1]:
        r = wp.vec2d(p[0], p[1])
        m = normal[2]
    elif a[1] > a[0]:
        r = wp.vec2d(p[2], p[0])
        m = normal[1]
    if m < wp.float64(0.0):
        r = wp.vec2d(wp.float64(0.0) - r[0], r[1])
    return r


def _declare_map_kernels() -> None:
    """
    Pre-declare this module's forking ``wp.map`` signatures so each builds one module, not three.

    See ``kernels/array.py::declare_map_signatures`` for why this exists, how the table was
    derived and what forks a ``wp.map`` module; only this module's *own* forking ops belong
    here (the shared builtins are declared there).
    """
    dense = map_probe
    declare_map_signatures([(angle_defect, (dense(wp.float32),), wp.float32)])


_declare_map_kernels()


@declare_lazy_kernels
def _declare_lazy_map_kernels() -> None:
    """Declare the ``wp.map`` signatures this module's ops are reached at, each its own module."""
    dense = map_probe
    declare_map_signatures(
        [
            (is_in_aabb, (dense(wp.vec3), wp.vec3(), wp.vec3()), wp.bool),
            (is_in_obb, (dense(wp.vec3), wp.mat33(), wp.vec3(), wp.vec3()), wp.bool),
            (polar_unit, (dense(wp.float64),), wp.vec2d),
            (vector_angle, (dense(wp.vec3), dense(wp.vec3)), wp.float32),
        ]
    )
