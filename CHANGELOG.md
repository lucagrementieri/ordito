# Changelog

All notable changes to ordito are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and ordito adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with a pre-1.0 caveat: while the
version is `0.x`, a **minor** bump may change a public signature, add or remove a public module,
or raise the `warp-lang` floor, and a **patch** bump is limited to bug fixes and documentation.

ordito is pre-1.0. The public API is safe to build on — it is covered by an extensive regression
suite and a nine-library parity gate — but until 1.0 a public signature may move a positional
argument to a keyword or gain a required parameter between minor versions. 1.0 will be the point
at which public function signatures become a commitment: module, name and positional argument
order stable, with change limited to additive keyword arguments.

Entries are written by hand rather than generated from commit messages: the git history is mostly
internal engineering (kernel-shape refactors, measurement rounds, review passes) that is not a
user-facing change, and a generated log would bury the handful of entries that are.

Every level-2 heading below is a released version, and `release.yml` cuts the GitHub Release body
from the one matching its tag — so prose sections do not belong between them.

## [Unreleased]

- **Removed**: the `max_triangle_collisions` keyword of `validation.is_self_intersecting` and
  `face_self_intersecting_mask`, and of `intersection.mesh_with_mesh`, `mesh_collision_pairs` and `collision_masks`. It
  sized a buffer and never changed an answer; the buffer now sizes itself. Drop the keyword.
- **Removed**: the `accuracy` keyword of `proximity.signed_distance_on_mesh`. It tuned an approximation that
  `sign_mode="winding"` no longer signs by. Drop the keyword.
- `proximity.signed_distance_on_mesh` and `signed_distance_grid` with `sign_mode="winding"` take any `wp.Mesh` as `mesh=`,
  where one built without `support_winding_number=True` raised a `ValueError`.
- `levelset.signed_distance_level_set`, `levelset.offset_mesh` and `proximity.signed_distance_grid` count their signs along the
  lattice's columns in both sign modes: 0.1 to 0.85 times the time on both devices, and the exact winding number on
  every mesh with `sign_mode="winding"`. An open mesh on a lattice of tens of millions of nodes can take 1.6 times as
  long, one on a lattice of 16 cells a side on the CPU 1.25 times, and thousands of loose triangles up to 1.9 times.
- `intersection.mesh_with_mesh`, `mesh_collision_pairs` and `collision_masks` take 0.5 to 0.9 times the time on meshes up to
  tens of thousands of faces, and the self-intersection tests on the CPU 0.1 to 0.85 times, with the same answers. Against
  a held `mesh` of tens of millions of faces a call can take 1.5 times as long (4 ms for 3).
- `proximity.winding_number` on an open mesh takes 0.2 to 0.45 times the time on the CPU.
- The direct solver of `ordito.cholesky` refactors in 0.5 to 0.7 times the time on CUDA, and what factors
  through it gains with it (`slim`, `arap`, `lscm`, `smooth_region`, `FixedVertexSolver`: 0.75 to 0.95 times). A first
  factorization on CUDA orders its rows in fewer steps, 0.85 to 0.97 times as long as a whole. It no
  longer links Warp's MathDx objects, so two Warp builds sharing a kernel cache cannot break it. Solutions
  agree with the previous release's to rounding.
- `boolean.split_by_plane` and `trim_by_plane` pair the flat caps' triangles in time linear in the cap: 0.9 to 0.95
  times as long on CUDA from 5 000 faces, the same meshes.
- `smoothing.filter_implicit_fairing` follows a surface with needles to `float32` accuracy: its cotangents were
  formed in `float32`, which put a scan's pinched vertices up to a few thousandths of its size off and could leave
  the solve wandering for its every iteration. A conformalized flow carried past the point where a closed surface
  has shrunk away now rests there instead of drifting off. Flows that pinch or collapse take milliseconds where
  they took seconds to minutes, ten passes 0.5 to 1.0 times as long elsewhere on CUDA, and the CPU 0.05 to 0.4
  times. A small closed surface collapsing outright within ten passes may take 1.6 times as long.
- `polyline.polyline_point_distance` passes over the stretches of a long curve that are too far from a
  point to matter: 0.03 to 0.4 times the time on CUDA for thousands of points against tens of thousands of
  segments, 0.02 to 0.35 times on the CPU from a few hundred segments. The distances are the same.
- `grouping.unique_1d` and `grouping.group` on 32-bit integers that fill most of their range (indices, labels)
  count them instead of sorting: on CUDA 0.8 times the time on tens of thousands of values and 0.1 to 0.2
  times on tens of millions, on the CPU 0.1 to 0.6 times.
- `grouping.group_int_rows` on a million pairs or more takes 0.55 to 0.8 times the time on CUDA, in a third of the
  transient memory.
- `proximity.signed_distance_on_mesh(sign_mode="pseudonormal")` without `mesh=` builds no `wp.Mesh` on CUDA: 0.5 to
  0.9 times the time from tens of thousands of points, and 0.25 to 0.45 times for millions of points against a mesh
  of tens of millions of faces.
- `smoothing.filter_laplacian`, `filter_taubin`, `filter_humphrey`, `filter_mut_dif_laplacian` and `inflate` without
  a `laplacian_operator` assemble no matrix: a single iteration takes 0.45 times the time on CUDA and 0.15 to 0.25
  times on the CPU, ten iterations 0.6 to 0.85 and 0.45 to 0.7 times.
- `points.convex_superset_mask` runs its coarsest set of tetrahedra over a large cloud first and the
  requested one over what is left: 0.15 to 0.7 times the time on 14 million points, from smaller clouds
  on the CPU. It may keep fewer points than before, never one vertex of the hull fewer.
- `proximity.signed_distance_on_mesh(mesh=)` does the same for all three signs: 0.1 to 0.6 times the time
  for up to 65 000 points on 28 million faces on CUDA, and the same answers.
- `proximity.closest_point_on_mesh(mesh=)` and `normals_at_closest_faces` no longer copy the tree of the
  `wp.Mesh` you hold for a moderate number of points on CUDA: 0.1 to 0.5 times the time on 28 million
  faces, and the same answers.
- `points.convex_subset_mask` and `convex_subset` drop the points deep inside a very large cloud before
  they sweep their directions on CUDA: 0.4 to 0.65 times the time on 14 million points, the same answer.
- `bounds.oriented_bounding_box` takes 0.55 times the time on 14 million points, and 0.1 to 0.3 times on
  the CPU, where the filter now runs from 4 096 points. The box is the same.
- `validation.is_winding_consistent`, `is_orientable`, `face_flip_mask`, `repair.make_winding_consistent`
  and `make_normals_outward` see that a closed mesh is already wound consistently without pairing its
  halfedges: 0.1 to 0.5 times the time on both devices. An open or badly wound mesh pays one more short
  pass. `repair.make_volume` pairs them only for a mesh of negative volume (0.15 to 0.35 times).
- `smoothing.filter_sharpen`, `filter_neighborhood_average`, `filter_scalar_laplacian` and
  `filter_humphrey(method="meshlab")` assemble no operator when handed none: 0.35 to 0.8 times the time on CUDA and 0.2 to
  0.8 times on the CPU, in less memory, the same values to rounding.
- `smoothing.filter_laplacian` keeps the volume of a closed mesh with one rescale after the last iteration, the same
  positions as a rescale after each: ten iterations take 0.5 to 0.6 times the time on CUDA and 0.7 times on the CPU.
  A mesh with a boundary takes 0.92 to 0.98 times on CUDA.
- On a mesh of tens of millions of faces, closest-point and signed-distance calls given a built `mesh` take 2 to
  10 ms less from a few thousand points near the surface, and the ray functions take half the time from a ray to
  four faces. Large calls of both need a third less transient device memory.
- `linalg.multigrid_preconditioner` takes 0.5 to 0.9 times the time on a closed mesh's Laplacian, whose
  coarsest level is singular.
- `linalg.eigsh` and `spectral.laplacian_eigenpairs` take about 0.4 times the time for 20 eigenpairs and 0.2 times
  for 50 or more, in less memory, on both devices. The pairs meet the same tolerance.
- Long conjugate-gradient solves on CUDA (`solve_spd`, `solve_spd_columns`) take about 0.87 times the time,
  with the same answers and iteration counts.
- Calls on the CPU device cost less fixed time: kernels there are launched, and arrays allocated, filled
  and copied, without Warp's per-call resolution. A mesh of a few thousand faces runs in 0.8 times the
  time on average.
- On the CPU the heat method's functions (`heat_geodesic`, `heat_signed_distance`, `extend_scalar`,
  `transport_tangent_vectors`, `log_map` and their point-cloud forms) factor their systems on the first
  call instead of iterating: 0.1 to 0.6 times the time on most meshes. A `Trimesh` therefore holds the
  factorizations after one call there, not two; `Trimesh.release_factorizations` drops them.
- `parametrization.arap(solver="auto")` factors its global step as soon as its first solve shows it is
  long, and always on the CPU: 0.1 to 0.25 times the time there, and down to 0.2 times on CUDA for free
  boundaries. `harmonic`, `tutte`, `lscm`, `smooth_region`, `smooth_region_fixed_rim` and
  `min_quad_with_fixed` factor smaller systems than they did, mostly on the CPU: 0.2 to 0.8 times the time.
  A `min_quad_with_fixed` with half its vertices pinned and no `coordinates` can take up to 1.7 times.
- `cholesky.sparse_cholesky` on the CPU takes 0.25 to 0.6 times the time, `refactor` and `with_operator`
  0.13 to 0.25, a solve 0.4 to 0.55, and the fronts a factorization needs about a twentieth of the memory.
  What factors there follows: `lscm`, `harmonic`, `arap`, `slim` and `smooth_region` in 0.2 to 0.65 times
  the time.
- `linalg.solve_spd_columns(preconditioner="adaptive")` and `linalg.min_quad_with_fixed` predict how many
  rounds their first iteration has left and switch method where that costs less, in place of one test at a
  fixed round: 0.43 to 0.98 times the time on systems that take over 100 rounds, a 440 k-vertex scan up to
  1.04, a half-pinned graded mesh without `coordinates` 1.17. The constant
  `linalg.CG_CHEBYSHEV_PROBE_ITERATIONS` is replaced by `linalg.CG_ESCALATION_ROUNDS` and
  `linalg.CG_PROBE_LOOK_FROM`.
- `cholesky.sparse_cholesky`, and every direct solve through it, no longer slows down on a system in
  thousands of small pieces, such as `linalg.min_quad_with_fixed(solver="direct")` with most vertices
  pinned. Without `coordinates` all the pieces shared one dense front of thousands of rows: a sphere of
  164 k vertices, 80 % pinned, took 18 s on the CPU and now takes 45 ms (55 ms to 3.3 on the GPU).
  Other systems of that kind take 0.35 to 0.95 times the time; connected ones are unchanged.
- `linalg.min_quad_with_fixed` with many vertices pinned (about half) no longer factors a system its
  iteration has solved but for a few coordinates near zero: some rounds more settle them, in 0.4 to 0.6
  times the time on the GPU, or 0.1 to 0.6 times where no `coordinates` are given.
- `cholesky.sparse_cholesky` on the CPU orders small systems for the CPU: 0.2 to 0.55 times the time
  up to about 3 000 rows and 0.85 to 0.95 times beyond, and so for what factors there (`arap`, `lscm`,
  `harmonic`, `smooth_region`, the heat solvers).
- `linalg.min_quad_with_fixed` (and every solve under `preconditioner="adaptive"`) tells a long solve
  from a short one after 50 rounds instead of 150, and factors a long one at once where the vertices'
  `coordinates` are given, or on the CPU. On the GPU with coordinates, 0.02 to 0.9 times the time on
  the scans and the graded meshes; without them, 0.6 to 0.95 times. On the CPU 0.03 to 0.4 times.
  Systems that settle in a few rounds take what they did. Pass `coordinates` where you have them.
- `smoothing.smooth_region` solves regions of 2 000 to 300 000 free vertices (from 1 000 on the CPU)
  by a sparse factorization instead of iterating: 0.2 to 0.9 times the time on the GPU, the most with
  cotangent weights, and 0.05 to 0.7 times on the CPU. `holes.refill_region(refine="density")`,
  `holes.stitch_smooth` and the refined hole fills gain with it on patches that large. Positions agree
  with the iteration's to its tolerance.
- Smoothing or refining a small region of a large mesh costs the region's size rather than the mesh's:
  `smoothing.smooth_region`, `smoothing.smooth_region_fixed_rim` (from a million faces on the GPU and
  32 000 on the CPU), `remesh.subdivide_region_to_size` and `remesh.refine_region_to_density` (from
  262 000 faces), and with them `holes.refill_region` and the refined hole fills. A thousandth of a
  28 M-face mesh takes 0.2 to 0.35 times the time it did. The answers are the same.
- `laplacian.robust_laplacian` and `remesh.intrinsic_delaunay` take 0.8 to 0.95 times the time they
  did on the GPU from about 70 000 faces, in two thirds of the memory. The answers are the same.
- On the GPU, nearest-point searches of clouds of a million points and more take about 0.8 times the
  time they did (`neighbors.nearest_neighbor_distance`, `neighbors.mutual_nearest`, the cloud metrics)
  and closest-point searches of meshes past 800 000 faces 0.9 to 1.0 times, in less memory. The
  answers are the same.
- `neighbors.query_nearest` takes `return_distances=False`, which returns the indices alone. A search
  of a large cloud for a neighbour table then takes up to a sixth less time on the GPU and nearly
  half the memory.
- `curvature.mls_principal_curvature` takes 0.1 to 0.2 times the time it did on the GPU with
  `method="rimls"` and 0.2 to 0.3 times with `method="apss"`, and 0.5 to 0.7 times on the CPU. The
  answers agree to rounding.
- `curvature.principal_curvature` takes 0.2 to 0.6 times the time it did on the GPU with
  `method="pyvista"`, in less than half the memory, and 0.36 to 0.73 times with
  `method="normal_cycles"`; `method="meyer"` and `curvature.vertex_curvatures` take 0.8 times on the
  CPU, where `method="pyvista"` is 1.05 to 1.25 times slower. The answers agree to rounding, but for
  two faces back to back on one edge: they now always fold by `pi`, where rounding picked its sign,
  and thin triangles' angles no longer lose digits to an arccosine.
- `smoothing.relax_approx(fit="quadric")` takes 0.7 to 0.8 times the time it did on the GPU, and
  `method="meshlib"` with the plane 0.91 times from 36 000 vertices. The default method's fits are now
  formed as exactly as `method="meshlib"`'s: its answers on the GPU move by up to 2e-6 of the mesh's
  diagonal, to those of the CPU.
- `points.point_frames` and `points.smooth_points_mls` take 0.63 to 0.9 times the time they did on the
  GPU, and `principal_curvature(method="normal_cycles")` 0.95 times from 400 000 vertices. The answers
  agree to rounding.
- `curvature.point_principal_curvature` is two to four times faster on the GPU and 1.6 times on the
  CPU, and `principal_curvature`'s default fit takes 0.73 to 0.86 times the time it did. The values are
  the same where the fit is well conditioned, and move by less than they differ between the CPU and the
  GPU where it is not.
- `curvature.vertex_curvatures` and `principal_curvature(method="meyer")` are two to seven times
  faster on the GPU, in a quarter of the memory on a large scan. Their values agree with the old ones to
  `float32` rounding, and are closer to exact on needle triangles. Where a boundary vertex's mean
  curvature normal lies in its plane, `H`, whose sign is then arbitrary, is now always negative, on both
  devices.
- `points.point_boundary_mask` is about four times faster on the GPU and the CPU, neighbour search
  aside, and seven times on a 14-million-point scan. `point_covariances`, `estimate_normals`,
  `smooth_points_bilateral` and `orient_normals` are up to three times faster on the GPU with about
  thirty neighbours. The answers are the same, except that no gap of `point_boundary_mask` measures more
  than a full turn any longer (a zero normal could give one).
- `neighbors.nearest_neighbor_distance`, `closest_pair` and `mutual_nearest`, `query_nearest` with one
  neighbour, the Chamfer and Hausdorff metrics of point clouds and `registration.icp` onto a point cloud are
  up to four times faster on the GPU, and hundreds of times on clouds with a dense clump or a few far
  outliers. The distances are the same; of exactly tied points another may be named. Two-way
  searches of clouds past a million points take up to two and a half times the memory they did.
- Closest-point calls given no `mesh=`, `validation.face_self_intersecting_mask`, and the neighbourhood
  sums and counts over a radius are no longer slow on the GPU when a few triangles or points lie far
  from the rest: up to thirty times faster on such meshes and five on such clouds. Of equally near
  faces another may be named.
- `neighbors.query_nearest` is no longer slow on the GPU on unevenly spread clouds, such as a scan with a
  few far outliers or a dense clump: it is up to a hundred times faster on those. The distances are the
  same; among equally near points another may be named.
- `neighbors.query_nearest`, and with it the point-cloud normals, frames, covariances and smoothings that
  search with it, is faster from about twenty neighbours on large clouds on the GPU. The distances are the
  same; among equally near points another may be named.
- `neighbors.geodesic_ball` and `GeodesicBallWalk`, and with them `smoothing.relax_approx` and
  `curvature.principal_curvature`, are faster on large meshes on the GPU when a ball holds a few hundred
  vertices or more. The balls are the same.
- `curvature.discrete_gaussian_curvature`, `points.normal_outlier_mask` and
  `interpolation.interpolate_from_points` are faster on clouds of a million points or more on the GPU,
  most of all with many points in a ball. The curvature agrees to rounding; the others are the same.
- `clustering.dbscan` and `points.cluster_outlier_mask` are faster on clouds of more than about a hundred
  thousand points on the GPU, most of all where many points share a ball. The labels are the same.
- `repair.make_normals_outward`, `validation.is_orientable` and `face_flip_mask`, and the component labels
  of `graph` and `adjacency`, are faster on meshes and graphs of a million items or more on the GPU, regular
  grids most of all. The answers are the same.
- `holes.fill_min_weight`, `fill_smooth` and `refill_region` are faster on large holes on the GPU, most
  of all on ragged rims such as those of a region cut out of a scan. The filled faces are the same.
- `validation.face_self_intersecting_mask` and `is_self_intersecting` find triangles that cross while
  sharing a vertex, which they skipped. Only pairs sharing an edge are left out: those can overlap
  only where they are folded flat on each other. A mesh reported clean before may now report crossings.
- `repair.fix_self_intersections(method="relax")` moves the vertices around each crossing until the
  sheets part, and keeps every face and every hole. It suits shallow crossings, such as those of a
  smooth hole fill. `max_expand` and `max_iter` now default to `None`, each method's own default.
- `repair.fix_self_intersections(method="local")` and `holes.refill_region` keep the mesh's own
  boundary open where the refilled region touches it, instead of closing it over.
- `holes.fill_smooth`, `holes.refill_region` and the smooth stitch split a patch's longest edges
  first. Patches have few thin triangles, lie closer to `method="meshlib"`'s and cross themselves less
  often. `remesh.subdivide_region_to_size` takes this as `longest_first=True`.
- `repair.remove_degree3_vertices` and `repair.straighten_boundary` return their faces in the same
  order every time under `ordito.config.set_deterministic`; on a CUDA device the order of the new
  ones varied, and with it which notches a later pass of `straighten_boundary` closed.
- `points.point_visible_mask` takes 0.63 of the time on a CUDA device on a 28 M-face scan, and 0.95-1.0
  on smaller ones; `points.convex_hull` takes 0.95-1.0. The same points are flagged; of coincident
  points another copy may be.
- `ray.contains_points` takes 0.05-0.4 of the time on a CUDA device for closed meshes of 300 000 faces
  and more, 0.2-0.5 on a 28 M-face scan from 100 000 points, and 0.04-0.3 on the CPU where the points
  are many for the faces; meshes with holes gain as much, but those of a long boundary. Points off the
  surface get the same answers.
- `proximity.signed_distance_on_mesh(sign_mode="parity")` takes 0.4-0.75 of the time on a CUDA device
  from 100 000 points, and from 10 000 on meshes of 300 000 faces and more; on the CPU 0.3-0.9 from
  20 000. `proximity.signed_distance_grid`, `levelset.offset_mesh` and the level sets that take a
  parity sign take 0.8-0.95 from about 50 000 nodes, and 0.7-0.9 on the CPU. Points off the surface
  keep their signs.
- `smoothing.inflate` and the filters that keep the volume take 0.85-0.95 of the time on a CUDA device,
  with the same results.
- `proximity.winding_number` takes 0.04-0.35 of the time on a CUDA device and 0.15-0.25 on the CPU, and
  a hundredth on a 28 M-face mesh with a million points. It counts the crossings of one ray and adds
  the solid angles of the mesh's boundary, so its results are closer to the exact sum than before,
  and a closed mesh gives whole numbers. A point exactly on a face gets the value of one side.
- `proximity.signed_distance_on_mesh(sign_mode="winding")` takes 0.07-0.5 of the time on a CUDA device
  for 100 000 points and more, and 0.3-0.8 for a few thousand, with the same signs. That now includes
  calls with more than a quarter million points or a mesh of the caller's.
- `remesh.quadric_decimate` takes 0.65 of the time on a CUDA device on a 28 M-face mesh, in two thirds
  of the memory, and 0.85-0.9 on meshes of about a million faces, with the same results.
- `remesh.quadric_decimate` with `config.set_deterministic(True)` returns the same mesh on every run on
  a CUDA device. The rule that keeps thin parts apart still summed face directions in arrival order,
  so a mesh with folded or thin regions could come out in a few different versions.
- `remesh.isotropic_remesh` takes 0.55 of the time on a CUDA device on meshes of about a million faces
  and 0.8-0.9 on smaller scans and on the CPU, with the same results.
- `remesh.subdivide_to_size` takes 0.5-0.9 of the time on a CUDA device from 170 000 faces on, and
  `repair.fix_degeneracies` 0.75 on scans of about a million faces, with the same results.
- `remesh.flip_to_delaunay` takes 0.4-0.45 of the time on a CUDA device on scanned meshes from 870 000
  faces on, `remesh.flip_by_objective` 0.7-0.8, and `remesh.subdivide_region_to_size` 0.7 on such a
  mesh; on the CPU the first and last take 0.8. The results are the same, and a 28 M-face mesh needs
  1.5 GB less.
- `heat.transport_tangent_vectors`, `heat.log_map` and `heat.PointCloudHeatSolver`'s transport take
  0.8-0.85 of the time on a CUDA device on meshes and clouds of about 100 000 to 250 000 vertices.
- Refining a small region of a large mesh takes less of the time on a CUDA device, with the same
  results: `remesh.refine_region_to_density` 0.1-0.85 from 260 000 faces on,
  `remesh.subdivide_region_to_size` 0.6-0.85, and `holes.refill_region` 0.75 on a 28 M-face mesh.
- `intersection.slice_mesh_with_plane` and `intersection.clip_mesh_with_field` take 0.15 of the time
  on a CUDA device on a 28 M-face mesh and 0.75 on an 870 000-face one, in a fraction of the scratch
  memory, with the same results.
- `laplacian.laplacian` with `edges=` takes 0.2-0.8 of the time on a CUDA device from 250 000 edges
  on, and `grouping.group_int_rows` of pairs and `edges.edges_unique` with `edges_sorted=` 0.8 from
  half a million rows, with the same results.
- `heat.fast_marching_distance` takes 0.3-0.5 of the time on a CUDA device from 70 000 faces on, and
  0.8-0.9 on smaller meshes, with the same distances to the last bit.
- `registration.icp(method="pyvista")` takes 0.6 of the time on a CUDA device against scanned meshes,
  and `levelset.signed_distance_level_set` with `wp.vec3d` bounds 0.55-0.9, with the same answers.
- `neighbors.query_nearest(k=1)` and `neighbors.mutual_nearest` take 0.4-0.7 of the time on a CUDA
  device between clouds of two million points and more that lie near each other, and with them the
  cloud and mesh distances of `metrics` that search one. Which of several equally near points is
  named may differ.
- `energies.hessian_energy` and `energies.curved_hessian_energy` take 0.5-0.8 of the time from
  40 000 vertices on, on both devices, and less memory. Their entries agree with the previous ones
  to rounding.
- `energies.k_harmonic` assembles the biharmonic operator in 0.25-0.6 of the time from 40 000
  vertices on, and the triharmonic one in 0.2-0.6, on both devices. It holds little more memory than
  the operator it returns, so a 14 M-vertex mesh now fits a 32 GB card.
- `linalg.multigrid_preconditioner` builds its hierarchy in 0.3 of the time on a 14 M-vertex mesh and
  0.7 on a 400 000-vertex one, in a fraction of the memory, and in 0.6 on the CPU. The hierarchy is
  the same to the last bit.
- `linalg.solve_spd_settled`, and with it `heat.heat_geodesic`, `heat.HeatSolver` and the heat
  transports, no longer analyse an operator's factorization before trying to solve it in patches, nor
  where its size alone says that it cannot fit: 0.9 of the time from 650 000 vertices on.
- The same solves skip the parts of a mesh the diffusion has not reached yet or has finished with:
  `heat.transport_tangent_vectors` takes 0.75 of the time on a 164 000-vertex sphere, `heat.log_map`,
  `heat.extend_scalar` and `heat.heat_signed_distance` 0.85-0.9. In deterministic mode the results are
  the same to the last bit.
- `laplacian.mesh_operator_pattern` and `laplacian.cotmatrix_entries_and_pattern` take 0.5 to 0.8 of the
  time on a CUDA device from 65 000 faces on, and so in part do their callers: `heat.heat_operators`,
  `energies.laplacian_smoothing_loss`, `energies.lscm_hessian`, `laplacian.robust_laplacian`. A pattern
  of that size makes one small host readback and has no `keys`: the field is `None`, and an entry's
  contributors end where the next entry's start. Operators over a held pattern take 0.75 of the time.
- `laplacian.cotmatrix`, `laplacian.laplacian`, `laplacian.graph_laplacian` and
  `laplacian.face_weighted_laplacian`, given no `pattern`, take 0.3 to 0.85 of the time on a CUDA device
  from 65 000 faces on, in about half the memory. They give the same matrices, and make one small host
  readback, so a build of that size can no longer be recorded into a graph.
- `graph.edges_to_neighbor_lists(sort_rows=True)`, and the default form under `ordito.config`'s
  determinism, take 0.65 to 0.75 of the time on a CUDA device for large graphs.
- `graph.edges_to_csr`, `array.index_sparse` without `data`, `array.csr_transpose` and
  `array.csr_from_triplets` take 0.2 to 0.8 of the time on a CUDA device from half a million entries on,
  and less memory. They make two or three small host readbacks there, so a build of that size can no
  longer be recorded into a graph, and `csr_from_triplets` sums a repeated entry's values in ascending
  order rather than in the triplets'.
- `array.csr_transpose` of an operator built from a mesh's faces takes 0.03 to 0.07 of the time on a
  CUDA device below 250 000 faces.
- `edges.mean_unique_edge_length` and `energies.edge_length_loss` take 0.3 to 0.85 of the time on a CUDA
  device and 0.6 to 0.95 on the CPU, with `ordito.config`'s determinism off, its default: they no
  longer sort the edges.
- `edges.unique_edge_count`, `validation.is_edge_manifold` and `measures.euler_characteristic` take 0.4
  to 0.5 of the time on a CUDA device, and 0.4 of the memory, for meshes of two million faces and more.
- `laplacian.cotmatrix`, `laplacian.laplacian` and the other operators built from a mesh's faces hold
  about half the memory on large meshes (from 250 000 faces on a CUDA device), and take 0.85 to 0.95
  of the time on a CUDA device whose memory pool gives freed memory back between calls, Warp's default.
- `holes.stitch_smooth(method="meshlib")` takes 0.85 of the time on long rims.
- Without `n_vertices`, `adjacency.face_adjacency`, `adjacency.face_adjacency_unshared`,
  `adjacency.sorted_face_edge_keys`, `edges.edges_unique` and `validation.edge_winding_consistent_mask`
  take 0.3 to 0.8 of the time on a CUDA device, and so do `adjacency.face_adjacency_angles`,
  `adjacency.face_adjacency_projections` and `adjacency.face_adjacency_convex` given no adjacency.
  Without the count the first two and the last read one small value back to the host. On the CPU the
  calls that sort a mesh's edges take 0.6 to 0.95 of the time.
- `levelset.function_level_set` takes a thirtieth to a fifth of the time on a CUDA device, and half on
  the CPU: nothing of it runs on the host any more. The mesh is the same, vertex for vertex.
- Fixed the order in which `levelset.function_level_set`, the Booleans and `remesh.simplify` split
  duplicate edges on meshes of up to 3 333 faces: where several met, the result could differ from
  Manifold's by a vertex or two.
- `reconstruction.screened_poisson(method="adaptive")` takes 0.55 to 0.8 of the time on a CUDA device
  at depths 9 and 10, and three quarters of the memory. The surface agrees with the previous one to a
  few ten-thousandths of a cell.
- `polyline.triangulate_polygon` and the triangulation of one polyline or cap take 0.4 to 0.8 of the
  time on a CUDA device for a non-convex loop of 100 to 65 000 points, and a quarter to a half for a
  very long one whose corners are nearly flat.
- Fixed `polyline.triangulate_polygon`, `polyline.polyline_triangulate` and the packed forms leaving
  a few more faces out of a loop that touches or crosses itself than they had to: an ear flat to
  rounding was blocked by points far beyond it on its line. A loop with nearly flat corners may
  come out with other faces than before.
- `linalg.solve_spd_columns` and `linalg.spd_column_solver` with a positive `check_every` take 0.45 to
  0.85 of the time on a CUDA device for a solve of more than about 40 iterations: past the first 16
  the device tests the residual itself. The iterations, the residual and the solution are the same.
- `clustering.kmeans` with e-means or o-means takes 0.3 to 0.9 of the time on a CUDA device for clouds
  of up to about 40 000 points in at most eight dimensions, and such a run repeats bit for bit
  whatever the deterministic setting.
- `validation.is_self_intersecting` and `validation.face_self_intersecting_mask` take a tenth to two
  thirds of the time on a CUDA device, and no table of 32 candidates a face: 15 ms for 28 million
  faces, where they took 139. `validation.is_watertight`, `Trimesh.is_self_intersecting` and
  `repair.fix_self_intersections` gain with them, and build no `wp.Mesh` there. The answers are
  unchanged; a call over a small mesh whose `wp.Mesh` was already built takes up to half longer.
- On a CUDA device, a call that searches a mesh for closest points and is handed no `wp.Mesh` builds
  a lighter tree in its place: `interpolation.transfer_onto_vertices` takes a fifth to 0.85 of the
  time, `proximity.signed_distance_on_mesh` with parity signs 0.6 to 0.95 and
  `proximity.signed_distance_grid`, `levelset.offset_mesh`, `proximity.containing_faces_2d` and
  `registration.icp` up to a quarter less. Of several equally near faces another may be named, and
  distances agree to rounding.
- `points.fit_line` returns the line's direction for points exactly on a line; for most directions
  it returned a zero vector.
- `grouping.unique_1d` returns one zero and one `NaN`, last, for floating-point values that hold
  both signs of zero or several kinds of `NaN`, as `numpy.unique` does; it returned one entry for
  each bit pattern. On `float32` and `float64` values it takes a seventh to nine tenths of the time
  from a million values, on both devices.
- `equality.triangles_allclose` takes a tenth to a half of the time on a CUDA device,
  `equality.points_allclose` an eighth to three fifths and `equality.meshes_allclose` a fifth to six
  tenths; on the CPU a fifth to nine tenths. The answers are unchanged.
- `remesh.intrinsic_delaunay` takes 0.35 to 0.8 of the time on a CUDA device and a twentieth to a
  quarter of it on the CPU, in 0.6 of the device memory, with the same triangulation;
  `laplacian.robust_laplacian` gains with it.
- `equality.faces_equal` takes a fifth to two fifths of the time on a CUDA device and about half on
  the CPU, `equality.partitions_equal` a seventh to a quarter with labels below the item count,
  `equality.rows_equal` 0.3 to 0.8 and `equality.canonical_faces` half to nine tenths;
  `equality.meshes_allclose` compares its faces as `faces_equal` does. The answers are unchanged.
- `edges.edges_unique`, `edges.edges_unique_length` and `adjacency.face_adjacency` with
  `n_vertices` given take 0.4 to 0.85 of the time on a CUDA device at every mesh size, and
  `edges_unique` without it from 170 000 faces, with the same output.
- `adjacency.sorted_face_edge_keys` and `array.csr_from_keys` take about half the time on a CUDA
  device from half a million keys, and read a few flags back to the host there.
- `laplacian.cotmatrix`, `laplacian.laplacian(equal_weight=False)` and
  `laplacian.mesh_operator_pattern` take 0.6 to 0.9 of the time on a CUDA device from 250 000 faces
  and half to nine tenths of it on the CPU from 4 000, with the same matrix.
- `reconstruction.resample_uniform(method="meshlab")` and
  `levelset.offset_mesh(method="meshlab")` take a seventh to four fifths of the time on a CUDA
  device for a mesh of at least two faces a lattice node, with the same mesh out.
- `smoothing.equalize_triangle_areas` takes under half the time on a CUDA device with
  `no_shrinkage` and half to two thirds of it without on a large mesh, and
  `smoothing.relax_keep_volume` about 0.6, with less device memory; positions agree with the
  earlier ones to rounding.
- `proximity.signed_distance_on_mesh(sign_mode="winding")` takes an eighth to nine tenths of the time
  on a CUDA device for up to a quarter million points, with the same signs and the distances to
  rounding: it no longer builds the solid-angle BVH, unless a point's winding number is close to
  the threshold.
- `proximity.winding_number` takes a quarter to six tenths of the time on a CUDA device for a few
  thousand points and meshes of a hundred thousand faces.
- `levelset.offset_mesh(method="meshlib")` takes a thirtieth to two thirds of the time on a CUDA
  device with `sign_mode="winding"`. On meshes of more faces than the lattice has nodes, it,
  `levelset.signed_distance_level_set` and the calls over it (`offset_mesh`,
  `reconstruction.resample_uniform`, `repair.fix_self_intersections(method="voxel")`) build no BVH
  and take a third to nine tenths. The faces are the same and the vertices agree to rounding.
- The same calls no longer slow down on triangle soups and meshes full of holes, whose offset took
  up to a hundred times as long as sampling the whole lattice, and more on the CPU.
- `reconstruction.resample_uniform(method="meshlab")` and `levelset.offset_mesh(method="meshlab")`
  take a quarter to three quarters of the time on a CUDA device, with the same mesh to the bit. They
  copy the mesh's BVH for the call: 112 bytes a face of device memory while it runs.
- `points.estimate_normals`, `point_frames`, `smooth_points_mls`, `fit_plane` and `principal_axes`,
  and `registration.procrustes` and `icp`, no longer give wrong axes for clouds a small fraction of
  a unit across: `estimate_normals` was off by more than ten degrees at nearly every point of a
  cloud a hundredth of a unit across. Every size now gives the same axes. `estimate_normals` takes
  a quarter more time on the CPU for it.
- `points.point_frames` and `smooth_points_mls` take about a fifth of the time on a CUDA device,
  `points.local_triangulation` a third, with a sixth of the device memory for its stars, and
  `curvature.principal_curvatures(method="normal_cycles")` two thirds. Values move within rounding.
- Ball queries over a hash grid take a twentieth to nine tenths of the time on a CUDA device from
  65 536 queries, least where the balls hold the most points, with the same answers:
  `neighbors.query_ball_count`, `query_ball_sum`, `query_ball` and `query_ball_with_offsets`, and
  over them `points.radius_outlier_mask`, `cluster_outlier_mask` and `normal_outlier_mask`,
  `clustering.dbscan`, `curvature.discrete_gaussian_curvature` and
  `interpolation.interpolate_from_points` within a radius.
- `points.plane_outlier_mask` takes a seventh to four fifths of the time on a CUDA device. A point
  at the threshold may be flagged otherwise than before, by rounding.
- `neighbors.query_nearest` takes a seventh to nine tenths of the time on a CUDA device for more than
  a dozen neighbours of tens of thousands of points, least for the most neighbours, with the same
  distances; so do the point-cloud functions over such a table (`points.point_covariances`,
  `points.point_frames`, `points.local_triangulation`, `reconstruction.triangulate_point_cloud`).
- `neighbors.query_nearest` takes a third to nine tenths of the time on a CUDA device for clouds of
  up to a hundred thousand points, for far fewer queries than points, for queries off the cloud and
  for clouds with stray points, with the same distances: such calls build neither a hash grid nor a
  tree.
- `neighbors.query_nearest` no longer misses the last points of a cloud for a query whose farthest
  one is a corner of the cloud's bounding box, by rounding (`backend="bvh"` of a one-point cloud
  missed the point for one query in four).
- `neighbors.query_nearest` with `k=1` finds a point at exactly `max_radius`, as it does for larger
  `k`; `max_radius=0` finds a coincident one.
- `equality.triangles_allclose` takes two thirds of the time on a CUDA device on meshes of tens of
  millions of faces, with the same answers.
- `heat.fast_marching_distance(method="meshlab")` from one source takes two fifths to two thirds of
  the time on a CUDA device on meshes of up to a few thousand vertices, with the same distances.
- `linalg.eigsh` and `spectral.laplacian_eigenpairs` take a fifth to nine tenths of the time on a
  CUDA device from twenty pairs up, most where many pairs of a large mesh are asked for,
  and about a fifth on the CPU. The eigenpairs move within `tol`; a single pair costs a few
  milliseconds more.
- `boolean.split_by_plane` and `boolean.trim_by_plane` take nine tenths of the time on a CUDA
  device on small meshes, with the same answers.
- `smoothing.smooth_region_boundary(method="meshlib")` takes a seventh to two thirds of the time on
  a CUDA device, with the same mesh to the bit.
- `ray.contains_points` and `Trimesh.contains_points` take a third to four fifths of the time on a
  CUDA device from a few hundred points, or one to a hundred faces of a large mesh, with the same
  answers; `proximity.signed_distance_on_mesh(sign_mode="parity")` and the lattice samplers over it
  gain as much on their rays.
- `proximity.closest_point_on_mesh`, `signed_distance_on_mesh` and `normals_at_closest_faces` over a
  given `mesh=` take a seventh to nine tenths of the time on a CUDA device from a few hundred
  points, with the same answers, down to the face named among several equally near. So do
  `signed_distance_grid`, `signed_distance_level_set` and `levelset.offset_mesh` (a fifth to nine
  tenths), `visibility.max_tangent_sphere` and `thickness(method="max_sphere")` (half to three
  quarters), `registration.icp` and `icp_point_to_plane` against a mesh, the mesh metrics and
  `interpolation.transfer_onto_vertices` (half to nine tenths). They copy the mesh's BVH for the
  call: 112 bytes a face of device memory while it runs. `sign_mode="pseudonormal"` distances may
  differ in the last bit.
- `visibility.shape_diameter`, `ambient_occlusion` and `volumetric_obscurance` take a quarter to
  nine tenths of the time on a CUDA device, with the same values. They copy the mesh's BVH into a
  layout of their own for the call: 112 to 131 bytes a face of device memory while it runs. From
  about ten million rays that layout has eight children a node (0.6 to 0.95 of the time besides),
  and a bundle of at most 32 rays takes 0.45 to 0.95 of the time it did.
- `ray.intersects_first`, `intersects_any` and `longest_ray` take a third to two thirds of the time
  on a CUDA device, and `first_hits` and `intersects_location` a third to four fifths from a few
  hundred thousand rays, with the same hits. A ray that meets two faces at one distance, such as
  through an edge, may name the other face from 65 536 rays on.
- `Trimesh.mesh_for_rays` switches to `traced_mesh` about ten times later than before, since the
  default BVH now traces nearly as fast.
- `heat.heat_geodesic`, `extend_scalar`, `transport_tangent_vectors`, `log_map` and
  `heat_signed_distance` take a third to nine tenths of the time on a CUDA device for a mesh's first
  call. The heat diffusions are solved to a tighter tolerance than before; with
  `config.set_deterministic(True)` they repeat bit for bit, and without it to that tolerance.
- `metrics.chamfer_points_to_mesh`, `chamfer_mesh_to_mesh`, `hausdorff_points_to_mesh`,
  `hausdorff_mesh_to_mesh` and the losses over a mesh, without `mesh=`, take a sixth to nine tenths
  of the time on a CUDA device for up to a few tens of thousands of points a side. The values are
  the same to `float32` rounding.
- `proximity.signed_distance_on_mesh` without `mesh=` takes a seventh to three quarters of the time
  on a CUDA device for up to a few thousand points, or one to a hundred faces of a large mesh, and
  `sign_mode="pseudonormal"` for up to a few tens of thousands. The distances are the same to
  `float32` rounding.
- `proximity.closest_point_on_mesh` without `mesh=` takes a seventh to three quarters of the time on
  a CUDA device for up to a few tens of thousands of points, or one to four faces of a large mesh.
  The distances are the same to `float32` rounding; of several faces equally near a point, such as
  those around a vertex, it may now report another than a call with `mesh=` does.
- `remesh.subdivide_smooth` takes a twentieth to half of the time on a CUDA device, with the same
  mesh.
- `holes.fill_smooth(method="meshlib")` and `refill_region(method="meshlib")` take four fifths to
  nine tenths of the time on a CUDA device, with the same mesh.
- `holes.fill_min_weight`, `fill_loops_min_weight`, `fill_smooth` and `refill_region` triangulate
  long rims in two fifths to seven tenths of the time on a CUDA device, with the same faces.
- `repair.fix_self_intersections(method="local")` takes two thirds to nine tenths of the time on a
  CUDA device, with the same mesh.
- `proximity.signed_distance_grid`, `levelset.signed_distance_level_set` and `levelset.offset_mesh`
  sample their lattice in two fifths to nine tenths of the time on a CUDA device, with the same field.
- Closest-point, closest-normal, signed-distance and nearest-neighbour queries take half to nine
  tenths of the time on a CUDA device for a few hundred thousand to two million scattered queries of
  a mesh past eight million faces, with the same answers.
- `proximity.mesh_to_mesh_distance` takes a fiftieth to nine tenths of the time it took on a
  CUDA device, least of it where the meshes overlap or one has a few large triangles, and two
  thirds or so on the CPU, with the same distance and `face_a`.
- `intersection.mesh_with_mesh`, `mesh_collision_pairs` and `collision_masks` look only at the faces
  of each mesh near a face of the other from a million faces in all. Two 14 M-vertex scans that
  barely touch take a hundredth of the time they took on a CUDA device, two that cross a seventh to
  a third, and two that coincide a few hundredths more. The answers are unchanged, though the rows
  may come in another order.
- The Boolean operations and plane cuts take a seventh to three quarters of the time they took on a
  CUDA device for meshes past ten thousand triangles or so, with the same output: the cleanup of
  the result moves only the triangles around the cut to the host.
- `remesh.simplify` takes a sixth to a third of the time it took on a CUDA device for meshes past a
  few tens of thousands of triangles (a seventeenth on a fine sphere), with the same mesh, vertex
  and face order included.
- `reconstruction.screened_poisson(method="dense")` takes a quarter to a half of the time it took on
  a CUDA device and two thirds of the memory, so that `depth=10` fits a 32 GB one. The surface moves
  within the solver's tolerance, a few thousandths of a cell at most, and `full_depth` no longer
  changes what this method computes.
- The `method="meshlib"` options of `holes.fill_smooth`, `refill_region`, `stitch_smooth`,
  `bridge_edges_smooth` and `smoothing.smooth_region_boundary` take a thirteenth to two thirds of
  the time they took. The meshes are unchanged.
- Queries of up to about 50 000 points, rays or boxes on a CUDA device take a fifth to nine tenths
  of the time they took: closest points and signed distances, `thickness` and `max_tangent_sphere`,
  `ray.first_hits`, `intersects_location` and `contains_points`, `query_nearest` and the ball and
  box queries of `neighbors`. The answers are unchanged.
- `visibility.max_tangent_sphere(inwards=False)` takes a fifth of the time on a 14 M-vertex mesh on
  a CUDA device, and a third to a half on the CPU from a few hundred thousand vertices. The answers
  are unchanged.
- `reconstruction.triangulate_point_cloud` on a CUDA device takes half to four fifths of the time it
  took. The triangles are unchanged.
- `neighbors.query_nearest`, and everything built on it, takes about half the time on large clouds
  when `k` is a little past a power of two (9-12, 17-24, 33-48). The answers are unchanged.
- `metrics`' mesh distances (`chamfer_*`, `hausdorff_*`) and `proximity.closest_point_on_mesh` on a
  CUDA device take about a fifth less time from four million query points, when the points are not
  already on the surface. The answers are unchanged.
- `graph.shortest_path_envelope` on a CUDA device relaxes only the parts of a large graph (a
  million nodes and more) that still move: a distance over a 14 M-vertex scan takes an eighth of
  the time. The answer is unchanged.
- `neighbors.geodesic_ball`, `neighbors.GeodesicBallWalk` and `curvature.principal_curvature` on a
  CUDA device walk nearby sources together on meshes past 65 536 vertices: about half the time on
  a 14 M-vertex scan at the default radius. The answers are unchanged.
- `smoothing.relax_approx`, `neighbors.GeodesicBallWalk` and `neighbors.EdgePathBallWalk` answer
  neighbourhoods clipped at their capacity several times faster on a CUDA device: over a 14 M-vertex
  scan, `relax_approx` takes half the time and `method="meshlib"` a quarter. The answers are
  unchanged.
- The edge-path neighbourhoods stop reading once a row is full, and `visibility`'s ray bundles trace in a coherent direction order; both are
  faster on large meshes. `visibility.obscurance` moves by rounding only, and
  `visibility.shape_diameter` where rays tie at its trimming threshold.
- `boolean`'s unions, intersections, differences, their batch forms, `split_by_mesh`,
  `split_by_plane` and `trim_by_plane` take `cleanup="seam"` (default) or `"full"`. `"seam"` cleans
  up around the cut only, which is faster and can leave more triangles; `"full"` runs Manifold
  4.0's cleanup over the whole result and reproduces its output array for array. Both are
  watertight and describe the same solid.
- `boolean`'s `"full"` cleanup and `remesh.simplify` run more of their passes in parallel, with
  unchanged output.
- `reconstruction.ball_pivoting` is about fifty times faster on a 14-million-point scan and five
  times on a 400-thousand-point one. Where scan points coincide, a face may name another copy of the
  point.
- `reconstruction.ball_pivoting` no longer depends on the cloud's unit: it returned fewer faces, or
  none, for point spacings below about `1e-4`. It also stops losing balls over nearly coincident
  points, so dense scans may gain a few faces.
- The API pages link each timed function, method and `Trimesh` member to its benchmarks.

- The Manifold ports follow Manifold 4.0 (was 3.5.5), and the test suite now compares them with
  `manifold3d` 4.0 array for array. Outputs change wherever Manifold's did:
    - `boolean`'s Booleans, batch Booleans, `split_by_mesh` and plane cuts break ties with 4.0's
      single consistent perturbation, size their precision from each solid's own bounding box, and
      clean their results with 4.0's degenerate-triangle removal; the result's faces come in one
      spatially sorted run rather than grouped by operand. An input's degenerate triangles are no
      longer removed on entry (`union_all([mesh])` keeps them, as Manifold does), a plane cut that
      misses the mesh returns it unchanged, and `collapse_collinear` applies to every vertex of
      the result.
    - `polyline.triangulate_polygons` and `triangulate_polygons_from_offsets` clip the shortest
      valid ear first, and with `allow_convex` split a convex polygon by halving its ring, which
      avoids long fans on finely sampled outlines.
    - **Breaking:** `remesh.subdivide_smooth` no longer takes `min_smoothness`. It smooths as
      Manifold's `calculate_normals(min_sharp_angle).smooth_by_normals()` does: one normal per
      group of faces between creases, and near-rectangular triangle pairs smoothed as quads. It
      raises `ValueError` when the refinement would not fit `int32` indices.
    - `remesh.simplify` collapses edges by quadric error, moving vertices, instead of only removing
      vertices that lie in a plane or on a line with their neighbours, so a given `tolerance`
      removes a different set of vertices (an icosphere of 642 vertices keeps all of them at 0.01).
    - **Breaking:** `ray.segment_hits` returns a sixth array, `crossings` (before `offsets`): +1
      where a segment enters the solid, -1 where it leaves. Hits at equal distance are ordered by
      Manifold's internal triangle order.
    - `levelset.function_level_set` numbers its vertices and triangles independently of thread
      scheduling, as Manifold 4.0 does, accepts a box thinner than one `edge_length` along an axis,
      and returns an empty mesh for a flat box or the default (empty) box instead of raising.

## [0.7.1] - 2026-12-21

- Fixed a crash in multi-threaded data pipelines that run ordito on a non-blocking stream, such as
  a torch side stream, while another thread synchronizes the device. Warp frees a pool block on
  the legacy stream, which does not wait for a non-blocking one, so with the pool's release
  threshold at its default of 0 a synchronization in another thread could return a temporary of
  ordito's to the driver while a kernel on the side stream was still using it: an illegal memory
  access, after which the CUDA context was unusable. One case was the fronts arena of a first
  sparse Cholesky factorization. ordito now makes the legacy stream wait for the current
  non-blocking stream before it frees a temporary. Arrays you allocate yourself still need to
  outlive the side-stream work using them; see the
  [streams guide](https://lucagrementieri.github.io/ordito/streams/).

## [0.7.0] - 2026-12-06

- `parametrization.arap_parametrization_components`: the free ARAP chart of every face-connected
  component of a mesh in one call, each component's longest boundary loop on its own circle and
  one set of iterations over the whole mesh, so a mesh of several pieces costs about one
  `arap_parametrization` call rather than one a piece. Returns the charts in one `uv` array and
  each vertex's component; a closed component raises a `ValueError` naming it.
- `parametrization.arap_parametrization(solver="direct")` factors a start it solves on its own
  at once, instead of trying conjugate gradient first; on scanned charts where the iterative
  start fails anyway it saves the wasted rounds. The default `"auto"` is unchanged.
- `arap_parametrization` is faster: its harmonic or Tutte start shares the iterations'
  factorization, and on CUDA its steps skip a refinement that changed nothing (about a third less
  time on charts of 60 000 to 120 000 vertices).
- `holes.refill_region` and `remesh.subdivide_region_to_size` are faster on large meshes: on a
  mesh of 2^18 faces or more, when the region and the faces around it are at most half the mesh,
  the Delaunay flips run on that patch alone instead of scanning every edge of the mesh each round
  (refilling a small patch of a 28 M-face scan takes about half the time it did in 0.6.0). In
  rare cases the flips settle on a slightly different triangulation of the patch than before;
  the result is still deterministic.
- `repair.collapse_small_triangles` and the stitching and filling functions of `ordito.holes`
  with `method="meshlib"` are faster, the latter where many new faces meet at one vertex.
- `holes.join_closest_components` treats two pieces that share only a vertex as connected and
  leaves them as they are. It used to bridge them, and when the closest pair of boundary vertices
  were the two ends of an edge the patch repeated an existing face reversed, leaving an edge with
  three faces.
- `linalg.solve_spd_columns` and `linalg.spd_column_solver` raise a `ValueError` for a
  right-hand side that is not `(n_rhs, n)` for the matrix, or a solution of another shape. A
  transposed `(n, 1)` buffer used to be accepted and written past its end, corrupting other
  arrays.
- Tested and locked against `warp-lang` 1.20; 1.19 is still supported.

## [0.6.0] - 2026-12-02

- `ordito.clustering`, one module for clustering. `kmeans` partitions points of any dimension by
  e-means (the default; Bessa et al. 2026), o-means (e-means with a two-level search, for
  thousands of clusters) or Lloyd's iteration, from random points, k-means++ seeds or given
  centroids; `kmeans_plusplus` draws the k-means++ seeds and `nearest_centroid` labels points by
  given centroids. Every function takes the same points: a `wp.vec3` cloud or `(n, d)` `float32`
  / `float64` rows. **Moved:** `points.cluster_labels` (DBSCAN) is `clustering.dbscan`,
  now in any dimension, and `spectral.spectral_clustering` is `clustering.spectral_clustering`,
  which takes one row a vertex: pass `eigenvectors.transpose()` for the same labels as before, or
  a `spectral_embedding`.
- `interpolation.average_onto_faces` and `average_onto_vertices` average `wp.vec2`, `wp.vec3`
  and `wp.vec4` fields as well as `wp.float32`, so vertex colours become face colours and back
  (trimesh's `vertex_to_face_color` / `face_to_vertex_color`, without the truncation to bytes).
  Under the deterministic setting each component of each vertex is an exact group sum of its own,
  identical run to run and on the CPU and CUDA devices. Another dtype raises a `TypeError`.
- Colours, UVs and textures on `Trimesh`, as in trimesh. A `"color"` vertex or face attribute
  (`wp.vec4`, RGBA in `[0, 1]`) reads as `vertex_colors` / `face_colors`, a `"uv"` vertex
  attribute (`wp.vec2`) as `uv`; both now blend through every edit like any float attribute. The
  new `texture.Material` (an RGBA image and a base-colour factor) is held as `Trimesh.material`,
  set with `with_material` and carried by every method returning a mesh; `+` keeps a material
  both operands share and warns and drops it otherwise. `Trimesh.to_color` and
  `texture.material_colors` read a material at UVs (bilinear, tiling, times the factor).
- `ordito.io` reads and writes through trimesh instead of meshio: the `io` extra installs
  `trimesh` and `Pillow`. The new `io.load_trimesh` returns a `Trimesh` with the file's colours,
  UVs and texture (OBJ materials, glTF base colours, several materials packed into one image),
  and `io.save_mesh` writes one, warning about any visual the format cannot hold. Breaking:
  `load_mesh_data` splits a UV seam's vertices and returns per-vertex `uv` instead of
  `corner_uv`, returns `colors` as `wp.vec4` always and face colours as `face_colors`, and no
  longer returns file normals (`vertex_normals`, `face_normals`), which trimesh does not keep;
  polygons are triangulated rather than skipped. VTK, Gmsh and the other volume formats are read
  only when `meshio` is installed as well.
- Python 3.15 is a supported version. Before it publishes, the release pipeline now installs the
  built wheel on every supported Python, 3.11 to 3.15, and runs it there.
- `reconstruction.delaunay_triangulation` triangulates repeated points. A copy of the
  lexicographically first point returned no faces, and a third copy of any point lost every point
  after it; coincident points now triangulate once, through their first copy.
- `array.block_diag` stacks a zero-row operator, which raised a `TypeError`.
- `boolean.union_all` given an empty mesh beside one clear of the origin returns Manifold's face
  order; the empty mesh's box was the origin point, where Manifold's holds nothing.
- `linalg.solve_spd_columns` and `linalg.spd_column_solver` reject a `float32` operator under any
  preconditioner but `"diag"` with a `ValueError` before solving. `"adaptive"` raised only once its
  Jacobi probe had stalled and overwritten `solution`, and `"auto"` failed with a `RuntimeError`.
- `sample.sample_surface_blue_noise` and `sample.sample_surface_poisson_disk` document the
  `ValueError` a zero-area mesh raises, which now says the mesh has zero surface area rather than
  naming a face weight the call never passed.
- `linalg.solve_spd` and `linalg.jacobi_preconditioner` are annotated to take an operator of any
  square block type, as they did and documented.

## [0.5.2] - 2026-11-23

- ordito can now run in one thread while PyTorch runs on its default stream in another. A graph
  recording used to break both: PyTorch raised `CUDA error: operation would make the legacy stream
  depend on a capturing blocking stream` and ordito `Warp CUDA error 901: operation failed due to
  a previous error during capture`. The recordings now happen on a private non-blocking stream.
  `linalg.solve_spd` when it does not batch, and `smoothing.filter_laplacian`'s implicit solve
  when its fixed-point step does not apply, still need the side stream described in
  [Sharing the GPU](https://lucagrementieri.github.io/ordito/streams/).
- That page now states that ordito must not be called from two threads at once, why, and the lock
  that makes a threaded process safe.

## [0.5.1] - 2026-11-23

### Added

- Documentation: a [Sharing the GPU](https://lucagrementieri.github.io/ordito/streams/) page,
  which states the stream ordito runs on, how to keep it in order with PyTorch, what to do when
  PyTorch runs in another thread, and how the two memory pools share the device.

### Fixed

- Every function that records a CUDA graph (solvers, smoothing, remeshing, hole filling, heat
  geodesics, `arap_parametrization` and more) now runs when Warp's current stream is CUDA's legacy
  default stream, as it is under `wp.ScopedStream(wp.stream_from_torch())` while PyTorch runs on
  its default stream. They raised `RuntimeError: Warp error: unknown stream` there.

## [0.5.0] - 2026-11-23

### Added

- `ordito.boolean`, exact Booleans of closed, consistently wound meshes on the GPU: `union`,
  `intersection` and `difference` of two solids, `union_all`, `intersection_all` and
  `difference_all` of many, `split_by_mesh` (both pieces of a solid cut by another), and
  `split_by_plane` / `trim_by_plane` (capped cuts by a plane). A port of the Manifold library's
  Boolean, the engine behind `trimesh.boolean` and `manifold3d`: exact `float32` predicates with
  one symbolic perturbation for touching and coplanar inputs, so every result is closed and
  manifold, and the same mesh Manifold returns, vertex and triangle order included.
  `collapse_collinear=False` keeps the crossing vertices an exact-arithmetic Boolean (libigl's,
  PyMeshLab's) keeps along straight creases. Each input is cleaned as Manifold cleans a mesh it
  builds a solid from (triangles naming a vertex twice dropped, pinched vertices split, edges
  shorter than the precision collapsed, degenerate triangles swapped, unused vertices dropped),
  so a raw scan gives Manifold's answer too; a clean mesh is left as it is.
- `levelset.function_level_set`: the closed solid where a `@wp.func` of position is positive,
  meshed from a body-centred cubic lattice with no grid to allocate (Manifold's `level_set`).
- `remesh.subdivide_smooth`: refinement onto a smooth surface through the vertices that keeps
  edges sharper than `min_sharp_angle` as creases and coplanar regions flat, by a count, an edge
  length or a tolerance (Manifold's `smooth_out` and `refine*`). `remesh.simplify`: the vertices
  that do not shape a closed mesh (inside flat regions, along straight edges) removed within a
  tolerance (Manifold's `simplify`).
- `polyline.triangulate_polygons` and `triangulate_polygons_from_offsets`: triangles of a planar
  region given as outer loops and holes, every triangle indexing the input points, robust to
  touching loops (Manifold's triangulator: the same triangles in the same order).
- `ray.segment_hits`: every crossing of each segment with a closed mesh, in order along it,
  decided by the Booleans' exact predicates, so a segment through an edge or a vertex crosses
  once there (Manifold's `ray_cast`, for many segments at once).
- Point-cloud preprocessing in `ordito.points`, each matching its Open3D, PCL or pytorch3d
  counterpart: `orient_normals` (minimum-spanning-tree propagation),
  `smooth_normals`, `smooth_points` (Laplacian or Taubin over a fixed neighbour table),
  `smooth_points_mls`, `smooth_points_bilateral`, `cluster_labels` (DBSCAN, Open3D's labels),
  `point_boundary_mask`, `point_visible_mask` (hidden point removal on the exact hull),
  `point_covariances` and `point_frames` (principal frames and spreads).
- `points.local_triangulation`: each point's star in the Delaunay triangulation of its neighbours
  in its tangent plane, as one triangle buffer (`potpourri3d.PointCloudLocalTriangulation`); it
  takes `frames=` to build the stars in given tangent frames.
- `heat.PointCloudHeatSolver`: the heat method on a bare point cloud (geometry-central's
  point-cloud solver): `distance`, `signed_distance` to curves through the cloud,
  `extend_scalar`, `transport_tangent_vectors` and `log_map`, on the tufted cover of the local
  triangulations, its factorizations kept for every later call.
- Documentation: a [Solids and Booleans](https://lucagrementieri.github.io/ordito/examples/solids/)
  gallery page, point-cloud and point-cloud-geodesic examples, a manifold3d migration guide, and
  the new modules and functions on the benchmark pages.

### Changed

- `remesh.flip_to_delaunay` flips on the local Delaunay test of a surface (the two angles
  opposite an edge sum to at most pi) instead of comparing circumcircles. Planar results are
  unchanged; on a curved mesh every edge a flip can reach now ends locally Delaunay, as
  `igl.is_intrinsic_delaunay` reads it, and the pass settles in fewer rounds. Edges whose flip
  would duplicate an existing edge (around a valence-3 vertex) are still left as they are.

### Fixed

- `equality.meshes_allclose` and `points_allclose` compare inputs that hold one place twice (an
  unwelded seam, a triangle soup, duplicate points): they returned `False` even for identical
  arrays, since every copy matched the same copy of the other side.

## [0.4.0] - 2026-11-20

### Added

- `parametrization.slim_parametrization`: a whole unwrap to the least symmetric Dirichlet
  distortion in one call, from a start it builds (`"free"`, `"harmonic"`, `"tutte"` or
  `"lscm"`); any topology from the free start, closed meshes included. `parametrization.slim`
  refines a chart you already have (scalable locally injective maps, as `igl::slim`): a face the
  start has the right way round never folds.
- `parametrization.low_distortion_parametrization`: a pin-free ARAP chart in the mesh's units for
  any topology (handles, several boundary loops, several components), and
  `parametrization.arap_parametrization`, ARAP iterated to convergence from a harmonic, Tutte or
  LSCM start on any connected surface with a boundary.
- `Trimesh` carries named per-vertex and per-face attributes (`vertex_attributes=`,
  `face_attributes=`, `with_attributes`); `Trimesh.with_edit` carries them through any edit called
  with `return_provenance=True`, and `submesh`, `split`, `+` and the transforms keep them.
  `Trimesh` prints a summary of its sizes, device, attributes and cached values.
- `Trimesh.with_vertices(refit=True)` refits the existing BVH for moved vertices instead of
  building a new one.
- `mask=` / `weights=` on `smoothing.filter_laplacian`, `filter_humphrey`, `filter_taubin`,
  `filter_neighborhood_average` and `filter_scalar_laplacian`: smooth only a region, or blend
  per vertex; a vertex of weight 0 stays in place.
- `texture.rasterize_face_indices`: the face covering every pixel of a window of UV space (a
  visibility buffer), with an optional per-face priority for overlaps.
- `ray.first_hits`: every ray's first hit densely (location, distance, face, barycentrics),
  optionally cast both ways.
- `proximity.signed_distance_on_mesh(sign_mode="pseudonormal")`: signs by the angle-weighted
  pseudonormal, as libigl's `PSEUDONORMAL`, so an open surface gets a meaningful sign; and
  `proximity.closest_point_on_mesh(return_barycentric=True)`.
- `registration.procrustes_from_offsets`: many weighted similarity fits over packed point sets in
  one launch, with optional Huber reweighting rounds.
- `registration.icp_point_to_plane(max_distance_factor=)`: rejects correspondences beyond a
  multiple of each round's median distance.
- `neighbors.query_ball_sum`: a per-query sum over each ball's neighbours (a value, or the
  neighbours' offsets along a direction), storing no pair list.
- `sample.sample_surface_in_ball`: uniform, Poisson-disk or blue-noise samples of the part of a
  surface inside a ball, with no submesh.
- `selection.vertex_hop_distance`: breadth-first hop counts from a vertex mask.
- `polyline.polyline_resample(interpolation="catmull_rom")` (the centripetal curve) and
  `polyline.polyline_upsample_count`.
- `nonnegative_weights=` on `laplacian.cotmatrix_entries`, `laplacian.cotmatrix` and
  `parametrization.harmonic`: clamps obtuse angles' cotangent weights at zero.
- `cholesky.factorization_nbytes`: the peak memory a factorization would take, from the analysis
  alone; `linalg.OperatorFactorization.exceeds_budget` and `iterate_rejected`.
- `cholesky.SparseCholesky.solve(refine=False)`: one triangular solve with no refinement rounds,
  for a caller that iterates to its own fixpoint.

### Changed

- **Breaking:** the boolean `region` argument of `smoothing.relax_keep_volume`, `relax_approx`
  and `equalize_triangle_areas` is renamed `mask` (same position; a keyword call must be renamed).
- A settled heat diffusion too large to factor within the memory budget is now solved band by
  band outward from its source, every entry to its own precision, instead of returning a
  far field that failed its accuracy check: `heat.heat_geodesic` and `log_map` are accurate on
  very large meshes, and the 0.3.0 warning for that case is gone.
- `parametrization.arap` charts move by rounding (within `3e-7`); it now shares the new charts'
  ARAP pieces.
- Faster sparse Cholesky solves on the CPU device (the whole triangular solve in one launch), and
  so the heat, parametrization and hole-fill calls built on them.

### Fixed

- `polyline.polyline_upsample` no longer overflows `int32` on a very fine step (the CPU returned
  a two-point answer, CUDA a shape error); a non-positive or non-finite `step_size` raises.
- `reduce.quantile` and `median` (and every sort of float keys) rank NaN above `+inf` on CUDA as
  on the CPU, where CUDA ranked it below `-inf`.

## [0.3.1] - 2026-11-17

### Fixed

- `reconstruction.screened_poisson` (`method="octree"`, and `method="adaptive"` with a band) no
  longer fails with CUDA error 700 on Blackwell GPUs of compute capability 12.0 (RTX 50 series,
  RTX PRO 6000) under Warp's CUDA 12 build (`warp-lang` `+cu12`), whose compiler mis-builds the
  iso-value sum for that architecture. Other GPUs, and Warp's CUDA 13 build, were not affected.
- `sparse_cholesky` (and the dense hole-fill solve) no longer fails to build its kernels when a
  CUDA 12 and a CUDA 13 build of Warp share one kernel cache: it clears the stale linked objects
  and rebuilds once, with a warning.
- Three kernels read a value before setting it (an unrolled loop index, a module constant):
  release builds happened to give the right answer, debug builds (`wp.config.mode = "debug"`)
  did not — `screened_poisson(method="octree")` read out of bounds there, and the sparse Cholesky
  panel updates and exact group sums read garbage bounds. Results of release builds are unchanged.
- The `warp-lang` requirement is now `>=1.19`. 0.3.0 declared `>=1.18` but uses Warp 1.19
  features and does not build on 1.18; this corrects the metadata rather than dropping a
  supported version.

## [0.3.0] - 2026-11-16

### Added

- `interpolation.Provenance`: where each output vertex and face of a topology edit came from, so
  vertex and face attributes (UVs, colours, labels, per-corner values) carry through it.
  `return_provenance=True` returns one from every function that rebuilds connectivity — the
  subdivisions, decimations, `isotropic_remesh` and the region refiners, `split_edges`, the
  `selection.submesh_*` family, `delete_region_keep_boundary`, the face-dropping and
  vertex-merging repairs, `make_solid`, `fix_degeneracies`, `fix_self_intersections`, the hole
  fills, extensions, bridges, stitches and joins, `seams.cut_along_edges`, `bounds.crop_mesh`,
  `combine.split`, and the `intersection` splits, slices and clips. Edits chain with
  `Provenance.then`; `vertex_values` / `face_values` carry an attribute through. Built from
  `Provenance.from_rows`, `from_edge_points`, `from_clusters` and `identity`, over the new
  `interpolation.transfer_through_index`, `operator_from_index`, `operator_representatives` and
  `compose_operators`.
- `interpolation.interpolate_barycentric`, and `sample.sample_surface(return_barycentric=True)`
  to read a vertex field at the sampled points.
- `repair.split_vertices_by_corner_values`: unweld vertices whose corners carry different values
  (UV seams); `repair.remove_duplicated_vertices(vertex_values=)` welds only vertices whose values
  also agree.
- `io.load_mesh_data` reads OBJ files itself and returns per-corner UVs (`corner_uv`); PLY
  texture-coordinate face lists are read too.
- `precompile`: `python -m ordito.precompile` (or `od.precompile.precompile`) builds every kernel
  ordito launches into Warp's kernel cache ahead of time, for any CUDA architecture without a GPU
  (`--arch`) and for the CPU, so a first call compiles nothing.
- `levelset.marching_cubes(method="openvdb")`: OpenVDB's `volumeToMesh` at adaptivity 0 (dual
  marching cubes), equal to MeshLib's `gridToMesh` vertex for vertex and face for face.
- `levelset.offset_mesh(method=)`: `"meshlab"` is MeshLab's offset; `"meshlib"` the exact signed
  distance on OpenVDB's lattice, extracted as above.
- `levelset.signed_distance_level_set` takes `wp.vec3d` bounds for a `float64` lattice, and
  classic `marching_cubes` a `float64` field: `resample_uniform(method="igl")` now matches
  `igl.offset_surface` to ~2e-7.
- `method="meshlib"` on `holes.fill_smooth`, `refill_region`, `stitch_smooth`,
  `bridge_edges_smooth` and `smoothing.smooth_region_boundary`: MeshLib's `fillHoleNicely`,
  `patchMesh`, `stitchHolesNicely`, `makeSmoothBridge` and `smoothRegionBoundary`.
- `heat.heat_geodesic(method="potpourri3d")`: geometry-central's heat method with its intrinsic
  tufted cover; `geodesic_walk.geodesic_path(method="potpourri3d")`: geometry-central's edge-flip
  geodesics (the default stays `"heat"`).
- Method aliases named for the library a default already reproduces:
  `filter_laplacian(method="trimesh")`, `filter_humphrey(method="trimesh")`,
  `icp(method="trimesh" | "open3d" | "pytorch3d")`, `marching_cubes(method="igl" | "pyvista")` and
  `principal_curvature(method="igl")`.
- `voxels.space_filling_codes` / `cells_from_space_filling_codes` (Hilbert and Morton codes of
  integer cells) and `points.space_filling_order`.
- `reduce.scatter_min` / `scatter_max` / `scatter_mean` and `segment_min` / `segment_max` /
  `segment_mean`.
- `neighbors.mutual_nearest`: reciprocal nearest-neighbour pairs between two clouds.
- `equality.triangles_allclose`: two meshes' triangles equal up to face order and rotation, with
  no vertex matching.
- `laplacian.cotmatrix_entries_and_pattern`; `array.gather(out=)`;
  `halfedge.halfedge_twins(defect_counts=)`; `graph.shortest_path_envelope(order=)`;
  `linalg.OperatorFactorization.refused`.

### Changed

- **Breaking:** the `vertices` module is now `normals` (`vertex_normals`, `mean_vertex_normals`,
  `weighted_vertex_normals`), and `vertex_defects` moved to `curvature`.
- **Breaking:** `return_index`, `return_operator`, `return_inverse` and `split_edges(index=)` are
  replaced by `return_provenance` (on `quadric_decimate`, `subdivide_to_size`, `subdivide_loop`,
  `split_edges`, `submesh_from_face_indices` / `_mask` and `remove_unreferenced_vertices`).
- **Breaking:** `halfedge.key_ordered_halfedges` and the `key_order` keyword of
  `boundary.oriented_boundary_edges` are removed. Boundary, oriented-boundary, region-boundary
  and crease edge rows come out in halfedge order, `resolve_duplicated_faces(method="cancel")`
  keeps faces in input order, and `cluster_decimate` numbers cells by arrival (by first
  occurrence under the deterministic setting). These outputs are sets: compare them through
  `ordito.equality`.
- Vertex normals (and everything built on them) repeat bit for bit on CUDA under the deterministic
  setting.
- The texture rasterizer gives the same images on CPU and CUDA.
- `smoothing.filter_normals(method="meshlib")` (the Mumford-Shah denoiser) follows MeshLib 3.2;
  `heat.fast_marching_distance(method="meshlib")` follows MeshLib 3.2's surface-distance front;
  `registration.procrustes` weights its cross-covariance as trimesh 5.2.1 does;
  `creation.parametric_surface("klein")` is the closed Klein bottle, as pyvista 0.49 builds it.
- A settled heat diffusion that fails its accuracy check and cannot be factored within the memory
  budget now warns that its far field is unreliable, instead of returning silently.
- Faster across the library — host overhead, launch counts, hub vertices of very high valence,
  tree searches on scrambled point orders, and the CPU device — and tested on `warp-lang` 1.19.

### Fixed

- `heat` `method="meshlab"` / `"igl"`: the default diffusion time is floored on large meshes, where
  the far-field distance stopped growing.
- `smoothing.smooth_region_fixed_rim` no longer collapses a free component that touches no fixed
  vertex.
- `intersection.clip_mesh_with_field(cap=True)`: sections passing a point twice, and faces the
  cut collapses, are capped correctly.
- Closest points on slivers (`icp(method="pyvista")`, the `float64` level-set band,
  `max_tangent_sphere`) no longer jump to a face's first corner.
- `linalg` multigrid no longer crashes on a fragmented free set, and carries the near-nullspace
  through its levels (fewer CG iterations on deep hierarchies).
- `energies.hessian_energy` on fans of more than 21 faces, and `smoothing.smooth_region` past the
  `int32` range, no longer write out of bounds.
- `remesh.refine_region_to_density` is reproducible on CUDA under the deterministic setting.
- `boundary.boundary_loops(pinches="gap")` keeps dead-end walks in their fan.

## [0.2.0] - 2026-11-03

### Added

- `heat.fast_marching_distance`: geodesic distance by a front marched across the faces, as
  MeshLib's `computeSurfaceDistances` computes it with no cap on re-opened vertices, solved in
  parallel rounds. `method="meshlab"` is MeshLab's geodesic front instead (vcg's face unfolding,
  in `float64`), equal to `compute_scalar_by_geodesic_distance_from_given_point_per_vertex` from one
  source.
- `curvature.vertex_curvatures`: pointwise mean and Gaussian curvature (Meyer et al.), as MeshLab's
  `compute_scalar_by_discrete_curvature_per_vertex` forms them.
- `curvature.principal_curvature(method="pyvista")`: VTK's 1-ring extreme curvatures, equal to
  `pyvista.PolyData.curvature("maximum")` / `("minimum")`.
- `curvature.principal_curvature(method="meyer")`: the principal pair implied by Meyer et al.'s
  pointwise mean and Gaussian curvature.
- `smoothing.filter_windowed_sinc`: the windowed-sinc low-pass filter of Taubin, Zhang and Golub,
  equal to `pyvista.PolyData.smooth_taubin` (VTK's `vtkWindowedSincPolyDataFilter`).
- `repair.resolve_duplicated_faces(method=)`: `"igl"` drops a group no cancellation resolves, as
  libigl does; `"open3d"` and `"meshlab"` keep the first face of each duplicate group, as
  `remove_duplicated_triangles` and `meshing_remove_duplicate_faces` do. The default still raises.
- `reconstruction.resample_uniform(method="igl")`: `igl.offset_surface`'s lattice.
- `reconstruction.resample_uniform(method="meshlab")`: MeshLab's uniform resampling, equal to
  `generate_resampled_uniform_mesh` mesh for mesh on an ordinary mesh: its lattice, its
  point-face distance and sign rule, and Lewiner's topologically controlled marching cubes
  (MC33). Where faces wound against each other coincide (duplicated or seamed faces), a few
  vertices around the affected lattice nodes can differ.
- `levelset.marching_cubes(method="lewiner")`: Lewiner et al.'s topologically controlled marching
  cubes (MC33), its ambiguous faces and cell interiors resolved by the field, on a `float32` or
  `float64` lattice.
- `array.bit_ranks`: the running set-bit count of a `uint32` bitmask's words, the rank table of
  a flag stored as one bit (`out=` writes it into a caller's buffer).
- `texture.rasterize_attribute` / `rasterize_discrete_attribute(subpixel_bits=)`: snap vertices
  to a sub-pixel grid as a GPU rasterizer does; `8` reproduces OpenGL.

### Changed

- `smoothing.filter_two_step(method="meshlab")` runs in `float64`, MeshLab's precision.
- `halfedge.key_ordered_halfedges` takes its flags as a bitmask and the bitmask's word ranks
  (`words, word_ranks`, from `array.bit_ranks`), a bit a halfedge and each class row padded to
  whole words, in place of an `int32` inclusive scan: a 32nd of the memory.
- `reconstruction.screened_poisson(method="octree")` runs to depth 10, matching open3d's
  reconstruction there, and is faster and leaner at every depth: its sweeps visit only bricks
  holding an active node, its index tables are rank-packed bitsets, and it shares its solve buffers
  with the dense and adaptive methods.
- Lower peak memory across `reconstruction`, `voxels`, `levelset`, `visibility`, `intersection`,
  `linalg` and `smoothing`; `triangulate_point_cloud` and `ball_pivoting` size their buffers for
  what a run holds.
- `energies.hessian_energy` / `curved_hessian_energy` build their sparsity pattern first, with far
  lower peak memory.
- On the CPU device, iterative loops (CG, Poisson V-cycle, fan flood, ear clipping and others) run
  as one launch, with identical results.

### Fixed

- `energies.hessian_energy` / `curved_hessian_energy` refuse a triplet count that overflows `int32`
  instead of faulting on very large meshes.
- `reconstruction.ball_pivoting` seeding reads only the failures of earlier waves.
- `sample.sample_surface_poisson_disk` is reproducible under the deterministic setting.
- The lazy submodule import no longer keeps the calling frame's arrays alive.
- `heat`: the vector heat solvers and `heat_signed_distance(method="potpourri3d")` lengthen their
  default time on fine meshes.
- `cholesky`: a solve into a caller's buffer no longer replays a stale recording.

## [0.1.0] - 2026-10-27

The first public release.

### Added

- GPU geometry processing on NVIDIA Warp: 52 public modules covering mesh creation, topology and
  validation, measures and curvature, repair, remeshing and smoothing, spatial queries and
  distances, point clouds and reconstruction, registration, Laplacians and sparse solvers
  (CG, multigrid, Cholesky), parametrization, geodesics and heat methods, and polylines.
- An optional `Trimesh` object API with cached derived quantities, over the same functions.
- Opt-in bit-reproducible results on CUDA (`ordito.config.set_deterministic`).
- Inline type information (`py.typed`).

### Notes

- Requires Python 3.11+ and `warp-lang` 1.18+; the only other runtime dependency is `numpy`.
  Mesh I/O needs the optional `io` extra (meshio).
- Runs on CUDA when available and on Warp's CPU backend otherwise; see
  [Platform support](https://lucagrementieri.github.io/ordito/getting-started/#platform-support).

[Unreleased]: https://github.com/lucagrementieri/ordito/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/lucagrementieri/ordito/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/lucagrementieri/ordito/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/lucagrementieri/ordito/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/lucagrementieri/ordito/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/lucagrementieri/ordito/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/lucagrementieri/ordito/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/lucagrementieri/ordito/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/lucagrementieri/ordito/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/lucagrementieri/ordito/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/lucagrementieri/ordito/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/lucagrementieri/ordito/releases/tag/v0.1.0
