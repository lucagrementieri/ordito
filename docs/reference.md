---
head_title: "API reference: every function by task and module"
description: >-
  ordito's Python API reference: find a GPU mesh-processing function by task or by module, with array shapes, return values and a runnable example for each.
---

# API reference

Every function is reached as `od.<module>.<function>` after `import ordito as od`. Each module
loads on first use, so `import ordito` stays cheap however many modules exist. The pages below are
generated from the docstrings. Each opens with a table of the module's functions; each function
then lists its parameters (array shapes first), what it returns, what it raises, related functions,
and an example. The examples run in the test suite on both CPU and CUDA, and every value they
print is checked, so the output shown is the output you will get.

Three conventions hold across the whole reference (see [Concepts](concepts.md) for the reasons):

- A mesh is two arrays: `vertices`, a `wp.array[wp.vec3]` of shape `(n_vertices,)`, and `faces`, a
  **flat** `wp.array[wp.int32]` of shape `(3 * n_faces,)`. A per-face result has shape
  `(n_faces,)`, and a per-vertex result has shape `(n_vertices,)`.
- Outputs live on the device of the inputs. Pass inputs that are all on the same device; mixing
  devices raises `RuntimeError`.
- A variable-length result per item (one boundary loop, one neighbour list) comes back packed as
  `(values, offsets)`, where item `i` is `values[offsets[i]:offsets[i + 1]]`. A plain-list
  variant exists alongside where it is convenient (`boundary_loops` next to
  `boundary_loops_with_offsets`).

## Find a function by task

| I want to... | Use |
|---|---|
| **Create and load** | |
| make a primitive (box, sphere, cylinder, torus...) | [`creation`][ordito.creation]: [`box`][ordito.creation.box], [`icosphere`][ordito.creation.icosphere], [`uv_sphere`][ordito.creation.uv_sphere], [`cylinder`][ordito.creation.cylinder], [`torus`][ordito.creation.torus], [`grid`][ordito.creation.grid] |
| revolve, extrude or sweep a profile | [`revolve`][ordito.creation.revolve], [`extrude_polygon`][ordito.creation.extrude_polygon], [`sweep_polygon`][ordito.creation.sweep_polygon] |
| load a mesh file (OBJ, PLY, glTF, STL, ...) with its colours, UVs and texture | [`io.load_trimesh`][ordito.io.load_trimesh], [`io.load_mesh_data`][ordito.io.load_mesh_data], [`io.load_mesh`][ordito.io.load_mesh] (needs `ordito[io]`) |
| write a mesh file with its colours, UVs and texture | [`io.save_mesh`][ordito.io.save_mesh] (needs `ordito[io]`) |
| work with an object that caches derived quantities | [`Trimesh`][ordito.mesh.Trimesh] |
| **Inspect** | |
| face normals, areas, angles, centroids | [`triangles.face_normals_and_areas`][ordito.triangles.face_normals_and_areas], [`face_angles`][ordito.triangles.face_angles], [`face_centroids`][ordito.triangles.face_centroids] |
| vertex normals | [`normals.vertex_normals`][ordito.normals.vertex_normals] |
| volume, centre of mass, inertia, Euler characteristic | [`measures`][ordito.measures]: [`volume`][ordito.measures.volume], [`moments`][ordito.measures.moments], [`euler_characteristic`][ordito.measures.euler_characteristic] |
| is it watertight / manifold / orientable / self-intersecting? | [`validation`][ordito.validation]: [`is_watertight`][ordito.validation.is_watertight], [`is_edge_manifold`][ordito.validation.is_edge_manifold], [`is_orientable`][ordito.validation.is_orientable], [`is_self_intersecting`][ordito.validation.is_self_intersecting] |
| are two meshes the same up to vertex and face numbering? | [`comparison.meshes_allclose`][ordito.equality.meshes_allclose], [`triangles_allclose`][ordito.equality.triangles_allclose], [`faces_equal`][ordito.equality.faces_equal] |
| unique edges and their lengths | [`edges.edges_unique`][ordito.edges.edges_unique], [`edges_unique_length`][ordito.edges.edges_unique_length] |
| boundary edges and hole rims | [`boundary.boundary_edges`][ordito.boundary.boundary_edges], [`boundary_loops`][ordito.boundary.boundary_loops] |
| neighbouring faces and connected components | [`adjacency.face_adjacency`][ordito.adjacency.face_adjacency], [`face_connected_component_labels`][ordito.adjacency.face_connected_component_labels], [`combine.split`][ordito.combine.split] |
| curvature | [`curvature`][ordito.curvature]: [`vertex_defects`][ordito.curvature.vertex_defects], [`discrete_gaussian_curvature`][ordito.curvature.discrete_gaussian_curvature], [`discrete_mean_curvature`][ordito.curvature.discrete_mean_curvature], [`principal_curvature`][ordito.curvature.principal_curvature], [`mls_principal_curvature`][ordito.curvature.mls_principal_curvature] |
| bounding boxes | [`bounds.aabb`][ordito.bounds.aabb], [`bounds.oriented_bounding_box`][ordito.bounds.oriented_bounding_box] |
| triangle quality | [`triangles.face_quality`][ordito.triangles.face_quality] |
| **Repair** | |
| make a broken mesh a closed solid in one call | [`repair.make_solid`][ordito.repair.make_solid] |
| merge duplicate vertices, drop degenerate or unused elements | [`repair.remove_duplicated_vertices`][ordito.repair.remove_duplicated_vertices], [`remove_degenerate_faces`][ordito.repair.remove_degenerate_faces], [`remove_unreferenced_vertices`][ordito.repair.remove_unreferenced_vertices] |
| fix needle and cap triangles within a deviation bound | [`repair.fix_degeneracies`][ordito.repair.fix_degeneracies], [`collapse_small_triangles`][ordito.repair.collapse_small_triangles] |
| fix the winding, or point normals outward | [`repair.make_winding_consistent`][ordito.repair.make_winding_consistent], [`make_normals_outward`][ordito.repair.make_normals_outward] |
| remove small floating pieces | [`repair.remove_small_components`][ordito.repair.remove_small_components] |
| fill holes | [`holes`][ordito.holes]: [`fill_small`][ordito.holes.fill_small], [`fill_min_weight`][ordito.holes.fill_min_weight], [`fill_smooth`][ordito.holes.fill_smooth] |
| remove self-intersections | [`repair.fix_self_intersections`][ordito.repair.fix_self_intersections] |
| **Edit** | |
| move, rotate, scale, mirror | [`transform`][ordito.transform]: [`transform_mesh`][ordito.transform.transform_mesh], [`rotation_matrix`][ordito.transform.rotation_matrix] |
| combine meshes, or split into parts | [`combine.concatenate`][ordito.combine.concatenate], [`combine.split`][ordito.combine.split] |
| union, intersection or difference of two solids | [`boolean`][ordito.boolean]: [`union`][ordito.boolean.union], [`intersection`][ordito.boolean.intersection], [`difference`][ordito.boolean.difference] |
| the same for many solids at once | [`union_all`][ordito.boolean.union_all], [`intersection_all`][ordito.boolean.intersection_all], [`difference_all`][ordito.boolean.difference_all] |
| cut a solid by another solid or a plane, capped | [`split_by_mesh`][ordito.boolean.split_by_mesh], [`split_by_plane`][ordito.boolean.split_by_plane], [`trim_by_plane`][ordito.boolean.trim_by_plane] |
| triangulate a planar region with holes | [`polyline.triangulate_polygons`][ordito.polyline.triangulate_polygons], [`triangulate_polygons_from_offsets`][ordito.polyline.triangulate_polygons_from_offsets] |
| keep a subset of faces | [`selection.submesh_from_face_mask`][ordito.selection.submesh_from_face_mask] |
| grow a selection, or measure hops from it | [`selection.expand_vertex_mask`][ordito.selection.expand_vertex_mask], [`vertex_hop_distance`][ordito.selection.vertex_hop_distance] |
| carry colours, UVs, labels or any per-vertex or per-face field through an edit | ``return_provenance=True`` and [`interpolation.Provenance`][ordito.interpolation.Provenance] |
| turn per-corner values (a UV atlas, hard normals) into per-vertex ones, or weld them back | [`repair.split_vertices_by_corner_values`][ordito.repair.split_vertices_by_corner_values], [`remove_duplicated_vertices`][ordito.repair.remove_duplicated_vertices] with ``vertex_values`` |
| read a per-vertex field at surface samples or query hits | [`interpolation.interpolate_barycentric`][ordito.interpolation.interpolate_barycentric], [`sample.sample_surface`][ordito.sample.sample_surface] with ``return_barycentric=True`` |
| remesh to uniform edge lengths | [`remesh.isotropic_remesh`][ordito.remesh.isotropic_remesh] |
| simplify (decimate) | [`remesh.quadric_decimate`][ordito.remesh.quadric_decimate], [`cluster_decimate`][ordito.remesh.cluster_decimate] |
| drop a closed mesh's redundant vertices within a tolerance | [`remesh.simplify`][ordito.remesh.simplify] |
| subdivide | [`remesh.subdivide`][ordito.remesh.subdivide], [`subdivide_loop`][ordito.remesh.subdivide_loop], [`subdivide_to_size`][ordito.remesh.subdivide_to_size] |
| refine a solid onto a smooth surface through its vertices, keeping creases | [`remesh.subdivide_smooth`][ordito.remesh.subdivide_smooth] |
| smooth | [`smoothing`][ordito.smoothing]: [`filter_taubin`][ordito.smoothing.filter_taubin], [`filter_laplacian`][ordito.smoothing.filter_laplacian], [`filter_implicit_fairing`][ordito.smoothing.filter_implicit_fairing] |
| offset or thicken a surface | [`levelset.offset_mesh`][ordito.levelset.offset_mesh], [`levelset.thicken_mesh`][ordito.levelset.thicken_mesh] |
| cut with a plane | [`intersection.slice_mesh_with_plane`][ordito.intersection.slice_mesh_with_plane], [`split_mesh_with_plane`][ordito.intersection.split_mesh_with_plane], [`mesh_with_plane`][ordito.intersection.mesh_with_plane] |
| extract an isosurface | [`levelset.marching_cubes`][ordito.levelset.marching_cubes], [`intersection.marching_triangles`][ordito.intersection.marching_triangles] |
| a solid from a signed distance function | [`levelset.function_level_set`][ordito.levelset.function_level_set] |
| **Query** | |
| closest point on a surface, signed distance | [`proximity.closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh], [`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh], [`winding_number`][ordito.proximity.winding_number] |
| cast rays | [`ray.intersects_first`][ordito.ray.intersects_first], [`intersects_location`][ordito.ray.intersects_location], [`first_hits`][ordito.ray.first_hits] |
| every crossing of segments with a closed surface, exact at edges and vertices | [`ray.segment_hits`][ordito.ray.segment_hits] |
| test which points are inside | [`ray.contains_points`][ordito.ray.contains_points] |
| nearest neighbours, radius search | [`neighbors.query_nearest`][ordito.neighbors.query_nearest], [`query_ball`][ordito.neighbors.query_ball] |
| sum or average a value over each point's neighbourhood without listing the neighbours | [`neighbors.query_ball_sum`][ordito.neighbors.query_ball_sum] |
| one-to-one matches between two clouds (mutual nearest neighbours) | [`neighbors.mutual_nearest`][ordito.neighbors.mutual_nearest] |
| Chamfer and Hausdorff distances | [`metrics`][ordito.metrics]: [`chamfer_mesh_to_mesh`][ordito.metrics.chamfer_mesh_to_mesh], [`hausdorff_mesh_to_mesh`][ordito.metrics.hausdorff_mesh_to_mesh] |
| intersection curve of two meshes, colliding faces | [`intersection.mesh_with_mesh`][ordito.intersection.mesh_with_mesh], [`collision_masks`][ordito.intersection.collision_masks] |
| **Point clouds** | |
| sample points on a surface | [`sample.sample_surface`][ordito.sample.sample_surface], [`sample_surface_poisson_disk`][ordito.sample.sample_surface_poisson_disk] |
| sample the surface inside a ball | [`sample.sample_surface_in_ball`][ordito.sample.sample_surface_in_ball] |
| estimate normals | [`points.estimate_normals`][ordito.points.estimate_normals] |
| orient or smooth normals | [`points.orient_normals`][ordito.points.orient_normals] (spanning-tree propagation), [`smooth_normals`][ordito.points.smooth_normals] |
| smooth a point cloud | [`points.smooth_points`][ordito.points.smooth_points] (Laplacian or Taubin), [`smooth_points_mls`][ordito.points.smooth_points_mls] (moving least squares), [`smooth_points_bilateral`][ordito.points.smooth_points_bilateral] |
| per-point covariances and frames | [`points.point_covariances`][ordito.points.point_covariances], [`point_frames`][ordito.points.point_frames] |
| cluster a point cloud by density | [`clustering.dbscan`][ordito.clustering.dbscan] (DBSCAN, Euclidean clusters) |
| k-means of points in any dimension | [`clustering.kmeans`][ordito.clustering.kmeans] (e-means, o-means for thousands of clusters, Lloyd's iteration), from [`kmeans_plusplus`][ordito.clustering.kmeans_plusplus] seeds or random points; label new points: [`nearest_centroid`][ordito.clustering.nearest_centroid] |
| boundary points of a cloud | [`points.point_boundary_mask`][ordito.points.point_boundary_mask] |
| geodesic and signed distance, transport and log map on a cloud | [`heat.PointCloudHeatSolver`][ordito.heat.PointCloudHeatSolver] (heat method on the local triangulations' tufted cover), [`points.local_triangulation`][ordito.points.local_triangulation] |
| points visible from a viewpoint | [`points.point_visible_mask`][ordito.points.point_visible_mask] (hidden point removal) |
| down-sample | [`voxels.voxel_down_sample`][ordito.voxels.voxel_down_sample], [`points.farthest_point_sample`][ordito.points.farthest_point_sample] |
| order points or cells along a Hilbert or Morton curve | [`points.space_filling_order`][ordito.points.space_filling_order], [`voxels.space_filling_codes`][ordito.voxels.space_filling_codes] |
| remove outliers | [`points.statistical_outlier_mask`][ordito.points.statistical_outlier_mask], [`radius_outlier_mask`][ordito.points.radius_outlier_mask], [`cluster_outlier_mask`][ordito.points.cluster_outlier_mask], [`plane_outlier_mask`][ordito.points.plane_outlier_mask], [`normal_outlier_mask`][ordito.points.normal_outlier_mask] |
| convex hull ([example](examples/points.md#pc8)) | [`points.convex_hull`][ordito.points.convex_hull] (exact), [`convex_superset_mask`][ordito.points.convex_superset_mask] (prefilter) |
| reconstruct a surface | [`reconstruction.screened_poisson`][ordito.reconstruction.screened_poisson], [`ball_pivoting`][ordito.reconstruction.ball_pivoting] |
| align two scans | [`registration.icp`][ordito.registration.icp], [`icp_point_to_plane`][ordito.registration.icp_point_to_plane], [`procrustes`][ordito.registration.procrustes] |
| fit many sets of corresponding points at once, robust to outliers | [`registration.procrustes_from_offsets`][ordito.registration.procrustes_from_offsets] |
| voxelize | [`voxels.voxelize_mesh`][ordito.voxels.voxelize_mesh], [`voxelize_points`][ordito.voxels.voxelize_points] |
| **Differential geometry** | |
| cotangent Laplacian and mass matrix | [`laplacian.cotmatrix`][ordito.laplacian.cotmatrix], [`laplacian.mass_matrix`][ordito.laplacian.mass_matrix] |
| solve a constrained quadratic (harmonic, biharmonic fields) | [`linalg.min_quad_with_fixed`][ordito.linalg.min_quad_with_fixed] |
| eigenvalues and eigenvectors of the Laplacian (the mesh spectrum) | [`spectral.laplacian_eigenpairs`][ordito.spectral.laplacian_eigenpairs]; any symmetric operator: [`linalg.eigsh`][ordito.linalg.eigsh] |
| intrinsic per-vertex descriptors for shape matching | [`spectral.heat_kernel_signature`][ordito.spectral.heat_kernel_signature], [`wave_kernel_signature`][ordito.spectral.wave_kernel_signature] |
| embed vertices in spectral space, or segment a mesh into parts | [`spectral.spectral_embedding`][ordito.spectral.spectral_embedding], [`clustering.spectral_clustering`][ordito.clustering.spectral_clustering] |
| geodesic distance | [`heat.heat_geodesic`][ordito.heat.heat_geodesic] (approximate, fast), [`heat.fast_marching_distance`][ordito.heat.fast_marching_distance] (first-order front, no solve), [`geodesic_walk.geodesic_path`][ordito.geodesic_walk.geodesic_path] |
| flatten to the plane (UV parametrization) | [`parametrization`][ordito.parametrization]: [`harmonic`][ordito.parametrization.harmonic], [`lscm`][ordito.parametrization.lscm], [`arap`][ordito.parametrization.arap], [`slim`][ordito.parametrization.slim] (least symmetric Dirichlet distortion from a start, fold-free), [`low_distortion_parametrization`][ordito.parametrization.low_distortion_parametrization] (free boundary, no pins, any topology), [`arap_parametrization`][ordito.parametrization.arap_parametrization] (the same from a classic map, any surface with a boundary), [`arap_parametrization_components`][ordito.parametrization.arap_parametrization_components] (every component of a mesh in one call), [`slim_parametrization`][ordito.parametrization.slim_parametrization] (the whole unwrap to the least symmetric Dirichlet distortion, from the free chart or a classic map; fold-free on a disk) |
| bake or sample textures | [`texture`][ordito.texture] |
| turn face colours into vertex colours, or back | [`interpolation.average_onto_vertices`][ordito.interpolation.average_onto_vertices], [`interpolation.average_onto_faces`][ordito.interpolation.average_onto_faces] |
| colour a mesh from its texture | [`Trimesh.to_color`][ordito.mesh.Trimesh.to_color], [`texture.material_colors`][ordito.texture.material_colors] |
| which face covers each pixel of a UV window (visibility buffer) | [`texture.rasterize_face_indices`][ordito.texture.rasterize_face_indices] |
| **Arrays** | |
| NumPy-like `unique`, `sort`, `isin`, `searchsorted`-style helpers | [`grouping`][ordito.grouping], [`array`][ordito.array] |
| reductions (`min`, `max`, `sum`, `mean`) without a host round trip | [`reduce`][ordito.reduce] |
| per-group sums (`bincount` with weights, `add.reduceat`), reproducible under the deterministic setting | [`reduce.scatter_sum`][ordito.reduce.scatter_sum], [`reduce.segment_sum`][ordito.reduce.segment_sum] |
| per-group means, minima and maxima (`minimum.at`, `maximum.reduceat`) | [`reduce.scatter_mean`][ordito.reduce.scatter_mean], [`scatter_min`][ordito.reduce.scatter_min], [`scatter_max`][ordito.reduce.scatter_max], [`segment_mean`][ordito.reduce.segment_mean], [`segment_min`][ordito.reduce.segment_min], [`segment_max`][ordito.reduce.segment_max] |
| **Deploy** | |
| compile every kernel ahead of time for a container image or CI (no GPU needed) | [`precompile`][ordito.precompile]: `python -m ordito.precompile --arch 86,89`, [`precompile.precompile`][ordito.precompile.precompile] |

## Modules

### Primitives & creation

| Module | Contents |
|---|---|
| [creation](api/ordito/creation.md) | Parametric mesh generators: boxes, Platonic solids, surfaces of revolution and extrusions. |

### Mesh structure & topology

| Module | Contents |
|---|---|
| [mesh](api/ordito/mesh.md) | The optional [`Trimesh`][ordito.mesh.Trimesh] container, which caches derived quantities. |
| [normals](api/ordito/normals.md) | Vertex normals under three weighting rules, and the accumulators beneath them. |
| [edges](api/ordito/edges.md) | Triangle edges: the directed corner edges, the deduplicated undirected set, and their lengths. |
| [triangles](api/ordito/triangles.md) | Quantities carried by one triangle at a time: its normal, area, angles, shape and barycentre. |
| [halfedge](api/ordito/halfedge.md) | Implicit halfedge connectivity: edge twins and counter-clockwise vertex one-rings. |
| [adjacency](api/ordito/adjacency.md) | Which faces share an edge, what each adjacent pair looks like, connected components. |
| [boundary](api/ordito/boundary.md) | Boundary edges, vertices and loops. |
| [selection](api/ordito/selection.md) | Face-subset extraction and vertex-selection morphology. |
| [validation](api/ordito/validation.md) | Validity predicates (manifold, watertight, orientable, self-intersecting) and their per-element masks. |
| [equality](api/ordito/equality.md) | Equality of meshes up to the numbering of their vertices and faces. |
| [homology](api/ordito/homology.md) | Homology generators: the loops that make a surface's topology. |
| [tangent_space](api/ordito/tangent_space.md) | Per-vertex and per-face tangent frames, and the angles that transport vectors between them. |

### Measures & shape descriptors

| Module | Contents |
|---|---|
| [measures](api/ordito/measures.md) | What the whole mesh adds up to: enclosed volume, moments, Euler characteristic. |
| [curvature](api/ordito/curvature.md) | Discrete curvature: principal directions and magnitudes, Gaussian and mean. |
| [bounds](api/ordito/bounds.md) | Bounding boxes: building them, and selecting or cropping with them. |
| [visibility](api/ordito/visibility.md) | Ambient occlusion, shape diameter and thickness: how far the surface is from a point. |
| [spectral](api/ordito/spectral.md) | The Laplacian's eigenpairs, and the heat and wave kernel signatures and spectral embeddings built on them. |

### Mesh editing & repair

| Module | Contents |
|---|---|
| [transform](api/ordito/transform.md) | Affine transforms: build a `4x4` matrix, apply it, classify what it preserves. |
| [repair](api/ordito/repair.md) | Removing what should not be in a mesh: duplicates, bad triangles, inconsistent winding. |
| [holes](api/ordito/holes.md) | Closing boundary holes, and stitching two open meshes along a rim. |
| [combine](api/ordito/combine.md) | Assembling meshes from parts and splitting them back apart. |
| [boolean](api/ordito/boolean.md) | Union, intersection and difference of closed meshes as solids, singly or in batches, and cuts by a mesh or a plane. |
| [remesh](api/ordito/remesh.md) | Changing a mesh's triangulation: subdividing, decimating, and improving triangle shapes. |
| [smoothing](api/ordito/smoothing.md) | Laplacian smoothing filters, for vertex positions and for per-vertex scalar fields. |
| [seams](api/ordito/seams.md) | Feature and UV-seam edges, and the topological cut along them. |
| [levelset](api/ordito/levelset.md) | Surfaces from scalar fields: marching cubes, offsets and thickening. |

### Spatial queries

| Module | Contents |
|---|---|
| [proximity](api/ordito/proximity.md) | Where a point stands relative to a mesh: closest point, signed distance, winding number. |
| [ray](api/ordito/ray.md) | Ray casting and point-in-mesh tests. |
| [neighbors](api/ordito/neighbors.md) | Point-set acceleration structures (BVH, hash grid), k-nearest and radius queries. |
| [intersection](api/ordito/intersection.md) | Where a mesh meets a plane, another mesh, or an isovalue. |
| [metrics](api/ordito/metrics.md) | Chamfer and Hausdorff distances between point clouds and meshes. |

### Point clouds, voxels & reconstruction

| Module | Contents |
|---|---|
| [points](api/ordito/points.md) | Point-cloud geometry: plane and line fits, covariance, normals and their orientation, local triangulations, smoothing, outliers, down-sampling, convex hull, visibility. |
| [clustering](api/ordito/clustering.md) | Clustering: k-means in any dimension (e-means, o-means, Lloyd's iteration) and its k-means++ seeding, spectral clustering of a mesh, DBSCAN. |
| [sample](api/ordito/sample.md) | New points on a mesh surface, inside its volume, or over a sphere. |
| [voxels](api/ordito/voxels.md) | Sparse voxel grids: voxelize, test membership, morphology, booleans, and mesh the result. |
| [reconstruction](api/ordito/reconstruction.md) | Surfaces from points: Delaunay, screened Poisson, ball pivoting, uniform resampling. |
| [registration](api/ordito/registration.md) | Point-cloud registration: Procrustes analysis and ICP. |

### Operators & solvers

| Module | Contents |
|---|---|
| [laplacian](api/ordito/laplacian.md) | Discrete Laplacians, gradients and mass matrices, with intrinsic repairs for bad meshes. |
| [energies](api/ordito/energies.md) | Mesh energies: the scalar regularization losses, and the operators the solvers minimize. |
| [linalg](api/ordito/linalg.md) | Sparse solvers: constrained quadratic minimization, conjugate gradients, preconditioners, the symmetric eigensolver. |
| [cholesky](api/ordito/cholesky.md) | Sparse Cholesky factorization of symmetric positive-definite operators, on the device. |
| [interpolation](api/ordito/interpolation.md) | Moving a field between faces, vertices and edges, across a topology edit, or from scattered points. |
| [parametrization](api/ordito/parametrization.md) | Flattening a mesh into the plane: harmonic, Tutte, ARAP, SLIM and LSCM. |

### Geodesics & heat-method solvers

| Module | Contents |
|---|---|
| [geodesic_walk](api/ordito/geodesic_walk.md) | Straightest geodesics, shortest paths and loop shortening across the surface. |
| [heat](api/ordito/heat.md) | Heat-method distances, signed distances, vector transport and log maps, on meshes and point clouds. |

### Curves

| Module | Contents |
|---|---|
| [polyline](api/ordito/polyline.md) | Open and closed 3D polylines: length, resampling, simplification, triangulation. |

### Attributes & I/O

| Module | Contents |
|---|---|
| [texture](api/ordito/texture.md) | Bake per-vertex attributes into UV-space textures and sample them back; materials. |
| [io](api/ordito/io.md) | Mesh file reading and writing, with colours, UVs and textures, through the optional `trimesh` dependency. |

### Arrays & infrastructure

| Module | Contents |
|---|---|
| [array](api/ordito/array.md) | NumPy-style structural and elementwise operations on Warp arrays, and sparse assembly. |
| [reduce](api/ordito/reduce.md) | Global reductions on Warp arrays: min, max, sum, mean, any, all, median, and per-group sums. |
| [grouping](api/ordito/grouping.md) | Grouping and deduplication of values and rows. |
| [graph](api/ordito/graph.md) | Graph algorithms on sparse adjacency matrices and edge lists. |
| [typing](api/ordito/typing.md) | Array type aliases and runtime rank checks. |
| [constants](api/ordito/constants.md) | Shared numeric tolerances and sentinel values. |
| [config](api/ordito/config.md) | Runtime settings: whether float reductions and scans repeat bit for bit on CUDA (`od.set_deterministic`, `with od.deterministic(False):`); see [Reproducible results](reproducibility.md). |
| [precompile](api/ordito/precompile.md) | Ahead-of-time kernel builds: fill Warp's kernel cache for given GPU architectures and the CPU without running a workload (`python -m ordito.precompile`), for container images and CI. |
