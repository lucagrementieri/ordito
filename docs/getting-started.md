---
head_title: "Getting started: GPU mesh processing in Python"
description: >-
  Install ordito with pip or uv and run a first GPU mesh pipeline in Python: repair a broken scan, close its hole and remesh it, on CUDA or CPU.
---

# Getting started

## Install

=== "pip"

    ```bash
    pip install ordito
    ```

=== "uv"

    ```bash
    uv add ordito
    ```

Requires Python ≥ 3.11 and `warp-lang` ≥ 1.19. A CUDA-capable GPU is recommended but not required —
every function also runs on Warp's CPU backend, with the same code. Warp's PyPI wheels are
built with CUDA 13, so the GPU path needs an NVIDIA R580-series or newer driver and a Turing
(`sm_75`) or newer GPU; Warp publishes CUDA 12 wheels (`+cu12`) on its GitHub releases for older
drivers. Mesh file I/O, with colours, UVs and textures, via
[trimesh](https://github.com/mikedh/trimesh) is an optional extra: `pip install "ordito[io]"`.

### Platform support

ordito ships as a pure-Python `py3-none-any` wheel; everything platform-specific lives in
`warp-lang`, which brings its own compiled backend. What differs between the rows below is how
much of it is *verified*, not how much of it is meant to work.

| Platform | Status |
|---|---|
| **Linux + CUDA** | The developed and measured target. Every performance figure in these docs is this configuration, and the full test suite plus the twelve-library comparison suite run here on every release. |
| **Linux, CPU only** | Fully supported and correctness-tested on every change, via Warp's CPU backend. Not performance-tuned: the CPU backend runs a launch grid far less parallel than a GPU does, and tuning decisions in ordito are made on the CUDA measurement. |
| **macOS (Apple Silicon)** | Tested by hand on macOS 26 (arm64), CPU backend only: there is no CUDA, and Metal is not a Warp backend. The full development environment installs, the type and lint gates pass, and the test suite passes except for a handful of comparison tests that crash inside pymeshlab's macOS build. Not part of CI and not performance-tuned. |
| **Windows** | Untested. `warp-lang` supports it, ordito is not checked against it. |

The untested row is a statement about coverage, not a warning — if ordito works or fails for
you on Windows, a short [issue](https://github.com/lucagrementieri/ordito/issues) saying so is
what would move it up the table.

### The first call compiles

Warp compiles each kernel module to native code the first time a function needs it on a device,
and caches the result on disk (`~/.cache/warp` by default; `wp.config.kernel_cache_dir` moves it).
Right after installing or upgrading, the first call of a function takes about a second for each
kernel module it touches; every later call, in this process or any later one, loads the cached
binary. When you time something, time the second call.

In a service, a container or CI, build the whole cache ahead of time instead: see
[Precompiling for deployment](#precompiling-for-deployment).

### Precompiling for deployment

`python -m ordito.precompile` compiles every kernel ordito launches into a cache directory, with
no workload and no GPU needed on the build machine, so the processes that use it compile nothing:

```bash
python -m ordito.precompile --arch 86,89 --cache-dir /opt/warp-cache
```

`--arch` takes the compute capabilities of the GPUs that will run the image (`86` for `sm_86`;
omitted, those of the build machine's GPUs). The CPU device is built too, since a GPU process
also loads a few CPU modules; those objects serve only the build machine's CPU type, so build on
the CPU type that will run the image, or pass `--no-cpu` when none will. `--jobs` sets the number of
worker processes. The processes that use the cache set `WARP_CACHE_PATH=/opt/warp-cache`. The
cache holds what the installed Warp and ordito compile, so rebuild it when either is upgraded. See
[`ordito.precompile`][ordito.precompile] for what it covers.

### Keeping freed memory between calls

By default Warp hands the GPU memory it has freed back to the driver at every synchronization, so
each call on a large mesh maps its working memory afresh. If your program is not short of GPU
memory, tell Warp's pool to keep it, once, before the first call:

```python
import warp as wp

if wp.is_cuda_available():
    wp.set_mempool_release_threshold("cuda:0", 0.5)  # keep up to half of the device's memory
```

From about 100 000 faces upwards many calls then take between half and three quarters of the time,
and the results are the same. The memory kept is not available to other processes, or to PyTorch in
the same one: see [Two memory pools](streams.md#two-memory-pools).

## The five-minute mental model

ordito has no scene graph, no viewer, and no mandatory mesh object. A mesh is two
[`warp.array`](https://nvidia.github.io/warp/modules/runtime.html#arrays) buffers — vertex
positions and a flat triangle index buffer — and every function is a plain call that takes
arrays and returns arrays:

```python
import ordito as od

vertices, faces = od.creation.icosphere(subdivisions=4)
# vertices: wp.array[wp.vec3], shape (2562,)
# faces:    wp.array[wp.int32], shape (15360,) -- flat (3 * n_faces,), not (n_faces, 3)
```

That flat, `(3 * n_faces,)` face layout (rather than `(n_faces, 3)`) is the one convention that
differs from most mesh libraries you may already know, and it's worth internalizing early —
[Concepts](concepts.md) explains why, and [Migrating from another library](migrating-from/index.md)
maps the functions you already reach for onto their ordito equivalents.

An optional [`Trimesh`][ordito.mesh.Trimesh] class wraps that same pair of arrays and caches
derived quantities (normals, adjacency, boundary loops, manifoldness predicates) the first time
each is asked for:

```python
mesh = od.Trimesh(vertices, faces)
print(f"{mesh.area:.4f}")  # 12.5514
print(mesh.is_watertight)  # True
print(mesh.euler_characteristic)  # 2
```

Nothing about the free functions requires it — reach for `Trimesh` when an object is more
convenient than threading `(vertices, faces)` through every call, and drop back to arrays when a
pipeline benefits from staying explicit about what's being computed.

## A first pipeline

A realistic input is rarely as clean as a freshly generated icosphere. The snippet below builds a
stand-in for one — punches a hole in the sphere, then bolts on a small piece of unrelated
debris — and runs it through the same repair-then-remesh pipeline you'd point at a raw scan:

```python
import numpy as np
import warp as wp

import ordito as od

vertices, faces = od.creation.icosphere(subdivisions=3)

# Punch a hole (drop faces whose centroid sits in a small polar cap)...
centroids = od.triangles.face_centroids(vertices, faces).numpy()
keep_mask = wp.array(centroids[:, 2] < 0.9, dtype=wp.bool, device=vertices.device)
holed_vertices, holed_faces = od.selection.submesh_from_face_mask(vertices, faces, keep_mask)

# ...and glue on an unrelated speck of debris, the way a scanner might pick up a stray fragment.
debris_vertices, debris_faces = od.creation.tetrahedron(device=vertices.device)
debris_vertices = wp.array(
    debris_vertices.numpy() * 0.05 + np.array([3.0, 0.0, 0.0], dtype=np.float32),
    dtype=wp.vec3,
    device=vertices.device,
)
broken_vertices, broken_faces = od.combine.concatenate(
    [(holed_vertices, holed_faces), (debris_vertices, debris_faces)]
)
print(od.validation.is_watertight(broken_vertices, broken_faces))  # False

# One call: drop small components, close the hole, and clean up what's left.
repaired_vertices, repaired_faces = od.repair.make_solid(
    broken_vertices, broken_faces, keep_largest=True
)
print(od.validation.is_watertight(repaired_vertices, repaired_faces))  # True

# Feature-preserving isotropic remeshing (split / collapse / flip / smooth / reproject).
remeshed_vertices, remeshed_faces = od.remesh.isotropic_remesh(
    repaired_vertices, repaired_faces, target_length=0.2
)
```

Every intermediate value here is a `wp.array` on whatever device the input arrived on (CUDA if
one is present) — nothing crossed back to the host between `submesh_from_face_mask`,
`concatenate`, `make_solid`, and `isotropic_remesh`. That's the "device follows the data" design
principle in practice; see [Concepts](concepts.md) for the rest of it.

## Getting data in and out

ordito computes on Warp arrays, and everything else in Python speaks NumPy, files or PyTorch
tensors. The conversions happen at the edges of a pipeline, once each way.

**From NumPy, or any library that hands you NumPy arrays** (trimesh, Open3D, libigl, PyVista):
[`io.mesh_from_numpy`][ordito.io.mesh_from_numpy] accepts `(n_vertices, 3)` positions and
`(n_faces, 3)` faces of any dtype and returns a [`Trimesh`][ordito.mesh.Trimesh]. Going back,
`.numpy()` copies an array to the host, and `reshape(-1, 3)` restores the row layout of faces:

```python
import numpy as np
import trimesh

import ordito as od

mesh_tm = trimesh.creation.icosphere(subdivisions=2)
mesh = od.io.mesh_from_numpy(mesh_tm.vertices, mesh_tm.faces)
print(mesh.n_vertices, mesh.n_faces)  # 162 320

faces_rows = mesh.faces.numpy().reshape(-1, 3)  # (n_faces, 3), as trimesh stores them
print(np.array_equal(faces_rows, mesh_tm.faces))  # True
```

**From a file**: install the I/O extra (`pip install "ordito[io]"`) and call
[`io.load_trimesh`][ordito.io.load_trimesh], which reads any format
[trimesh](https://github.com/mikedh/trimesh) does (OBJ with its materials, PLY, glTF / GLB, STL,
OFF, ...) into a [`Trimesh`][ordito.mesh.Trimesh] with the file's vertex or face colours, UVs and
texture. [`io.save_mesh`][ordito.io.save_mesh] writes one back, with the visuals the format
holds:

```python
import pathlib
import tempfile

import warp as wp

import ordito as od

vertices, faces = od.creation.torus(major_radius=1.0, minor_radius=0.3)
gold = wp.full(vertices.size, wp.vec4(1.0, 0.8, 0.2, 1.0), dtype=wp.vec4, device=vertices.device)
mesh = od.Trimesh(vertices, faces, vertex_attributes={"color": gold})
with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder) / "torus.ply"
    od.io.save_mesh(mesh, path)
    loaded = od.io.load_trimesh(path)
print(loaded.n_faces == mesh.n_faces, loaded.vertex_colors is not None)  # True True
```

**From and to PyTorch**, without a copy: `wp.from_torch` wraps a tensor's memory as a Warp array,
and `wp.to_torch` does the reverse. The two views share storage, so a training loop can call
ordito on its tensors directly:

```python
import torch
import warp as wp

import ordito as od

points_torch = torch.rand(1_000, 3, device=str(wp.get_device()))
points = wp.from_torch(points_torch, dtype=wp.vec3)  # no copy: shape (1_000,) of vec3
lower, upper = od.bounds.aabb(points)
print(all(0.0 <= value <= 1.0 for value in (*lower, *upper)))  # True
```

## Where to next

- **[Concepts](concepts.md)** — the five ideas worth understanding before writing anything
  nontrivial: arrays in/arrays out, the device follows the data, host syncs are budgeted, solids
  are checked and decided exactly, and everything is measured rather than assumed.
- **[Examples](examples/index.md)** — a gallery of runnable examples with the images they
  produce: cleaning a scan, point clouds to watertight surfaces, geodesic distance fields,
  aligning two scans, and many more.
- **[Migrating from another library](migrating-from/index.md)** — already know trimesh, libigl,
  Open3D, MeshLab, potpourri3d, manifold3d, or PyTorch3D? Start here for a function-by-function
  map.
- **[API Reference](reference.md)** — a task index and a map of every module; each module page
  documents every function with a runnable example.
