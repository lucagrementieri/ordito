---
head_title: "Benchmarks: GPU vs trimesh, libigl, Open3D, MeshLab"
description: >-
  How fast is ordito? GPU timings against trimesh, libigl, Open3D, MeshLab, PyVista, MeshLib, potpourri3d, manifold3d and PyTorch3D on real 3D scans up to 28 M triangles.
---

# Benchmarks

ordito runs on the GPU, and the libraries most mesh-processing code reaches for do not. This page
compares the two on the same inputs: ordito on CUDA against twelve reference libraries — trimesh,
libigl, Open3D, SciPy, NumPy, potpourri3d (geometry-central), MeshLab (through PyMeshLab), PyVista
(VTK), MeshLib, PyMeshFix, manifold3d (Manifold) and PyTorch3D, the one other library with GPU
kernels.

Every comparison times the same quantity on both sides, and the correctness suite checks that the
two answers agree. A time is the median of repeated calls from Python, including the wait for the
GPU to finish, so it is what a caller measures. The inputs are real 3D scans from the Stanford
repository (from 16 thousand to 28 million triangles) and synthetic meshes that each stress one
cost driver: many components, long boundaries, needle triangles, high valence.

<!-- bench:provenance -->
*Measured on GPU: NVIDIA GeForce RTX 5090 · CPU: Intel Xeon w7-2495X*
<!-- /bench:provenance -->

## Summary

How long each library takes relative to ordito, over every function both implement: ordito is 1x,
and a library at 30x takes thirty times as long. Each function counts once: its ratio is first
averaged over the inputs it was measured on, then the functions are averaged. Both averages are
geometric means, the usual way to combine ratios: a 10x win and a 10x loss cancel out.

<!-- bench:summary -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="282" viewBox="0 0 640 282" role="img" aria-label="Time of each library relative to ordito"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="264"/><text class="bench-tick" x="196.0" y="277" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="264"/><text class="bench-tick" x="274.0" y="277" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="264"/><text class="bench-tick" x="352.0" y="277" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="264"/><text class="bench-tick" x="430.0" y="277" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="264"/><text class="bench-tick" x="508.0" y="277" text-anchor="middle">1000x</text><g><title>ordito (CUDA): the reference, 1x</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x</text></g><g><title>manifold3d: 5.5x ordito&#x27;s time, geometric mean over 24 functions; slower than ordito in 20</title><rect class="bench-reference" x="196" y="29.0" width="135.7" height="10"/><text class="bench-label" x="166" y="38.0" text-anchor="end">manifold3d</text><text class="bench-value" x="336.7" y="38.0">5.5x  (24)</text></g><g><title>MeshLib: 6.5x ordito&#x27;s time, geometric mean over 147 functions; slower than ordito in 116</title><rect class="bench-reference" x="196" y="49.0" width="141.6" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="47.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="58.0" text-anchor="end">MeshLib</text><text class="bench-value" x="342.6" y="58.0">6.5x  (147)</text></g><g><title>PyTorch3D (CUDA): 11x ordito&#x27;s time, geometric mean over 42 functions; slower than ordito in 41</title><rect class="bench-reference" x="196" y="69.0" width="159.2" height="10"/><image class="bench-logo bench-logo-pytorch3d" href="../assets/logos/pytorch3d.png" x="173.0" y="65.0" width="15.9" height="18.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">PyTorch3D (CUDA)</text><text class="bench-value" x="360.2" y="78.0">11x  (42)</text></g><g><title>NumPy: 15x ordito&#x27;s time, geometric mean over 43 functions; slower than ordito in 39</title><rect class="bench-reference" x="196" y="89.0" width="170.1" height="10"/><image class="bench-logo bench-logo-numpy" href="../assets/logos/numpy.png" x="172.6" y="85.0" width="16.9" height="18.0"/><text class="bench-label" x="166" y="98.0" text-anchor="end">NumPy</text><text class="bench-value" x="371.1" y="98.0">15x  (43)</text></g><g><title>Open3D: 33x ordito&#x27;s time, geometric mean over 98 functions; slower than ordito in 93</title><rect class="bench-reference" x="196" y="109.0" width="196.6" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="106.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="118.0" text-anchor="end">Open3D</text><text class="bench-value" x="397.6" y="118.0">33x  (98)</text></g><g><title>SciPy: 53x ordito&#x27;s time, geometric mean over 30 functions; slower than ordito in 30</title><rect class="bench-reference" x="196" y="129.0" width="212.7" height="10"/><image class="bench-logo bench-logo-scipy" href="../assets/logos/scipy.png" x="172.0" y="125.4" width="18.0" height="17.1"/><text class="bench-label" x="166" y="138.0" text-anchor="end">SciPy</text><text class="bench-value" x="413.7" y="138.0">53x  (30)</text></g><g><title>potpourri3d: 66x ordito&#x27;s time, geometric mean over 31 functions; slower than ordito in 31</title><rect class="bench-reference" x="196" y="149.0" width="219.9" height="10"/><text class="bench-label" x="166" y="158.0" text-anchor="end">potpourri3d</text><text class="bench-value" x="420.9" y="158.0">66x  (31)</text></g><g><title>libigl: 84x ordito&#x27;s time, geometric mean over 119 functions; slower than ordito in 118</title><rect class="bench-reference" x="196" y="169.0" width="228.2" height="10"/><text class="bench-label" x="166" y="178.0" text-anchor="end">libigl</text><text class="bench-value" x="429.2" y="178.0">84x  (119)</text></g><g><title>trimesh: 96x ordito&#x27;s time, geometric mean over 147 functions; slower than ordito in 143</title><rect class="bench-reference" x="196" y="189.0" width="232.6" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="190.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="198.0" text-anchor="end">trimesh</text><text class="bench-value" x="433.6" y="198.0">96x  (147)</text></g><g><title>PyVista: 100x ordito&#x27;s time, geometric mean over 81 functions; slower than ordito in 79</title><rect class="bench-reference" x="196" y="209.0" width="234.0" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="211.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="218.0" text-anchor="end">PyVista</text><text class="bench-value" x="435.0" y="218.0">100x  (81)</text></g><g><title>MeshLab: 112x ordito&#x27;s time, geometric mean over 104 functions; slower than ordito in 104</title><rect class="bench-reference" x="196" y="229.0" width="237.7" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="225.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="238.0" text-anchor="end">MeshLab</text><text class="bench-value" x="438.7" y="238.0">112x  (104)</text></g><g><title>PyMeshFix: 495x ordito&#x27;s time, geometric mean over 4 functions; slower than ordito in 4</title><rect class="bench-reference" x="196" y="249.0" width="288.2" height="10"/><text class="bench-label" x="166" y="258.0" text-anchor="end">PyMeshFix</text><text class="bench-value" x="489.2" y="258.0">495x  (4)</text></g></svg>
<figcaption>Time relative to ordito (CUDA), geometric mean over every function both implement; in parentheses, the number of functions. Log scale. Runs stopped at the time limit are left out.</figcaption>
</figure>

??? note "Values"

    | Library | Time relative to ordito | Functions compared | ordito faster in |
    |---|---|---|---|
    | manifold3d | 5.5x | 24 | 20 |
    | MeshLib | 6.5x | 147 | 116 |
    | PyTorch3D (CUDA) | 11x | 42 | 41 |
    | NumPy | 15x | 43 | 39 |
    | Open3D | 33x | 98 | 93 |
    | SciPy | 53x | 30 | 30 |
    | potpourri3d | 66x | 31 | 31 |
    | libigl | 84x | 119 | 118 |
    | trimesh | 96x | 147 | 143 |
    | PyVista | 100x | 81 | 79 |
    | MeshLab | 112x | 104 | 104 |
    | PyMeshFix | 495x | 4 | 4 |
<!-- /bench:summary -->

Libraries are compared on different sets of functions, so each bar measures one library against
ordito, not the libraries against each other. The libraries closest to ordito are the ones whose
functions are mostly fast, compiled code on small inputs; the gaps grow with the input.

## By module

ordito's speedup per module, against the fastest library measured on each input — the toughest
comparison available for each function. Each module has its own page, with a chart for every
function.

<!-- bench:modules -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="1022" viewBox="0 0 640 1022" role="img" aria-label="ordito&#x27;s speedup per module"><line class="bench-baseline" x1="196.0" y1="0" x2="196.0" y2="1004"/><text class="bench-tick" x="196.0" y="1017" text-anchor="middle">1x</text><line class="bench-grid" x1="274.0" y1="0" x2="274.0" y2="1004"/><text class="bench-tick" x="274.0" y="1017" text-anchor="middle">10x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="1004"/><text class="bench-tick" x="352.0" y="1017" text-anchor="middle">100x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="1004"/><text class="bench-tick" x="430.0" y="1017" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="1004"/><text class="bench-tick" x="508.0" y="1017" text-anchor="middle">10000x</text><g><title>texture: ordito 1088x faster than the fastest library, geometric mean over 2 functions; faster in 2</title><rect class="bench-subject" x="196" y="9.0" width="236.8" height="10"/><text class="bench-label" x="190" y="18.0" text-anchor="end">texture</text><text class="bench-value" x="437.8" y="18.0">1088x  (2)</text></g><g><title>triangles: ordito 190x faster than the fastest library, geometric mean over 10 functions; faster in 10</title><rect class="bench-subject" x="196" y="29.0" width="177.7" height="10"/><text class="bench-label" x="190" y="38.0" text-anchor="end">triangles</text><text class="bench-value" x="378.7" y="38.0">190x  (10)</text></g><g><title>adjacency: ordito 186x faster than the fastest library, geometric mean over 7 functions; faster in 7</title><rect class="bench-subject" x="196" y="49.0" width="177.0" height="10"/><text class="bench-label" x="190" y="58.0" text-anchor="end">adjacency</text><text class="bench-value" x="378.0" y="58.0">186x  (7)</text></g><g><title>tangent_space: ordito 134x faster than the fastest library, geometric mean over 2 functions; faster in 2</title><rect class="bench-subject" x="196" y="69.0" width="165.9" height="10"/><text class="bench-label" x="190" y="78.0" text-anchor="end">tangent_space</text><text class="bench-value" x="366.9" y="78.0">134x  (2)</text></g><g><title>grouping: ordito 87x faster than the fastest library, geometric mean over 4 functions; faster in 4</title><rect class="bench-subject" x="196" y="89.0" width="151.2" height="10"/><text class="bench-label" x="190" y="98.0" text-anchor="end">grouping</text><text class="bench-value" x="352.2" y="98.0">87x  (4)</text></g><g><title>curvature: ordito 83x faster than the fastest library, geometric mean over 10 functions; faster in 10</title><rect class="bench-subject" x="196" y="109.0" width="149.7" height="10"/><text class="bench-label" x="190" y="118.0" text-anchor="end">curvature</text><text class="bench-value" x="350.7" y="118.0">83x  (10)</text></g><g><title>clustering: ordito 81x faster than the fastest library, geometric mean over 5 functions; faster in 5</title><rect class="bench-subject" x="196" y="129.0" width="148.7" height="10"/><text class="bench-label" x="190" y="138.0" text-anchor="end">clustering</text><text class="bench-value" x="349.7" y="138.0">81x  (5)</text></g><g><title>edges: ordito 80x faster than the fastest library, geometric mean over 14 functions; faster in 14</title><rect class="bench-subject" x="196" y="149.0" width="148.4" height="10"/><text class="bench-label" x="190" y="158.0" text-anchor="end">edges</text><text class="bench-value" x="349.4" y="158.0">80x  (14)</text></g><g><title>validation: ordito 65x faster than the fastest library, geometric mean over 14 functions; faster in 14</title><rect class="bench-subject" x="196" y="169.0" width="141.3" height="10"/><text class="bench-label" x="190" y="178.0" text-anchor="end">validation</text><text class="bench-value" x="342.3" y="178.0">65x  (14)</text></g><g><title>smoothing: ordito 59x faster than the fastest library, geometric mean over 25 functions; faster in 24</title><rect class="bench-subject" x="196" y="189.0" width="138.0" height="10"/><text class="bench-label" x="190" y="198.0" text-anchor="end">smoothing</text><text class="bench-value" x="339.0" y="198.0">59x  (25)</text></g><g><title>sample: ordito 58x faster than the fastest library, geometric mean over 4 functions; faster in 4</title><rect class="bench-subject" x="196" y="209.0" width="137.6" height="10"/><text class="bench-label" x="190" y="218.0" text-anchor="end">sample</text><text class="bench-value" x="338.6" y="218.0">58x  (4)</text></g><g><title>graph: ordito 53x faster than the fastest library, geometric mean over 6 functions; faster in 6</title><rect class="bench-subject" x="196" y="229.0" width="134.5" height="10"/><text class="bench-label" x="190" y="238.0" text-anchor="end">graph</text><text class="bench-value" x="335.5" y="238.0">53x  (6)</text></g><g><title>seams: ordito 46x faster than the fastest library, geometric mean over 4 functions; faster in 4</title><rect class="bench-subject" x="196" y="249.0" width="130.0" height="10"/><text class="bench-label" x="190" y="258.0" text-anchor="end">seams</text><text class="bench-value" x="331.0" y="258.0">46x  (4)</text></g><g><title>laplacian: ordito 44x faster than the fastest library, geometric mean over 9 functions; faster in 9</title><rect class="bench-subject" x="196" y="269.0" width="128.4" height="10"/><text class="bench-label" x="190" y="278.0" text-anchor="end">laplacian</text><text class="bench-value" x="329.4" y="278.0">44x  (9)</text></g><g><title>repair: ordito 42x faster than the fastest library, geometric mean over 22 functions; faster in 20</title><rect class="bench-subject" x="196" y="289.0" width="126.4" height="10"/><text class="bench-label" x="190" y="298.0" text-anchor="end">repair</text><text class="bench-value" x="327.4" y="298.0">42x  (22)</text></g><g><title>spectral: ordito 40x faster than the fastest library, geometric mean over 1 functions; faster in 1</title><rect class="bench-subject" x="196" y="309.0" width="124.9" height="10"/><text class="bench-label" x="190" y="318.0" text-anchor="end">spectral</text><text class="bench-value" x="325.9" y="318.0">40x  (1)</text></g><g><title>normals: ordito 38x faster than the fastest library, geometric mean over 3 functions; faster in 3</title><rect class="bench-subject" x="196" y="329.0" width="123.3" height="10"/><text class="bench-label" x="190" y="338.0" text-anchor="end">normals</text><text class="bench-value" x="324.3" y="338.0">38x  (3)</text></g><g><title>interpolation: ordito 35x faster than the fastest library, geometric mean over 8 functions; faster in 8</title><rect class="bench-subject" x="196" y="349.0" width="120.5" height="10"/><text class="bench-label" x="190" y="358.0" text-anchor="end">interpolation</text><text class="bench-value" x="321.5" y="358.0">35x  (8)</text></g><g><title>energies: ordito 34x faster than the fastest library, geometric mean over 9 functions; faster in 9</title><rect class="bench-subject" x="196" y="369.0" width="119.5" height="10"/><text class="bench-label" x="190" y="378.0" text-anchor="end">energies</text><text class="bench-value" x="320.5" y="378.0">34x  (9)</text></g><g><title>points: ordito 28x faster than the fastest library, geometric mean over 32 functions; faster in 31</title><rect class="bench-subject" x="196" y="389.0" width="112.6" height="10"/><text class="bench-label" x="190" y="398.0" text-anchor="end">points</text><text class="bench-value" x="313.6" y="398.0">28x  (32)</text></g><g><title>heat: ordito 26x faster than the fastest library, geometric mean over 19 functions; faster in 19</title><rect class="bench-subject" x="196" y="409.0" width="110.0" height="10"/><text class="bench-label" x="190" y="418.0" text-anchor="end">heat</text><text class="bench-value" x="311.0" y="418.0">26x  (19)</text></g><g><title>neighbors: ordito 26x faster than the fastest library, geometric mean over 15 functions; faster in 15</title><rect class="bench-subject" x="196" y="429.0" width="109.9" height="10"/><text class="bench-label" x="190" y="438.0" text-anchor="end">neighbors</text><text class="bench-value" x="310.9" y="438.0">26x  (15)</text></g><g><title>remesh: ordito 24x faster than the fastest library, geometric mean over 15 functions; faster in 14</title><rect class="bench-subject" x="196" y="449.0" width="107.1" height="10"/><text class="bench-label" x="190" y="458.0" text-anchor="end">remesh</text><text class="bench-value" x="308.1" y="458.0">24x  (15)</text></g><g><title>geodesic_walk: ordito 22x faster than the fastest library, geometric mean over 7 functions; faster in 6</title><rect class="bench-subject" x="196" y="469.0" width="105.3" height="10"/><text class="bench-label" x="190" y="478.0" text-anchor="end">geodesic_walk</text><text class="bench-value" x="306.3" y="478.0">22x  (7)</text></g><g><title>metrics: ordito 21x faster than the fastest library, geometric mean over 8 functions; faster in 8</title><rect class="bench-subject" x="196" y="489.0" width="103.6" height="10"/><text class="bench-label" x="190" y="498.0" text-anchor="end">metrics</text><text class="bench-value" x="304.6" y="498.0">21x  (8)</text></g><g><title>measures: ordito 21x faster than the fastest library, geometric mean over 3 functions; faster in 3</title><rect class="bench-subject" x="196" y="509.0" width="103.0" height="10"/><text class="bench-label" x="190" y="518.0" text-anchor="end">measures</text><text class="bench-value" x="304.0" y="518.0">21x  (3)</text></g><g><title>visibility: ordito 20x faster than the fastest library, geometric mean over 6 functions; faster in 6</title><rect class="bench-subject" x="196" y="529.0" width="100.9" height="10"/><text class="bench-label" x="190" y="538.0" text-anchor="end">visibility</text><text class="bench-value" x="301.9" y="538.0">20x  (6)</text></g><g><title>parametrization: ordito 19x faster than the fastest library, geometric mean over 9 functions; faster in 9</title><rect class="bench-subject" x="196" y="549.0" width="100.5" height="10"/><text class="bench-label" x="190" y="558.0" text-anchor="end">parametrization</text><text class="bench-value" x="301.5" y="558.0">19x  (9)</text></g><g><title>array: ordito 19x faster than the fastest library, geometric mean over 21 functions; faster in 20</title><rect class="bench-subject" x="196" y="569.0" width="99.7" height="10"/><text class="bench-label" x="190" y="578.0" text-anchor="end">array</text><text class="bench-value" x="300.7" y="578.0">19x  (21)</text></g><g><title>creation: ordito 19x faster than the fastest library, geometric mean over 22 functions; faster in 18</title><rect class="bench-subject" x="196" y="589.0" width="98.9" height="10"/><text class="bench-label" x="190" y="598.0" text-anchor="end">creation</text><text class="bench-value" x="299.9" y="598.0">19x  (22)</text></g><g><title>mesh: ordito 18x faster than the fastest library, geometric mean over 14 functions; faster in 14</title><rect class="bench-subject" x="196" y="609.0" width="98.6" height="10"/><text class="bench-label" x="190" y="618.0" text-anchor="end">mesh</text><text class="bench-value" x="299.6" y="618.0">18x  (14)</text></g><g><title>levelset: ordito 18x faster than the fastest library, geometric mean over 8 functions; faster in 8</title><rect class="bench-subject" x="196" y="629.0" width="97.9" height="10"/><text class="bench-label" x="190" y="638.0" text-anchor="end">levelset</text><text class="bench-value" x="298.9" y="638.0">18x  (8)</text></g><g><title>halfedge: ordito 18x faster than the fastest library, geometric mean over 2 functions; faster in 2</title><rect class="bench-subject" x="196" y="649.0" width="97.7" height="10"/><text class="bench-label" x="190" y="658.0" text-anchor="end">halfedge</text><text class="bench-value" x="298.7" y="658.0">18x  (2)</text></g><g><title>registration: ordito 14x faster than the fastest library, geometric mean over 9 functions; faster in 9</title><rect class="bench-subject" x="196" y="669.0" width="89.0" height="10"/><text class="bench-label" x="190" y="678.0" text-anchor="end">registration</text><text class="bench-value" x="290.0" y="678.0">14x  (9)</text></g><g><title>linalg: ordito 12x faster than the fastest library, geometric mean over 2 functions; faster in 2</title><rect class="bench-subject" x="196" y="689.0" width="83.4" height="10"/><text class="bench-label" x="190" y="698.0" text-anchor="end">linalg</text><text class="bench-value" x="284.4" y="698.0">12x  (2)</text></g><g><title>combine: ordito 11x faster than the fastest library, geometric mean over 2 functions; faster in 2</title><rect class="bench-subject" x="196" y="709.0" width="81.0" height="10"/><text class="bench-label" x="190" y="718.0" text-anchor="end">combine</text><text class="bench-value" x="282.0" y="718.0">11x  (2)</text></g><g><title>selection: ordito 10x faster than the fastest library, geometric mean over 9 functions; faster in 6</title><rect class="bench-subject" x="196" y="729.0" width="78.7" height="10"/><text class="bench-label" x="190" y="738.0" text-anchor="end">selection</text><text class="bench-value" x="279.7" y="738.0">10x  (9)</text></g><g><title>proximity: ordito 8.7x faster than the fastest library, geometric mean over 6 functions; faster in 4</title><rect class="bench-subject" x="196" y="749.0" width="73.3" height="10"/><text class="bench-label" x="190" y="758.0" text-anchor="end">proximity</text><text class="bench-value" x="274.3" y="758.0">8.7x  (6)</text></g><g><title>intersection: ordito 8.5x faster than the fastest library, geometric mean over 12 functions; faster in 8</title><rect class="bench-subject" x="196" y="769.0" width="72.6" height="10"/><text class="bench-label" x="190" y="778.0" text-anchor="end">intersection</text><text class="bench-value" x="273.6" y="778.0">8.5x  (12)</text></g><g><title>voxels: ordito 7.7x faster than the fastest library, geometric mean over 15 functions; faster in 12</title><rect class="bench-subject" x="196" y="789.0" width="69.0" height="10"/><text class="bench-label" x="190" y="798.0" text-anchor="end">voxels</text><text class="bench-value" x="270.0" y="798.0">7.7x  (15)</text></g><g><title>reduce: ordito 7x faster than the fastest library, geometric mean over 22 functions; faster in 19</title><rect class="bench-subject" x="196" y="809.0" width="66.0" height="10"/><text class="bench-label" x="190" y="818.0" text-anchor="end">reduce</text><text class="bench-value" x="267.0" y="818.0">7x  (22)</text></g><g><title>holes: ordito 6.3x faster than the fastest library, geometric mean over 16 functions; faster in 12</title><rect class="bench-subject" x="196" y="829.0" width="62.5" height="10"/><text class="bench-label" x="190" y="838.0" text-anchor="end">holes</text><text class="bench-value" x="263.5" y="838.0">6.3x  (16)</text></g><g><title>reconstruction: ordito 6.3x faster than the fastest library, geometric mean over 7 functions; faster in 7</title><rect class="bench-subject" x="196" y="849.0" width="62.5" height="10"/><text class="bench-label" x="190" y="858.0" text-anchor="end">reconstruction</text><text class="bench-value" x="263.5" y="858.0">6.3x  (7)</text></g><g><title>boundary: ordito 4.4x faster than the fastest library, geometric mean over 7 functions; faster in 3</title><rect class="bench-subject" x="196" y="869.0" width="50.3" height="10"/><text class="bench-label" x="190" y="878.0" text-anchor="end">boundary</text><text class="bench-value" x="251.3" y="878.0">4.4x  (7)</text></g><g><title>homology: ordito 4.1x faster than the fastest library, geometric mean over 1 functions; faster in 1</title><rect class="bench-subject" x="196" y="889.0" width="47.5" height="10"/><text class="bench-label" x="190" y="898.0" text-anchor="end">homology</text><text class="bench-value" x="248.5" y="898.0">4.1x  (1)</text></g><g><title>ray: ordito 3.9x faster than the fastest library, geometric mean over 7 functions; faster in 5</title><rect class="bench-subject" x="196" y="909.0" width="46.4" height="10"/><text class="bench-label" x="190" y="918.0" text-anchor="end">ray</text><text class="bench-value" x="247.4" y="918.0">3.9x  (7)</text></g><g><title>transform: ordito 3.3x faster than the fastest library, geometric mean over 5 functions; faster in 3</title><rect class="bench-subject" x="196" y="929.0" width="40.7" height="10"/><text class="bench-label" x="190" y="938.0" text-anchor="end">transform</text><text class="bench-value" x="241.7" y="938.0">3.3x  (5)</text></g><g><title>polyline: ordito 2.4x faster than the fastest library, geometric mean over 11 functions; faster in 6</title><rect class="bench-subject" x="196" y="949.0" width="30.1" height="10"/><text class="bench-label" x="190" y="958.0" text-anchor="end">polyline</text><text class="bench-value" x="231.1" y="958.0">2.4x  (11)</text></g><g><title>bounds: ordito 1.4x faster than the fastest library, geometric mean over 9 functions; faster in 7</title><rect class="bench-subject" x="196" y="969.0" width="10.3" height="10"/><text class="bench-label" x="190" y="978.0" text-anchor="end">bounds</text><text class="bench-value" x="211.3" y="978.0">1.4x  (9)</text></g><g><title>boolean: ordito 1.3x faster than the fastest library, geometric mean over 9 functions; faster in 6</title><rect class="bench-subject" x="196" y="989.0" width="8.0" height="10"/><text class="bench-label" x="190" y="998.0" text-anchor="end">boolean</text><text class="bench-value" x="209.0" y="998.0">1.3x  (9)</text></g></svg>
<figcaption>ordito (CUDA)'s speedup over the fastest library measured on each input, geometric mean per module; in parentheses, the number of functions. Log scale.</figcaption>
</figure>

??? note "Values"

    | Module | ordito's speedup | Functions | ordito faster in |
    |---|---|---|---|
    | [`texture`](texture.md) | 1088x | 2 | 2 |
    | [`triangles`](triangles.md) | 190x | 10 | 10 |
    | [`adjacency`](adjacency.md) | 186x | 7 | 7 |
    | [`tangent_space`](tangent_space.md) | 134x | 2 | 2 |
    | [`grouping`](grouping.md) | 87x | 4 | 4 |
    | [`curvature`](curvature.md) | 83x | 10 | 10 |
    | [`clustering`](clustering.md) | 81x | 5 | 5 |
    | [`edges`](edges.md) | 80x | 14 | 14 |
    | [`validation`](validation.md) | 65x | 14 | 14 |
    | [`smoothing`](smoothing.md) | 59x | 25 | 24 |
    | [`sample`](sample.md) | 58x | 4 | 4 |
    | [`graph`](graph.md) | 53x | 6 | 6 |
    | [`seams`](seams.md) | 46x | 4 | 4 |
    | [`laplacian`](laplacian.md) | 44x | 9 | 9 |
    | [`repair`](repair.md) | 42x | 22 | 20 |
    | [`spectral`](spectral.md) | 40x | 1 | 1 |
    | [`normals`](normals.md) | 38x | 3 | 3 |
    | [`interpolation`](interpolation.md) | 35x | 8 | 8 |
    | [`energies`](energies.md) | 34x | 9 | 9 |
    | [`points`](points.md) | 28x | 32 | 31 |
    | [`heat`](heat.md) | 26x | 19 | 19 |
    | [`neighbors`](neighbors.md) | 26x | 15 | 15 |
    | [`remesh`](remesh.md) | 24x | 15 | 14 |
    | [`geodesic_walk`](geodesic_walk.md) | 22x | 7 | 6 |
    | [`metrics`](metrics.md) | 21x | 8 | 8 |
    | [`measures`](measures.md) | 21x | 3 | 3 |
    | [`visibility`](visibility.md) | 20x | 6 | 6 |
    | [`parametrization`](parametrization.md) | 19x | 9 | 9 |
    | [`array`](array.md) | 19x | 21 | 20 |
    | [`creation`](creation.md) | 19x | 22 | 18 |
    | [`mesh`](mesh.md) | 18x | 14 | 14 |
    | [`levelset`](levelset.md) | 18x | 8 | 8 |
    | [`halfedge`](halfedge.md) | 18x | 2 | 2 |
    | [`registration`](registration.md) | 14x | 9 | 9 |
    | [`linalg`](linalg.md) | 12x | 2 | 2 |
    | [`combine`](combine.md) | 11x | 2 | 2 |
    | [`selection`](selection.md) | 10x | 9 | 6 |
    | [`proximity`](proximity.md) | 8.7x | 6 | 4 |
    | [`intersection`](intersection.md) | 8.5x | 12 | 8 |
    | [`voxels`](voxels.md) | 7.7x | 15 | 12 |
    | [`reduce`](reduce.md) | 7x | 22 | 19 |
    | [`holes`](holes.md) | 6.3x | 16 | 12 |
    | [`reconstruction`](reconstruction.md) | 6.3x | 7 | 7 |
    | [`boundary`](boundary.md) | 4.4x | 7 | 3 |
    | [`homology`](homology.md) | 4.1x | 1 | 1 |
    | [`ray`](ray.md) | 3.9x | 7 | 5 |
    | [`transform`](transform.md) | 3.3x | 5 | 3 |
    | [`polyline`](polyline.md) | 2.4x | 11 | 6 |
    | [`bounds`](bounds.md) | 1.4x | 9 | 7 |
    | [`boolean`](boolean.md) | 1.3x | 9 | 6 |
<!-- /bench:modules -->

## Highlights

The comparisons with the widest field of libraries. Each chart shows one input, with ordito at 1x
and every other library's time relative to it; each module's page has every function and every
input.

### Signed distance to a mesh

Signed distance from a point set to a triangle mesh, the widest field among the spatial queries.

<!-- bench:cell test_proximity/signed_distance_on_mesh -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="162" viewBox="0 0 640 162" role="img" aria-label="signed_distance_on_mesh on dragon (871 414 faces) · sign_mode=parity"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="144"/><text class="bench-tick" x="196.0" y="157" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="258.4" y1="0" x2="258.4" y2="144"/><text class="bench-tick" x="258.4" y="157" text-anchor="middle">1x</text><line class="bench-grid" x1="320.8" y1="0" x2="320.8" y2="144"/><text class="bench-tick" x="320.8" y="157" text-anchor="middle">10x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="144"/><text class="bench-tick" x="383.2" y="157" text-anchor="middle">100x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="144"/><text class="bench-tick" x="445.6" y="157" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="144"/><text class="bench-tick" x="508.0" y="157" text-anchor="middle">10000x</text><g><title>ordito (CUDA): 4.57 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="62.4" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="263.4" y="18.0">1x · 4.57 ms</text></g><g><title>MeshLib: 26.05 ms, 5.7x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="109.5" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="310.5" y="38.0">5.7x · 26.05 ms</text></g><g><title>Open3D: 270.03 ms, 59x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="172.9" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="46.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="58.0" text-anchor="end">Open3D</text><text class="bench-value" x="373.9" y="58.0">59x · 270.03 ms</text></g><g><title>PyVista: 1.050 s, 230x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="209.7" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="71.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">PyVista</text><text class="bench-value" x="410.7" y="78.0">230x · 1.050 s</text></g><g><title>libigl: 1.124 s, 246x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="211.6" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="412.6" y="98.0">246x · 1.124 s</text></g><g><title>MeshLab: 7.289 s, 1594x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="109.0" width="262.2" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="105.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="118.0" text-anchor="end">MeshLab</text><text class="bench-value" x="463.2" y="118.0">1594x · 7.289 s</text></g><g><title>trimesh: out of memory</title><path class="bench-failed" d="M198,130.0L206,138.0M206,130.0L198,138.0"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="130.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="138.0" text-anchor="end">trimesh</text><text class="bench-value" x="212.0" y="138.0">out of memory</text></g></svg>
<figcaption>dragon (871 414 faces) · sign_mode=parity · time relative to ordito, log scale · a red cross is a run that left no time · [all proximity benchmarks](proximity.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 4.57 ms | 1x |
    | MeshLib | 26.05 ms | 5.7x |
    | Open3D | 270.03 ms | 59x |
    | PyVista | 1.050 s | 230x |
    | libigl | 1.124 s | 246x |
    | MeshLab | 7.289 s | 1594x |
    | trimesh | out of memory | |
<!-- /bench:cell test_proximity/signed_distance_on_mesh -->

### Nearest neighbours, k = 7

Seven nearest neighbours of every query point, against CPU trees and PyTorch3D's GPU kernel.

<!-- bench:cell test_neighbors/query_nearest_bvh_k7 -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="query_nearest_bvh_k7 on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="300.0" y1="0" x2="300.0" y2="104"/><text class="bench-tick" x="300.0" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="404.0" y1="0" x2="404.0" y2="104"/><text class="bench-tick" x="404.0" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">100x</text><g><title>ordito (CUDA): 1.85 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="104.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="305.0" y="18.0">1x · 1.85 ms</text></g><g><title>PyTorch3D (CUDA): 45.06 ms, 24x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="248.3" height="10"/><image class="bench-logo bench-logo-pytorch3d" href="../assets/logos/pytorch3d.png" x="173.0" y="25.0" width="15.9" height="18.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">PyTorch3D (CUDA)</text><text class="bench-value" x="449.3" y="38.0">24x · 45.06 ms</text></g><g><title>Open3D: 114.34 ms, 62x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="290.4" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="46.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="58.0" text-anchor="end">Open3D</text><text class="bench-value" x="491.4" y="58.0">62x · 114.34 ms</text></g><g><title>SciPy: 144.94 ms, 79x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="301.1" height="10"/><image class="bench-logo bench-logo-scipy" href="../assets/logos/scipy.png" x="172.0" y="65.4" width="18.0" height="17.1"/><text class="bench-label" x="166" y="78.0" text-anchor="end">SciPy</text><text class="bench-value" x="502.1" y="78.0">79x · 144.94 ms</text></g><g><title>libigl: out of memory (predicted)</title><path class="bench-failed" d="M198,90.0L206,98.0M206,90.0L198,98.0"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="212.0" y="98.0">out of memory (predicted)</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · a red cross is a run that left no time · [all neighbors benchmarks](neighbors.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 1.85 ms | 1x |
    | PyTorch3D (CUDA) | 45.06 ms | 24x |
    | Open3D | 114.34 ms | 62x |
    | SciPy | 144.94 ms | 79x |
    | libigl | out of memory (predicted) | |
<!-- /bench:cell test_neighbors/query_nearest_bvh_k7 -->

### Nearest neighbour, k = 1

The same query with a single neighbour. Every library with a tree, ordito included, builds it
over the cloud inside the timed call, and the build is most of the work: about two thirds of
ordito's time.

<!-- bench:cell test_neighbors/query_nearest_bvh_k1 -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="142" viewBox="0 0 640 142" role="img" aria-label="query_nearest_bvh_k1 on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="124"/><text class="bench-tick" x="196.0" y="137" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="124"/><text class="bench-tick" x="274.0" y="137" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="124"/><text class="bench-tick" x="352.0" y="137" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="124"/><text class="bench-tick" x="430.0" y="137" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="124"/><text class="bench-tick" x="508.0" y="137" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 620.6 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 620.6 µs</text></g><g><title>MeshLib: 8.61 ms, 14x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="167.1" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="368.1" y="38.0">14x · 8.61 ms</text></g><g><title>PyTorch3D (CUDA): 33.69 ms, 54x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="213.3" height="10"/><image class="bench-logo bench-logo-pytorch3d" href="../assets/logos/pytorch3d.png" x="173.0" y="45.0" width="15.9" height="18.0"/><text class="bench-label" x="166" y="58.0" text-anchor="end">PyTorch3D (CUDA)</text><text class="bench-value" x="414.3" y="58.0">54x · 33.69 ms</text></g><g><title>Open3D: 113.52 ms, 183x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="254.5" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="66.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="78.0" text-anchor="end">Open3D</text><text class="bench-value" x="455.5" y="78.0">183x · 113.52 ms</text></g><g><title>SciPy: 133.10 ms, 214x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="259.8" height="10"/><image class="bench-logo bench-logo-scipy" href="../assets/logos/scipy.png" x="172.0" y="85.4" width="18.0" height="17.1"/><text class="bench-label" x="166" y="98.0" text-anchor="end">SciPy</text><text class="bench-value" x="460.8" y="98.0">214x · 133.10 ms</text></g><g><title>libigl: out of memory (predicted)</title><path class="bench-failed" d="M198,110.0L206,118.0M206,110.0L198,118.0"/><text class="bench-label" x="166" y="118.0" text-anchor="end">libigl</text><text class="bench-value" x="212.0" y="118.0">out of memory (predicted)</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · a red cross is a run that left no time · [all neighbors benchmarks](neighbors.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 620.6 µs | 1x |
    | MeshLib | 8.61 ms | 14x |
    | PyTorch3D (CUDA) | 33.69 ms | 54x |
    | Open3D | 113.52 ms | 183x |
    | SciPy | 133.10 ms | 214x |
    | libigl | out of memory (predicted) | |
<!-- /bench:cell test_neighbors/query_nearest_bvh_k1 -->

### Quadric decimation

Edge-collapse simplification under the quadric error metric, against five independent
decimators.

<!-- bench:cell test_remesh/quadric_decimate -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="142" viewBox="0 0 640 142" role="img" aria-label="quadric_decimate on saddle (34 848 faces) · target_ratio=0.5"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="124"/><text class="bench-tick" x="196.0" y="137" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="300.0" y1="0" x2="300.0" y2="124"/><text class="bench-tick" x="300.0" y="137" text-anchor="middle">1x</text><line class="bench-grid" x1="404.0" y1="0" x2="404.0" y2="124"/><text class="bench-tick" x="404.0" y="137" text-anchor="middle">10x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="124"/><text class="bench-tick" x="508.0" y="137" text-anchor="middle">100x</text><g><title>ordito (CUDA): 2.81 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="104.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="305.0" y="18.0">1x · 2.81 ms</text></g><g><title>MeshLib: 16.33 ms, 5.8x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="183.6" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="384.6" y="38.0">5.8x · 16.33 ms</text></g><g><title>Open3D: 45.03 ms, 16x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="229.4" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="46.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="58.0" text-anchor="end">Open3D</text><text class="bench-value" x="430.4" y="58.0">16x · 45.03 ms</text></g><g><title>PyVista: 46.21 ms, 16x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="230.5" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="71.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">PyVista</text><text class="bench-value" x="431.5" y="78.0">16x · 46.21 ms</text></g><g><title>libigl: 52.29 ms, 19x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="236.1" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="437.1" y="98.0">19x · 52.29 ms</text></g><g><title>MeshLab: 254.90 ms, 91x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="109.0" width="307.7" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="105.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="118.0" text-anchor="end">MeshLab</text><text class="bench-value" x="508.7" y="118.0">91x · 254.90 ms</text></g></svg>
<figcaption>saddle (34 848 faces) · target_ratio=0.5 · time relative to ordito, log scale · [all remesh benchmarks](remesh.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 2.81 ms | 1x |
    | MeshLib | 16.33 ms | 5.8x |
    | Open3D | 45.03 ms | 16x |
    | PyVista | 46.21 ms | 16x |
    | libigl | 52.29 ms | 19x |
    | MeshLab | 254.90 ms | 91x |
<!-- /bench:cell test_remesh/quadric_decimate -->

### Mesh Booleans

Union of two closed spheres of 328 thousand faces each, rotated and shifted so their surfaces
cross along a long curve. manifold3d is Manifold itself, the library `ordito.boolean` ports, run on
all CPU cores; trimesh calls the same engine, and MeshLab is libigl's exact CGAL Boolean. Every
library returns a closed solid, and ordito returns Manifold's very mesh.

<!-- bench:cell test_boolean/boolean_union -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="boolean_union on sphere_large (327 680 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.01x</text><line class="bench-grid" x1="274.0" y1="0" x2="274.0" y2="104"/><text class="bench-tick" x="274.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="352.0" y1="0" x2="352.0" y2="104"/><text class="bench-tick" x="352.0" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="104"/><text class="bench-tick" x="430.0" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">100x</text><g><title>MeshLib: 25.96 ms, 0.47x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="9.0" width="130.3" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="7.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end">MeshLib</text><text class="bench-value" x="331.3" y="18.0">0.47x · 25.96 ms</text></g><g><title>ordito (CUDA): 55.49 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="29.0" width="156.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="25.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="357.0" y="38.0">1x · 55.49 ms</text></g><g><title>manifold3d: 119.80 ms, 2.2x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="182.1" height="10"/><text class="bench-label" x="166" y="58.0" text-anchor="end">manifold3d</text><text class="bench-value" x="383.1" y="58.0">2.2x · 119.80 ms</text></g><g><title>trimesh: 171.11 ms, 3.1x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="194.1" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="70.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="78.0" text-anchor="end">trimesh</text><text class="bench-value" x="395.1" y="78.0">3.1x · 171.11 ms</text></g><g><title>MeshLab: 2.529 s, 46x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="285.4" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="85.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="98.0" text-anchor="end">MeshLab</text><text class="bench-value" x="486.4" y="98.0">46x · 2.529 s</text></g></svg>
<figcaption>sphere_large (327 680 faces) · time relative to ordito, log scale · [all boolean benchmarks](boolean.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | MeshLib | 25.96 ms | 0.47x |
    | ordito (CUDA) | 55.49 ms | 1x |
    | manifold3d | 119.80 ms | 2.2x |
    | trimesh | 171.11 ms | 3.1x |
    | MeshLab | 2.529 s | 46x |
<!-- /bench:cell test_boolean/boolean_union -->

### Minimal oriented bounding box

Every library here searches for the minimum-volume box, not the PCA box, so the bars compare
the same optimisation.

<!-- bench:cell test_bounds/oriented_bounding_box -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="oriented_bounding_box on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="258.4" y1="0" x2="258.4" y2="104"/><text class="bench-tick" x="258.4" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="320.8" y1="0" x2="320.8" y2="104"/><text class="bench-tick" x="320.8" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="104"/><text class="bench-tick" x="383.2" y="117" text-anchor="middle">100x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="104"/><text class="bench-tick" x="445.6" y="117" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">10000x</text><g><title>ordito (CUDA): 1.23 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="62.4" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="263.4" y="18.0">1x · 1.23 ms</text></g><g><title>PyVista: 20.58 ms, 17x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="138.7" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="31.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">PyVista</text><text class="bench-value" x="339.7" y="38.0">17x · 20.58 ms</text></g><g><title>trimesh: 155.31 ms, 126x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="193.4" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="50.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="58.0" text-anchor="end">trimesh</text><text class="bench-value" x="394.4" y="58.0">126x · 155.31 ms</text></g><g><title>Open3D: 2.035 s, 1650x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="263.2" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="66.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="78.0" text-anchor="end">Open3D</text><text class="bench-value" x="464.2" y="78.0">1650x · 2.035 s</text></g><g><title>libigl: 2.378 s, 1928x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="267.4" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="468.4" y="98.0">1928x · 2.378 s</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · [all bounds benchmarks](bounds.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 1.23 ms | 1x |
    | PyVista | 20.58 ms | 17x |
    | trimesh | 155.31 ms | 126x |
    | Open3D | 2.035 s | 1650x |
    | libigl | 2.378 s | 1928x |
<!-- /bench:cell test_bounds/oriented_bounding_box -->

### Convex hull

<!-- bench:cell test_points/convex_hull -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="182" viewBox="0 0 640 182" role="img" aria-label="convex_hull on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="164"/><text class="bench-tick" x="196.0" y="177" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="164"/><text class="bench-tick" x="274.0" y="177" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="164"/><text class="bench-tick" x="352.0" y="177" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="164"/><text class="bench-tick" x="430.0" y="177" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="164"/><text class="bench-tick" x="508.0" y="177" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 1.95 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 1.95 ms</text></g><g><title>MeshLib: 22.82 ms, 12x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="161.4" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="362.4" y="38.0">12x · 22.82 ms</text></g><g><title>manifold3d: 30.93 ms, 16x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="171.7" height="10"/><text class="bench-label" x="166" y="58.0" text-anchor="end">manifold3d</text><text class="bench-value" x="372.7" y="58.0">16x · 30.93 ms</text></g><g><title>PyVista: 34.82 ms, 18x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="175.7" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="71.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">PyVista</text><text class="bench-value" x="376.7" y="78.0">18x · 34.82 ms</text></g><g><title>Open3D: 48.34 ms, 25x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="186.8" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="86.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="98.0" text-anchor="end">Open3D</text><text class="bench-value" x="387.8" y="98.0">25x · 48.34 ms</text></g><g><title>SciPy: 59.10 ms, 30x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="109.0" width="193.6" height="10"/><image class="bench-logo bench-logo-scipy" href="../assets/logos/scipy.png" x="172.0" y="105.4" width="18.0" height="17.1"/><text class="bench-label" x="166" y="118.0" text-anchor="end">SciPy</text><text class="bench-value" x="394.6" y="118.0">30x · 59.10 ms</text></g><g><title>trimesh: 81.85 ms, 42x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="129.0" width="204.7" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="130.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="138.0" text-anchor="end">trimesh</text><text class="bench-value" x="405.7" y="138.0">42x · 81.85 ms</text></g><g><title>MeshLab: 399.80 ms, 206x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="149.0" width="258.4" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="145.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="158.0" text-anchor="end">MeshLab</text><text class="bench-value" x="459.4" y="158.0">206x · 399.80 ms</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · [all points benchmarks](points.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 1.95 ms | 1x |
    | MeshLib | 22.82 ms | 12x |
    | manifold3d | 30.93 ms | 16x |
    | PyVista | 34.82 ms | 18x |
    | Open3D | 48.34 ms | 25x |
    | SciPy | 59.10 ms | 30x |
    | trimesh | 81.85 ms | 42x |
    | MeshLab | 399.80 ms | 206x |
<!-- /bench:cell test_points/convex_hull -->

### Orienting point-cloud normals

Consistent normal orientation by minimum-spanning-tree propagation, on the dragon scan's vertices
as a bare cloud: the step before Poisson or ball-pivoting reconstruction. Open3D's
`orient_normals_consistent_tangent_plane` runs the same propagation; on lucy
it ran past the ten-minute limit.

<!-- bench:cell test_points/orient_normals -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="62" viewBox="0 0 640 62" role="img" aria-label="orient_normals on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="44"/><text class="bench-tick" x="196.0" y="57" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="258.4" y1="0" x2="258.4" y2="44"/><text class="bench-tick" x="258.4" y="57" text-anchor="middle">1x</text><line class="bench-grid" x1="320.8" y1="0" x2="320.8" y2="44"/><text class="bench-tick" x="320.8" y="57" text-anchor="middle">10x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="44"/><text class="bench-tick" x="383.2" y="57" text-anchor="middle">100x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="44"/><text class="bench-tick" x="445.6" y="57" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="44"/><text class="bench-tick" x="508.0" y="57" text-anchor="middle">10000x</text><g><title>ordito (CUDA): 2.24 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="62.4" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="263.4" y="18.0">1x · 2.24 ms</text></g><g><title>Open3D: 15.214 s, 6800x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="301.5" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="26.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="38.0" text-anchor="end">Open3D</text><text class="bench-value" x="502.5" y="38.0">6800x · 15.214 s</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · [all points benchmarks](points.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 2.24 ms | 1x |
    | Open3D | 15.214 s | 6800x |
<!-- /bench:cell test_points/orient_normals -->

### Blue-noise sampling

Poisson-disk sampling of a surface: four different algorithms for the same distribution.

<!-- bench:cell test_sample/blue_noise -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="blue_noise on dragon (871 414 faces) · radius_scale=1.0"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="104"/><text class="bench-tick" x="274.0" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="104"/><text class="bench-tick" x="352.0" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="104"/><text class="bench-tick" x="430.0" y="117" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 1.15 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 1.15 ms</text></g><g><title>MeshLib: 6.79 ms, 5.9x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="138.2" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="339.2" y="38.0">5.9x · 6.79 ms</text></g><g><title>Open3D: 44.05 ms, 38x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="201.6" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="46.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="58.0" text-anchor="end">Open3D</text><text class="bench-value" x="402.6" y="58.0">38x · 44.05 ms</text></g><g><title>libigl: 255.55 ms, 223x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="261.1" height="10"/><text class="bench-label" x="166" y="78.0" text-anchor="end">libigl</text><text class="bench-value" x="462.1" y="78.0">223x · 255.55 ms</text></g><g><title>MeshLab: 449.87 ms, 392x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="280.3" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="85.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="98.0" text-anchor="end">MeshLab</text><text class="bench-value" x="481.3" y="98.0">392x · 449.87 ms</text></g></svg>
<figcaption>dragon (871 414 faces) · radius_scale=1.0 · time relative to ordito, log scale · [all sample benchmarks](sample.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 1.15 ms | 1x |
    | MeshLib | 6.79 ms | 5.9x |
    | Open3D | 44.05 ms | 38x |
    | libigl | 255.55 ms | 223x |
    | MeshLab | 449.87 ms | 392x |
<!-- /bench:cell test_sample/blue_noise -->

### Geodesic distance

Geodesic distance from a source vertex by the heat method, including building the solver.

<!-- bench:cell test_heat/heat_geodesic -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="heat_geodesic on sphere_med (81 920 faces) · setup=full"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="300.0" y1="0" x2="300.0" y2="104"/><text class="bench-tick" x="300.0" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="404.0" y1="0" x2="404.0" y2="104"/><text class="bench-tick" x="404.0" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">100x</text><g><title>ordito (CUDA): 6.56 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="104.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="305.0" y="18.0">1x · 6.56 ms</text></g><g><title>PyVista: 25.26 ms, 3.8x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="164.9" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="31.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">PyVista</text><text class="bench-value" x="365.9" y="38.0">3.8x · 25.26 ms</text></g><g><title>potpourri3d: 520.51 ms, 79x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="301.5" height="10"/><text class="bench-label" x="166" y="58.0" text-anchor="end">potpourri3d</text><text class="bench-value" x="502.5" y="58.0">79x · 520.51 ms</text></g><g><title>MeshLab: 568.74 ms, 87x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="305.5" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="65.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">MeshLab</text><text class="bench-value" x="506.5" y="78.0">87x · 568.74 ms</text></g><g><title>libigl: 585.77 ms, 89x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="306.9" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="507.9" y="98.0">89x · 585.77 ms</text></g></svg>
<figcaption>sphere_med (81 920 faces) · setup=full · time relative to ordito, log scale · [all heat benchmarks](heat.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 6.56 ms | 1x |
    | PyVista | 25.26 ms | 3.8x |
    | potpourri3d | 520.51 ms | 79x |
    | MeshLab | 568.74 ms | 87x |
    | libigl | 585.77 ms | 89x |
<!-- /bench:cell test_heat/heat_geodesic -->

### Geodesic distance on a point cloud

The heat method on a bare point cloud, geometry-central's point-cloud solver: local
triangulations, their tufted cover, and two sparse solves, built and solved in one call.

<!-- bench:cell test_heat/point_cloud_heat_distance -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="62" viewBox="0 0 640 62" role="img" aria-label="point_cloud_heat_distance on sphere_large (327 680 faces) · setup=full"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="44"/><text class="bench-tick" x="196.0" y="57" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="44"/><text class="bench-tick" x="274.0" y="57" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="44"/><text class="bench-tick" x="352.0" y="57" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="44"/><text class="bench-tick" x="430.0" y="57" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="44"/><text class="bench-tick" x="508.0" y="57" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 29.69 ms, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 29.69 ms</text></g><g><title>potpourri3d: 9.267 s, 312x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="272.6" height="10"/><text class="bench-label" x="166" y="38.0" text-anchor="end">potpourri3d</text><text class="bench-value" x="473.6" y="38.0">312x · 9.267 s</text></g></svg>
<figcaption>sphere_large (327 680 faces) · setup=full · time relative to ordito, log scale · [all heat benchmarks](heat.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 29.69 ms | 1x |
    | potpourri3d | 9.267 s | 312x |
<!-- /bench:cell test_heat/point_cloud_heat_distance -->

### Repair: merging duplicate vertices

<!-- bench:cell test_repair/remove_duplicated_vertices -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="182" viewBox="0 0 640 182" role="img" aria-label="remove_duplicated_vertices on sphere_med (81 920 faces) · epsilon=0.0"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="164"/><text class="bench-tick" x="196.0" y="177" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="164"/><text class="bench-tick" x="274.0" y="177" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="164"/><text class="bench-tick" x="352.0" y="177" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="164"/><text class="bench-tick" x="430.0" y="177" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="164"/><text class="bench-tick" x="508.0" y="177" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 250.1 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 250.1 µs</text></g><g><title>Open3D: 15.09 ms, 60x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="216.9" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="26.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="38.0" text-anchor="end">Open3D</text><text class="bench-value" x="417.9" y="38.0">60x · 15.09 ms</text></g><g><title>PyVista: 16.65 ms, 67x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="220.2" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="51.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="58.0" text-anchor="end">PyVista</text><text class="bench-value" x="421.2" y="58.0">67x · 16.65 ms</text></g><g><title>MeshLib: 20.90 ms, 84x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="227.9" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="67.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">MeshLib</text><text class="bench-value" x="428.9" y="78.0">84x · 20.90 ms</text></g><g><title>libigl: 30.24 ms, 121x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="240.4" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="441.4" y="98.0">121x · 30.24 ms</text></g><g><title>trimesh: 46.90 ms, 188x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="109.0" width="255.3" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="110.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="118.0" text-anchor="end">trimesh</text><text class="bench-value" x="456.3" y="118.0">188x · 46.90 ms</text></g><g><title>manifold3d: 56.27 ms, 225x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="129.0" width="261.5" height="10"/><text class="bench-label" x="166" y="138.0" text-anchor="end">manifold3d</text><text class="bench-value" x="462.5" y="138.0">225x · 56.27 ms</text></g><g><title>MeshLab: 210.88 ms, 843x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="149.0" width="306.2" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="145.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="158.0" text-anchor="end">MeshLab</text><text class="bench-value" x="507.2" y="158.0">843x · 210.88 ms</text></g></svg>
<figcaption>sphere_med (81 920 faces) · epsilon=0.0 · time relative to ordito, log scale · [all repair benchmarks](repair.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 250.1 µs | 1x |
    | Open3D | 15.09 ms | 60x |
    | PyVista | 16.65 ms | 67x |
    | MeshLib | 20.90 ms | 84x |
    | libigl | 30.24 ms | 121x |
    | trimesh | 46.90 ms | 188x |
    | manifold3d | 56.27 ms | 225x |
    | MeshLab | 210.88 ms | 843x |
<!-- /bench:cell test_repair/remove_duplicated_vertices -->

### Repair: consistent winding

Re-orienting every face to agree with its neighbours, a whole-mesh propagation.

<!-- bench:cell test_repair/make_winding_consistent -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="162" viewBox="0 0 640 162" role="img" aria-label="make_winding_consistent on sphere_med (81 920 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="144"/><text class="bench-tick" x="196.0" y="157" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="144"/><text class="bench-tick" x="274.0" y="157" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="144"/><text class="bench-tick" x="352.0" y="157" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="144"/><text class="bench-tick" x="430.0" y="157" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="144"/><text class="bench-tick" x="508.0" y="157" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 129.9 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 129.9 µs</text></g><g><title>MeshLib: 6.31 ms, 49x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="209.5" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="410.5" y="38.0">49x · 6.31 ms</text></g><g><title>PyVista: 14.76 ms, 114x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="238.3" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="51.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="58.0" text-anchor="end">PyVista</text><text class="bench-value" x="439.3" y="58.0">114x · 14.76 ms</text></g><g><title>trimesh: 16.49 ms, 127x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="242.1" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="70.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="78.0" text-anchor="end">trimesh</text><text class="bench-value" x="443.1" y="78.0">127x · 16.49 ms</text></g><g><title>libigl: 35.13 ms, 271x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="267.7" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="468.7" y="98.0">271x · 35.13 ms</text></g><g><title>MeshLab: 50.13 ms, 386x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="109.0" width="279.8" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="105.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="118.0" text-anchor="end">MeshLab</text><text class="bench-value" x="480.8" y="118.0">386x · 50.13 ms</text></g><g><title>Open3D: 90.67 ms, 698x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="129.0" width="299.8" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="126.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="138.0" text-anchor="end">Open3D</text><text class="bench-value" x="500.8" y="138.0">698x · 90.67 ms</text></g></svg>
<figcaption>sphere_med (81 920 faces) · time relative to ordito, log scale · [all repair benchmarks](repair.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 129.9 µs | 1x |
    | MeshLib | 6.31 ms | 49x |
    | PyVista | 14.76 ms | 114x |
    | trimesh | 16.49 ms | 127x |
    | libigl | 35.13 ms | 271x |
    | MeshLab | 50.13 ms | 386x |
    | Open3D | 90.67 ms | 698x |
<!-- /bench:cell test_repair/make_winding_consistent -->

### Connected components

<!-- bench:cell test_adjacency/face_connected_component_labels -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="face_connected_component_labels on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="258.4" y1="0" x2="258.4" y2="104"/><text class="bench-tick" x="258.4" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="320.8" y1="0" x2="320.8" y2="104"/><text class="bench-tick" x="320.8" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="104"/><text class="bench-tick" x="383.2" y="117" text-anchor="middle">100x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="104"/><text class="bench-tick" x="445.6" y="117" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">10000x</text><g><title>ordito (CUDA): 237.8 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="62.4" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="263.4" y="18.0">1x · 237.8 µs</text></g><g><title>MeshLib: 19.93 ms, 84x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="182.4" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="383.4" y="38.0">84x · 19.93 ms</text></g><g><title>PyVista: 282.69 ms, 1189x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="254.3" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="51.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="58.0" text-anchor="end">PyVista</text><text class="bench-value" x="455.3" y="58.0">1189x · 282.69 ms</text></g><g><title>libigl: 405.56 ms, 1706x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="264.1" height="10"/><text class="bench-label" x="166" y="78.0" text-anchor="end">libigl</text><text class="bench-value" x="465.1" y="78.0">1706x · 405.56 ms</text></g><g><title>Open3D: 942.26 ms, 3963x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="286.9" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="86.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="98.0" text-anchor="end">Open3D</text><text class="bench-value" x="487.9" y="98.0">3963x · 942.26 ms</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · [all adjacency benchmarks](adjacency.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 237.8 µs | 1x |
    | MeshLib | 19.93 ms | 84x |
    | PyVista | 282.69 ms | 1189x |
    | libigl | 405.56 ms | 1706x |
    | Open3D | 942.26 ms | 3963x |
<!-- /bench:cell test_adjacency/face_connected_component_labels -->

### Unique edges

The undirected edge list, the first step of most topology code.

<!-- bench:cell test_edges/edges_unique -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="edges_unique on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="274.0" y1="0" x2="274.0" y2="104"/><text class="bench-tick" x="274.0" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="352.0" y1="0" x2="352.0" y2="104"/><text class="bench-tick" x="352.0" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="430.0" y1="0" x2="430.0" y2="104"/><text class="bench-tick" x="430.0" y="117" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">1000x</text><g><title>ordito (CUDA): 464.4 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="78.0" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="279.0" y="18.0">1x · 464.4 µs</text></g><g><title>PyTorch3D (CUDA): 3.55 ms, 7.6x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="146.9" height="10"/><image class="bench-logo bench-logo-pytorch3d" href="../assets/logos/pytorch3d.png" x="173.0" y="25.0" width="15.9" height="18.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">PyTorch3D (CUDA)</text><text class="bench-value" x="347.9" y="38.0">7.6x · 3.55 ms</text></g><g><title>trimesh: 242.22 ms, 522x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="289.9" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="50.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="58.0" text-anchor="end">trimesh</text><text class="bench-value" x="490.9" y="58.0">522x · 242.22 ms</text></g><g><title>PyVista: 269.82 ms, 581x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="293.6" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="71.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">PyVista</text><text class="bench-value" x="494.6" y="78.0">581x · 269.82 ms</text></g><g><title>libigl: 327.63 ms, 705x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="300.2" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="501.2" y="98.0">705x · 327.63 ms</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · [all edges benchmarks](edges.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 464.4 µs | 1x |
    | PyTorch3D (CUDA) | 3.55 ms | 7.6x |
    | trimesh | 242.22 ms | 522x |
    | PyVista | 269.82 ms | 581x |
    | libigl | 327.63 ms | 705x |
<!-- /bench:cell test_edges/edges_unique -->

### Taubin smoothing

<!-- bench:cell test_smoothing/filter_taubin -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="102" viewBox="0 0 640 102" role="img" aria-label="filter_taubin on dragon (871 414 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="84"/><text class="bench-tick" x="196.0" y="97" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="258.4" y1="0" x2="258.4" y2="84"/><text class="bench-tick" x="258.4" y="97" text-anchor="middle">1x</text><line class="bench-grid" x1="320.8" y1="0" x2="320.8" y2="84"/><text class="bench-tick" x="320.8" y="97" text-anchor="middle">10x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="84"/><text class="bench-tick" x="383.2" y="97" text-anchor="middle">100x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="84"/><text class="bench-tick" x="445.6" y="97" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="84"/><text class="bench-tick" x="508.0" y="97" text-anchor="middle">10000x</text><g><title>ordito (CUDA): 571.9 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="62.4" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="263.4" y="18.0">1x · 571.9 µs</text></g><g><title>trimesh: 203.26 ms, 355x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="221.6" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="30.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="38.0" text-anchor="end">trimesh</text><text class="bench-value" x="422.6" y="38.0">355x · 203.26 ms</text></g><g><title>Open3D: 298.67 ms, 522x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="232.0" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="46.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="58.0" text-anchor="end">Open3D</text><text class="bench-value" x="433.0" y="58.0">522x · 298.67 ms</text></g><g><title>MeshLab: 836.49 ms, 1463x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="259.9" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="65.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">MeshLab</text><text class="bench-value" x="460.9" y="78.0">1463x · 836.49 ms</text></g></svg>
<figcaption>dragon (871 414 faces) · time relative to ordito, log scale · [all smoothing benchmarks](smoothing.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 571.9 µs | 1x |
    | trimesh | 203.26 ms | 355x |
    | Open3D | 298.67 ms | 522x |
    | MeshLab | 836.49 ms | 1463x |
<!-- /bench:cell test_smoothing/filter_taubin -->

### Voxelizing a mesh

<!-- bench:cell test_voxels/voxelize_mesh -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="122" viewBox="0 0 640 122" role="img" aria-label="voxelize_mesh on dragon (871 414 faces) · divisor=64"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="104"/><text class="bench-tick" x="196.0" y="117" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="258.4" y1="0" x2="258.4" y2="104"/><text class="bench-tick" x="258.4" y="117" text-anchor="middle">1x</text><line class="bench-grid" x1="320.8" y1="0" x2="320.8" y2="104"/><text class="bench-tick" x="320.8" y="117" text-anchor="middle">10x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="104"/><text class="bench-tick" x="383.2" y="117" text-anchor="middle">100x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="104"/><text class="bench-tick" x="445.6" y="117" text-anchor="middle">1000x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="104"/><text class="bench-tick" x="508.0" y="117" text-anchor="middle">10000x</text><g><title>ordito (CUDA): 405.1 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="9.0" width="62.4" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="5.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="263.4" y="18.0">1x · 405.1 µs</text></g><g><title>MeshLib: 105.41 ms, 260x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="29.0" width="213.1" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="27.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end">MeshLib</text><text class="bench-value" x="414.1" y="38.0">260x · 105.41 ms</text></g><g><title>Open3D: 156.97 ms, 387x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="223.9" height="10"/><image class="bench-logo bench-logo-open3d" href="../assets/logos/open3d.png" x="172.0" y="46.2" width="18.0" height="15.6"/><text class="bench-label" x="166" y="58.0" text-anchor="end">Open3D</text><text class="bench-value" x="424.9" y="58.0">387x · 156.97 ms</text></g><g><title>PyVista: 277.93 ms, 686x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="239.4" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="71.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">PyVista</text><text class="bench-value" x="440.4" y="78.0">686x · 277.93 ms</text></g><g><title>trimesh: 669.81 ms, 1653x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="263.2" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="90.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="98.0" text-anchor="end">trimesh</text><text class="bench-value" x="464.2" y="98.0">1653x · 669.81 ms</text></g></svg>
<figcaption>dragon (871 414 faces) · divisor=64 · time relative to ordito, log scale · [all voxels benchmarks](voxels.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | ordito (CUDA) | 405.1 µs | 1x |
    | MeshLib | 105.41 ms | 260x |
    | Open3D | 156.97 ms | 387x |
    | PyVista | 277.93 ms | 686x |
    | trimesh | 669.81 ms | 1653x |
<!-- /bench:cell test_voxels/voxelize_mesh -->

### Boundary edges, a loss

Listing the edges on a mesh's boundary is a single pass that serial C++ finishes in less time than
a GPU round trip takes. ordito loses this one, as it does most operations whose whole cost is a few
tens of microseconds; the module pages show the rest.

<!-- bench:cell test_boundary/boundary_edges -->
<figure class="bench-figure">
<svg class="bench-chart" width="640" height="142" viewBox="0 0 640 142" role="img" aria-label="boundary_edges on rim_long (131 072 faces)"><line class="bench-grid" x1="196.0" y1="0" x2="196.0" y2="124"/><text class="bench-tick" x="196.0" y="137" text-anchor="middle">0.01x</text><line class="bench-grid" x1="258.4" y1="0" x2="258.4" y2="124"/><text class="bench-tick" x="258.4" y="137" text-anchor="middle">0.1x</text><line class="bench-baseline" x1="320.8" y1="0" x2="320.8" y2="124"/><text class="bench-tick" x="320.8" y="137" text-anchor="middle">1x</text><line class="bench-grid" x1="383.2" y1="0" x2="383.2" y2="124"/><text class="bench-tick" x="383.2" y="137" text-anchor="middle">10x</text><line class="bench-grid" x1="445.6" y1="0" x2="445.6" y2="124"/><text class="bench-tick" x="445.6" y="137" text-anchor="middle">100x</text><line class="bench-grid" x1="508.0" y1="0" x2="508.0" y2="124"/><text class="bench-tick" x="508.0" y="137" text-anchor="middle">1000x</text><g><title>MeshLib: 55.5 µs, 0.30x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="9.0" width="92.2" height="10"/><image class="bench-logo bench-logo-meshlib" href="../assets/logos/meshlib.png" x="172.0" y="7.5" width="18.0" height="13.0"/><text class="bench-label" x="166" y="18.0" text-anchor="end">MeshLib</text><text class="bench-value" x="293.2" y="18.0">0.30x · 55.5 µs</text></g><g><title>ordito (CUDA): 184.4 µs, 1x ordito&#x27;s time</title><rect class="bench-subject" x="196" y="29.0" width="124.8" height="10"/><image class="bench-logo bench-logo-ordito" href="../assets/logos/ordito.png" x="172.4" y="25.0" width="17.2" height="18.0"/><text class="bench-label" x="166" y="38.0" text-anchor="end" font-weight="600">ordito (CUDA)</text><text class="bench-value" x="325.8" y="38.0">1x · 184.4 µs</text></g><g><title>trimesh: 17.99 ms, 98x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="49.0" width="248.9" height="10"/><image class="bench-logo bench-logo-trimesh" href="../assets/logos/trimesh.png" x="172.0" y="50.2" width="18.0" height="7.7"/><text class="bench-label" x="166" y="58.0" text-anchor="end">trimesh</text><text class="bench-value" x="449.9" y="58.0">98x · 17.99 ms</text></g><g><title>MeshLab: 41.15 ms, 223x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="69.0" width="271.3" height="10"/><image class="bench-logo bench-logo-meshlab" href="../assets/logos/meshlab.png" x="172.0" y="65.0" width="18.0" height="18.0"/><text class="bench-label" x="166" y="78.0" text-anchor="end">MeshLab</text><text class="bench-value" x="472.3" y="78.0">223x · 41.15 ms</text></g><g><title>libigl: 41.38 ms, 224x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="89.0" width="271.5" height="10"/><text class="bench-label" x="166" y="98.0" text-anchor="end">libigl</text><text class="bench-value" x="472.5" y="98.0">224x · 41.38 ms</text></g><g><title>PyVista: 55.69 ms, 302x ordito&#x27;s time</title><rect class="bench-reference" x="196" y="109.0" width="279.5" height="10"/><image class="bench-logo bench-logo-pyvista" href="../assets/logos/pyvista.png" x="172.0" y="111.0" width="18.0" height="6.0"/><text class="bench-label" x="166" y="118.0" text-anchor="end">PyVista</text><text class="bench-value" x="480.5" y="118.0">302x · 55.69 ms</text></g></svg>
<figcaption>rim_long (131 072 faces) · time relative to ordito, log scale · [all boundary benchmarks](boundary.md)</figcaption>
</figure>

??? note "Values"

    | Library | Median | Relative to ordito |
    |---|---|---|
    | MeshLib | 55.5 µs | 0.30x |
    | ordito (CUDA) | 184.4 µs | 1x |
    | trimesh | 17.99 ms | 98x |
    | MeshLab | 41.15 ms | 223x |
    | libigl | 41.38 ms | 224x |
    | PyVista | 55.69 ms | 302x |
<!-- /bench:cell test_boundary/boundary_edges -->

## Reproduce

The suite lives in [`benchmarks/`](https://github.com/lucagrementieri/ordito/tree/main/benchmarks);
its README describes the inputs and every comparison in detail. It needs Linux, an NVIDIA GPU and
the CUDA toolkit:

```bash
git clone https://github.com/lucagrementieri/ordito
cd ordito
uv sync --group bench --no-install-package pytorch3d
uv sync --group bench

mkdir -p results
for f in benchmarks/test_*.py; do
  uv run pytest "$f" --device=cuda --bench-all-libs \
    --benchmark-json="results/$(basename "$f" .py).json" -q
done

uv run python -m benchmarks.tools.render_docs results
```

The last command redraws every chart on this page and on the module pages from your own run.
Absolute times depend on the hardware; the ratios are what carries over.

A ratio holds only for the library, the input and the hardware it was measured on: besides its
size, a mesh's number of components, boundary length and triangle shapes move it. A few functions
have little parallel work at realistic sizes (a sequential pass over one small boundary loop), and
a fast single-threaded C++ implementation beats them; the module pages show those cases beside
the others.
