# The maths

Each section names the file that does the work.

## 1. Describing camera motion (`motion.py`)

A small change of view between two frames is modelled as a **similarity transform** about the
frame centre: a shift $(d_x, d_y)$, a rotation $a$ and a scale $e^s$.

```math
x' = e^{s}\begin{pmatrix}\cos a & -\sin a\\ \sin a & \cos a\end{pmatrix}x + \begin{pmatrix}d_x\\ d_y\end{pmatrix}
```

Positions are measured from the centre and divided by half the frame diagonal. A corner is then
at distance 1, so a change of 0.01 in any of the four numbers $(d_x, d_y, a, s)$ moves a corner
by about the same amount. That lets the later stages treat them alike, at any resolution.

## 2. Measuring it (`motion.py`)

**Points.** Corners are found with the Shi-Tomasi test. Around a pixel, the brightness gradients
$I_x, I_y$ give the matrix

```math
M = \sum \begin{pmatrix}I_x^2 & I_x I_y\\ I_x I_y & I_y^2\end{pmatrix}
```

A point can be followed reliably only if the smaller eigenvalue of $M$ is large, meaning the
picture changes in every direction. About 300 points are spread over a 4 x 6 grid, so one busy
object cannot take them all.

**Tracking.** Lucas-Kanade assumes a small patch keeps its brightness and finds its
displacement $v$ from $M v = -\sum (I_x, I_y)^T I_t$, starting on a shrunken picture and refining.
Each point is tracked forwards, then backwards. If it does not return to within half a pixel,
it is dropped.

**Agreement.** Some points sit on moving people or are simply wrong. RANSAC tries many small
random subsets, keeps the similarity that most points agree with (within 1 pixel) and refines
it on those points. If few agree, a looser fit is tried, then ORB feature matching. If that
fails too, a changed brightness histogram means a scene cut; otherwise the motion is filled in
from neighbouring frames. OpenCV seeds RANSAC the same way every time, so results repeat.

## 3. Smoothing the path (`path.py`)

Adding up the frame-to-frame motions gives the **measured path** $c_t$. We look for corrections
$d_t$ that make the new path $p_t = c_t + d_t$ smooth:

```math
\min_d\; \tfrac12\Big(\sum_t w_t \lVert d_t\rVert^2 + b\,\lVert D_2\,p\rVert^2 + g\,\lVert D_3\,p\rVert^2\Big)
\qquad\text{subject to}\quad G\,d_t \le m
```

$D_2$ and $D_3$ are second and third differences: the camera's acceleration and jerk.
**Speed is not penalised.** A pan, tilt or orbit at constant speed has $D_2 p = 0$, costs
nothing, and passes through without lag. The whole path is known in advance, so the smoother
looks ahead as well as back.

### What the strength setting means

Without the limits, and with $w = 1$, a motion of angular frequency $f$ (radians per frame) has
$\lVert D_k p\rVert \approx f^k \lVert p\rVert$. Setting the derivative to zero gives

```math
p = \frac{1}{1 + b f^4 + g f^6}\; c
```

This is a low-pass filter. We choose $b = \tfrac12 f_c^{-4}$ and $g = \tfrac12 f_c^{-6}$, so the factor
is exactly $\tfrac12$ at the cutoff $f_c$. Slower movement is kept and faster movement removed.
Strength $S$ from 0 to 100 sets the cutoff in hertz:

```math
\text{cutoff} = 1.5\,(0.1/1.5)^{S/100}
```

Strength 50 is 0.39 Hz: movements that take longer than about 2.6 seconds are mostly kept.
Because the frame rate is part of $f$, a setting means the same at 24 and at 240 fps.

### Sudden knocks

Squared costs would let one violent jolt bend the path around it. Frames that need a large
correction therefore count less: $w_t = 1/\sqrt{1 + (|d_t|/0.03)^2}$, updated over four rounds.

### The crop limit

Moving a frame uncovers its edges, so the output is a slightly enlarged window. An output corner
$x$ comes from about $x - (d_x, d_y) - s x + a\,(x_2, -x_1)$ in the source, which must lie inside the frame.
For four corners and two axes, that is eight linear conditions on $d_t$: the rows of $G$.

A ninth condition stops a correction from adding zoom of its own. It matters: zooming in always makes
room at the edges, so without it a camera walking forward would be "steadied" by an ever
larger zoom.

First the problem is solved without limits, and the smallest constant zoom that hides the edges
is found. Only if that zoom exceeds the user's limit is the constrained problem solved, at the
limit. Smoothness then gives way instead of black borders appearing. A final exact check
of every frame shrinks any correction that still falls short.

### Solving it

This is a convex quadratic problem, so any minimum is the global one. It is solved with an
**interior point method** (Mehrotra's predictor and corrector). Write the remaining room as
$r = m - G d > 0$, with a force $v > 0$ pushing back from each limit. Newton steps drive every product
$r v$ to zero while keeping both positive. Each step solves

```math
\Big(H + G^T\,\mathrm{diag}(v/r)\,G\Big)\,\Delta d = \text{right-hand side},\qquad H = \mathrm{diag}(w) + b\,D_2^T D_2 + g\,D_3^T D_3
```

$H$ links a frame only to the three before and after it. The matrix is therefore banded, and its
Cholesky factorisation takes time and memory proportional to the number of frames.

### Composing exactly

Adding the four numbers is only approximately the same as composing transforms. After each round,
the corrected motion is recomputed with real matrix products,
$T(d_t)\,S_t\,T(d_{t-1})^{-1}$, and the problem is solved again from there. Four rounds are used.

## 4. Drawing the frames (`warp.py`)

The correction and the zoom are multiplied into one matrix, so every frame is resampled only
once (bicubic for brightness, bilinear for colour). Resampling twice would blur more. Colour is
stored at half resolution with its samples at luma position $(2i,\, 2j + \tfrac12)$, so its matrix is
adjusted for that offset; otherwise colours would drift from edges.

## 5. Quality mode (`local.py`)

One transform per frame cannot fix effects that differ across the picture. Three are measured
from the tracked points.

### Rolling shutter

Most cameras expose rows one after another. If reading a frame takes the fraction $\rho$ of a
frame interval, a point at relative height $h \in [-\tfrac12, \tfrac12]$ is displaced by $\rho\,h\,u_t$,
where $u_t$ is the image velocity there. Between two frames that leaves

```math
\rho\,h\,(u_t - u_{t-1})
```

This grows with **acceleration**. Parallax grows with velocity instead, which is how the two are
told apart. One $\rho$ is fitted by least squares to the whole clip, after removing everything a
similarity or perspective change could explain. It is used only if it is more than 8
standard errors from zero and is physically plausible. Columns are tested too, for phones held
upright. Velocity is the slope of a cubic spline through the path: averaging
neighbouring steps would underestimate fast shake and so overestimate $\rho$.

### Perspective

A **homography** (8 numbers) describes a camera that turns, or a flat scene. More freedom also
means more ways to be wrong, so it is used only for frame pairs where it cuts the
error to 70% or less of the similarity's.

### Parallax

Near things move more than far things. What still remains is averaged around each vertex of a
16 x 9 mesh, with Gaussian weights for distance. A robust weight $1/(1 + e^2/\sigma^2)^2$ makes points
that disagree, such as a passer-by, count for almost nothing. With few points nearby, the vertex
falls back to the main motion.

The perspective and parallax parts are added up over time at each vertex and smoothed with the same
filter as the main path. Only the fast part is removed, so natural, slow parallax stays.

## 6. Measuring success (`metrics.py`)

- **Shake:** the camera path, high-pass filtered at 0.7 Hz without delay, as a root mean square in pixels.
- **Regional shake:** the same in each cell of a 4 x 3 grid, so wobble in one area counts.
- **Acceleration and jerk:** the second and third differences of the path.
- **Residual motion:** the output is tracked again and compared with the plan.
- **ITF:** mean PSNR between neighbouring frames, $10\log_{10}(255^2/\mathrm{MSE})$.

## 7. What this cannot do

- Motion blur is already in the pixels. Steadying the picture makes it easier to notice.
- Without a gyroscope or a depth map, rolling shutter and parallax are estimates.
- Nothing is invented to fill the edges, so stronger stabilization needs more crop.
- If a large moving object fills the view, its motion can be mistaken for the camera's.

## References

- B. Lucas, T. Kanade, "An Iterative Image Registration Technique", IJCAI 1981.
- J. Shi, C. Tomasi, "Good Features to Track", CVPR 1994.
- M. Fischler, R. Bolles, "Random Sample Consensus", Communications of the ACM, 1981.
- S. Mehrotra, "On the Implementation of a Primal-Dual Interior Point Method", SIAM Journal on
  Optimization, 1992.
- M. Grundmann, V. Kwatra, I. Essa, "Auto-Directed Video Stabilization with Robust L1 Optimal
  Camera Paths", CVPR 2011.
- S. Liu, L. Yuan, P. Tan, J. Sun, "Bundled Camera Paths for Video Stabilization", SIGGRAPH 2013.
