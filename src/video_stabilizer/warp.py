"""Apply one correction to an NV12 frame (full-size luma, half-size interleaved chroma)."""
from __future__ import annotations

import cv2
import numpy as np

# Chroma sample (i, j) sits at luma position (2i, 2j + 0.5): the usual 4:2:0 layout.
_CHROMA_TO_LUMA = np.array([[2, 0, 0], [0, 2, 0.5], [0, 0, 1]], float)
_LUMA_TO_CHROMA = np.linalg.inv(_CHROMA_TO_LUMA)
_PAD = 4


def split(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, w = frame.shape
    h = rows * 2 // 3
    return frame[:h], frame[h:].reshape(h // 2, w // 2, 2)


def warp(frame: np.ndarray, matrix: np.ndarray,
         opencl: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """`matrix` maps source to output pixels. Zoom and correction share one resampling."""
    luma, chroma = split(frame)
    if np.allclose(matrix, np.eye(3), atol=1e-9):
        return luma, chroma
    inner = _LUMA_TO_CHROMA @ matrix @ _CHROMA_TO_LUMA
    h, w = luma.shape
    if opencl:
        a = _warp_opencl(luma, matrix, cv2.INTER_CUBIC)
        b = _warp_opencl(chroma, inner, cv2.INTER_LINEAR)
        return a.get(), b.get()  # both are queued before waiting for either
    return (cv2.warpAffine(luma, matrix[:2], (w, h), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE),
            cv2.warpAffine(chroma, inner[:2], (w // 2, h // 2), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE))


def _sample_mesh(mesh: np.ndarray, x: np.ndarray, y: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear mesh displacement at luma positions (x, y)."""
    rows, cols = mesh.shape[0] - 1, mesh.shape[1] - 1
    u = np.clip(x / (w - 1), 0, 1) * cols
    v = np.clip(y / (h - 1), 0, 1) * rows
    j, i = np.minimum(u.astype(int), cols - 1), np.minimum(v.astype(int), rows - 1)
    u, v = (u - j)[..., None], (v - i)[..., None]
    return ((mesh[i, j] * (1 - u) + mesh[i, j + 1] * u) * (1 - v)
            + (mesh[i + 1, j] * (1 - u) + mesh[i + 1, j + 1] * u) * v)


def _mesh_maps(inverse: np.ndarray, mesh: np.ndarray, w: int, h: int,
               chroma: bool) -> tuple[np.ndarray, np.ndarray]:
    """Source position of every output pixel: computed every 16 pixels, linear in between."""
    pw, ph = (w // 2, h // 2) if chroma else (w, h)
    step = 8 if chroma else 16
    cols, rows = -(-pw // step), -(-ph // step)
    # Node centres line up with cv2.resize; one extra node per side avoids edge clamping.
    x, y = np.meshgrid((np.arange(-1, cols + 1) + 0.5) * step - 0.5,
                       (np.arange(-1, rows + 1) + 0.5) * step - 0.5)
    if chroma:
        x, y = 2 * x, 2 * y + 0.5
    sx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
    sy = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
    move = _sample_mesh(mesh, sx, sy, w, h)
    sx, sy = sx - move[..., 0], sy - move[..., 1]
    if chroma:
        sx, sy = sx / 2, (sy - 0.5) / 2
    full = ((cols + 2) * step, (rows + 2) * step)
    return tuple(cv2.resize(m.astype(np.float32), full, interpolation=cv2.INTER_LINEAR)
                 [step:step + ph, step:step + pw] for m in (sx, sy))


def warp_mesh(frame: np.ndarray, matrix: np.ndarray,
              mesh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move each part of the source by `mesh` (pixels at each vertex), then apply `matrix`."""
    luma, chroma = split(frame)
    h, w = luma.shape
    inverse = np.linalg.inv(matrix)
    return (cv2.remap(luma, *_mesh_maps(inverse, mesh, w, h, False), cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE),
            cv2.remap(chroma, *_mesh_maps(inverse, mesh, w, h, True), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE))


def _warp_opencl(plane: np.ndarray, matrix: np.ndarray, flags: int) -> cv2.UMat:
    """OpenCV's OpenCL warp only knows constant borders; with any other it silently runs on
    the CPU. Repeating the edge pixels first gives the interpolation the same neighbours."""
    h, w = plane.shape[:2]
    padded = cv2.copyMakeBorder(cv2.UMat(plane), _PAD, _PAD, _PAD, _PAD, cv2.BORDER_REPLICATE)
    m = matrix[:2].copy()
    m[:, 2] -= m[:, :2] @ (_PAD, _PAD)
    return cv2.warpAffine(padded, m, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT)


class Warper:
    """Warps on the GPU through OpenCL when there is one and it gives correct pictures.

    The choice never depends on timing: CPU and GPU differ by tiny rounding amounts, so a
    speed test could make two runs of the same job give different output.
    """

    def __init__(self, width: int, height: int, allow_gpu: bool = True):
        self.opencl = allow_gpu and self._opencl_works(width, height)

    @property
    def name(self) -> str:
        return f"OpenCL ({cv2.ocl.Device_getDefault().name()})" if self.opencl else "CPU"

    @staticmethod
    def _opencl_works(w: int, h: int) -> bool:
        try:
            if not (cv2.ocl.haveOpenCL() and cv2.ocl.useOpenCL()):
                return False
            # OpenCL can also run on the CPU, which would only be slower.
            if not cv2.ocl.Device_getDefault().type() & cv2.ocl.Device_TYPE_GPU:
                return False
            small = np.random.default_rng(0).integers(0, 256, (h // 16 + 1, w // 16 + 1), np.uint8)
            frame = cv2.resize(small, (w, h * 3 // 2), interpolation=cv2.INTER_CUBIC)
            matrix = np.array([[1.05, 0.01, -9.3], [-0.01, 1.05, -7.7], [0, 0, 1]])
            return all(cv2.norm(x, y, cv2.NORM_L1) / x.size < 0.5
                       for x, y in zip(warp(frame, matrix), warp(frame, matrix, True)))
        except cv2.error:
            return False

    def __call__(self, frame: np.ndarray, matrix: np.ndarray,
                 mesh: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if mesh is not None:  # OpenCV has no OpenCL version of a bicubic mesh warp
            return warp_mesh(frame, matrix, mesh)
        if self.opencl:
            try:
                return warp(frame, matrix, True)
            except cv2.error:  # for example, out of GPU memory: finish on the CPU
                self.opencl = False
        return warp(frame, matrix)
