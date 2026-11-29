import numpy as np
import cv2
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def _compute_hog(gray_64: np.ndarray, cell_size: int = 8, nbins: int = 9) -> np.ndarray:
    """Compute 64x64 HOG descriptor (8x8 cells, 2x2 L2-normalized blocks, 9 unsigned bins)."""
    img_f = gray_64.astype(np.float32) / 255.0
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    bins = np.clip((ang / (180.0 / nbins)).astype(np.int32), 0, nbins - 1)

    grid = gray_64.shape[0] // cell_size
    b_cells = bins.reshape(grid, cell_size, grid, cell_size).transpose(0, 2, 1, 3).reshape(grid, grid, -1)
    m_cells = mag.reshape(grid, cell_size, grid, cell_size).transpose(0, 2, 1, 3).reshape(grid, grid, -1)
    cell_hists = np.zeros((grid, grid, nbins), dtype=np.float32)
    for k in range(nbins):
        cell_hists[:, :, k] = np.sum(m_cells * (b_cells == k), axis=2)

    blocks = np.concatenate([
        cell_hists[:-1, :-1],
        cell_hists[:-1, 1:],
        cell_hists[1:, :-1],
        cell_hists[1:, 1:],
    ], axis=2).reshape((grid - 1) * (grid - 1), -1)
    norms = np.sqrt(np.sum(blocks ** 2, axis=1, keepdims=True) + 1e-6)
    return (blocks / norms).ravel()


def _extract_frame_features(gray_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract HOG vector and regional eye/mouth intensity stats for one frame."""
    resized = cv2.resize(gray_img, (64, 64))
    hog_vec = _compute_hog(resized)

    eye_region = resized[14:32, 16:48]
    mouth_region = resized[36:56, 18:46]
    region_stats = np.array([
        np.mean(eye_region), np.std(eye_region),
        np.mean(mouth_region), np.std(mouth_region),
        np.mean(mouth_region) - np.mean(eye_region),
    ], dtype=np.float32)

    return hog_vec, region_stats


def load_face_video(filepath: str, target_frames: int = 16) -> np.ndarray:
    """Read a video file and uniformly sample target_frames grayscale frames."""
    cap = cv2.VideoCapture(filepath)
    raw_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        raw_frames.append(gray)
    cap.release()

    if not raw_frames:
        raise ValueError("No readable video frames found.")

    indices = np.linspace(0, len(raw_frames) - 1, target_frames, dtype=int)
    return np.stack([raw_frames[i] for i in indices], axis=0)


def extract_face_features(face_input: np.ndarray) -> np.ndarray:
    """Extract spatiotemporal HOG + temporal eye/mouth dynamics from a video sequence (T, H, W)."""
    if face_input.ndim == 2:
        frames = face_input[np.newaxis, ...]
    else:
        frames = face_input

    hogs, regions = [], []
    for frame in frames:
        hog_vec, region_stats = _extract_frame_features(frame)
        hogs.append(hog_vec)
        regions.append(region_stats)

    hogs = np.stack(hogs, axis=0)        # (T, 1764)
    regions = np.stack(regions, axis=0)  # (T, 5)

    hog_mean = np.mean(hogs, axis=0)
    hog_std = np.std(hogs, axis=0)
    region_mean = np.mean(regions, axis=0)
    region_std = np.std(regions, axis=0)
    if len(regions) > 1:
        region_vel = np.mean(np.abs(np.diff(regions, axis=0)), axis=0)
        pixel_motion = float(np.mean(np.abs(np.diff(frames.astype(np.float32), axis=0))))
    else:
        region_vel = np.zeros_like(region_mean)
        pixel_motion = 0.0

    return np.concatenate([
        hog_mean,
        hog_std,
        region_mean,
        region_std,
        region_vel,
        np.array([pixel_motion], dtype=np.float32),
    ])


def build_face_model():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=0.8,
            early_stopping=True,
            n_iter_no_change=15,
            max_iter=400,
            random_state=42,
        )
    )
