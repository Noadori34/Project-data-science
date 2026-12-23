from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kidney.data import parse_label

OUT_DIR = ROOT / "results/attention_targets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONTRACT_PATH = ROOT / "results/external_database_and_sonobase/dataset_contract_v1.csv"
CROPS_PATH = ROOT / "results/eda/oof_crop_iou_stats.csv"

IMG_SIZE = 224
GRID_SIZE = 14
PATCH_SIZE = IMG_SIZE // GRID_SIZE  # 16 px


def normalize_sum1(arr: np.ndarray) -> np.ndarray:
    arr = np.maximum(arr.astype(np.float32), 0.0)
    s = float(arr.sum())
    return arr / s if s > 0 else arr


def build_K_map(kidney_mask_full: np.ndarray, crop_box) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    H, W = kidney_mask_full.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)

    cropped = kidney_mask_full[y0:y1, x0:x1].astype(np.uint8) * 255
    if cropped.size == 0:
        return np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    m224 = (np.asarray(Image.fromarray(cropped).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 0).astype(np.float32)
    k14 = m224.reshape(GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE).mean(axis=(1, 3))
    k14 = gaussian_filter(k14, sigma=0.8)
    return normalize_sum1(k14)


def build_P_map(boxes_xywh, crop_box, full_shape) -> tuple[np.ndarray, int]:
    x0, y0, x1, y1 = [float(v) for v in crop_box]
    H, W = full_shape
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(W), x1), min(float(H), y1)
    cw, ch = max(x1 - x0, 1.0), max(y1 - y0, 1.0)

    centers = (np.arange(GRID_SIZE, dtype=np.float32) + 0.5) * PATCH_SIZE
    yy, xx = np.meshgrid(centers, centers, indexing="ij")

    lesion_maps = []
    for box in boxes_xywh:
        bx, by, bw, bh = [float(v) for v in box[:4]]
        if bw <= 0 or bh <= 0:
            continue
        lx0 = max(bx, x0) - x0
        ly0 = max(by, y0) - y0
        lx1 = min(bx + bw, x1) - x0
        ly1 = min(by + bh, y1) - y0
        if lx1 <= lx0 or ly1 <= ly0:
            continue

        sx, sy = IMG_SIZE / cw, IMG_SIZE / ch
        cx = ((lx0 + lx1) * 0.5) * sx
        cy = ((ly0 + ly1) * 0.5) * sy
        w224 = (lx1 - lx0) * sx
        h224 = (ly1 - ly0) * sy

        sigma_x = max(w224 / 4.0, 1e-3)
        sigma_y = max(h224 / 4.0, 1e-3)

        g = np.exp(-0.5 * (((xx - cx) ** 2) / (sigma_x ** 2) + ((yy - cy) ** 2) / (sigma_y ** 2)))
        g = normalize_sum1(g)
        if g.sum() > 0:
            lesion_maps.append(g)

    if not lesion_maps:
        return np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32), 0

    P = np.mean(np.stack(lesion_maps, axis=0), axis=0)
    return normalize_sum1(P), len(lesion_maps)


def main():
    contract = pd.read_csv(CONTRACT_PATH, dtype={"filename": str, "image_id": str, "group_id": str})
    crops = pd.read_csv(CROPS_PATH, dtype={"image_id": str}).set_index("image_id")

    save_dict = {}
    summary_rows = []
    sample_plots = []

    for row in contract.itertuples(index=False):
        img_id = str(row.image_id)
        cb = crops.loc[img_id, ["crop_x0", "crop_y0", "crop_x1", "crop_y1"]].values

        mat_path = ROOT / f"bbdd_kidney/masks/{img_id}.mat"
        k_full = sio.loadmat(mat_path)["mask"] > 0
        K = build_K_map(k_full, cb)

        lbl_path = ROOT / "bbdd_kidney/labels" / Path(row.filename).with_suffix(".txt").name
        lbl = parse_label(lbl_path)
        has_global = bool(int(lbl.pcd) > 0 or int(lbl.hc) > 0)
        is_patho = int(row.binary_label) == 1

        P, n_valid_lesions = build_P_map(lbl.boxes, cb, k_full.shape)
        has_local = n_valid_lesions > 0

        if not is_patho:
            img_type = "healthy"
            target = K
        elif has_local and has_global:
            img_type = "global_and_local"
            target = normalize_sum1(0.5 * K + 0.5 * P)
        elif has_local:
            img_type = "local_only"
            target = normalize_sum1(0.3 * K + 0.7 * P)
        else:
            img_type = "global_only"
            target = K

        save_dict[f"K__{img_id}"] = K.astype(np.float32)
        save_dict[f"P__{img_id}"] = P.astype(np.float32)
        save_dict[f"T__{img_id}"] = target.astype(np.float32)

        summary_rows.append({
            "image_id": img_id,
            "filename": row.filename,
            "binary_label": int(row.binary_label),
            "has_global": int(has_global),
            "n_lesions_in_crop": n_valid_lesions,
            "image_type": img_type,
            "K_sum": float(K.sum()),
            "P_sum": float(P.sum()),
            "T_sum": float(target.sum()),
        })

        if len([s for s in sample_plots if s[0] == img_type]) == 0:
            sample_plots.append((img_type, img_id, K, P, target))

    npz_path = OUT_DIR / "targets_KP_14x14.npz"
    np.savez_compressed(npz_path, **save_dict)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_DIR / "targets_KP_summary.csv", index=False)

    print(f"Guardado: {npz_path} ({len(summary)} imagenes)")
    print("\nConteo por tipo de imagen:")
    print(summary["image_type"].value_counts().to_string())

    fig, axes = plt.subplots(len(sample_plots), 4, figsize=(10, 2.5 * len(sample_plots)))
    if len(sample_plots) == 1:
        axes = axes[None, :]
    for row_ax, (itype, img_id, K, P, T) in zip(axes, sample_plots):
        img = np.asarray(Image.open(ROOT / f"oof_kidney_crops/{img_id}.jpg").convert("L").resize((IMG_SIZE, IMG_SIZE)))
        for ax, hm, title in zip(
            row_ax,
            [None, K, P, T],
            [f"{itype}\nid={img_id}", "K (kidney)", "P (lesion)", "Target (blend)"]
        ):
            ax.imshow(img, cmap="gray")
            if hm is not None and hm.max() > 0:
                hm_up = np.asarray(Image.fromarray((hm / hm.max() * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
                ax.imshow(hm_up, cmap="inferno", alpha=0.5)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sanity_check_KP.png", dpi=150)
    print(f"Figura de verificacion: {OUT_DIR / 'sanity_check_KP.png'}")


if __name__ == "__main__":
    main()
