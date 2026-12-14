import os
import math
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from operator import add
import numpy as np
from glob import glob
import cv2
from tqdm import tqdm
import torch
import torch.nn.functional as F

from model import build_model
from utils import create_dir, seeding, calculate_metrics


def process_mask(y_pred):
    y_pred = y_pred[0].cpu().numpy()
    y_pred = np.squeeze(y_pred, axis=0)
    y_pred = (y_pred > 0.5).astype(np.uint8) * 255
    y_pred = np.expand_dims(y_pred, axis=-1)
    return np.concatenate([y_pred, y_pred, y_pred], axis=2)


def extract_boundary(mask_bin, dilation_ratio=0.02):
    """mask_bin: (B, 1, H, W) binary float tensor in {0.0, 1.0}"""
    _, _, H, W = mask_bin.shape
    img_diag = math.sqrt(H ** 2 + W ** 2)
    d = max(1, int(round(dilation_ratio * img_diag)))

    # Pad with 0 so objects touching the image border erode properly
    padded = F.pad(
        mask_bin, (d, d, d, d),
        mode="constant", value=0.0
    )

    eroded = 1.0 - F.max_pool2d(
        1.0 - padded,
        kernel_size=2 * d + 1,
        stride=1,
        padding=0
    )

    return mask_bin - eroded


def compute_boundary_metrics(y_true, y_pred, dilation_ratio=0.02, eps=1e-8):
    """Compute Boundary IoU and Boundary Dice."""

    y_true_bin = (y_true > 0.5).float()
    y_pred_bin = (y_pred > 0.5).float()

    gt_boundary = extract_boundary(y_true_bin, dilation_ratio)
    pred_boundary = extract_boundary(y_pred_bin, dilation_ratio)

    gt_sum = gt_boundary.sum()
    pred_sum = pred_boundary.sum()

    if gt_sum == 0 and pred_sum == 0:
        return 1.0, 1.0

    if gt_sum == 0 or pred_sum == 0:
        return 0.0, 0.0

    intersection = (gt_boundary * pred_boundary).sum()
    union = gt_sum + pred_sum - intersection

    boundary_iou = (intersection / (union + eps)).item()
    boundary_dice = (
        (2.0 * intersection) / (gt_sum + pred_sum + eps)
    ).item()

    return boundary_iou, boundary_dice


def compute_fpr_fnr(y_true, y_pred, eps=1e-8):
    """
    Compute pixel-level False Positive Rate (FPR) and
    False Negative Rate (FNR).

    Inputs:
        y_true: ground-truth mask, shape (B, 1, H, W)
        y_pred: predicted probabilities, shape (B, 1, H, W)

    Both masks are binarized using a threshold of 0.5.

    FPR = FP / (FP + TN)
    FNR = FN / (FN + TP)
    """

    y_true_bin = y_true > 0.5
    y_pred_bin = y_pred > 0.5

    TP = (y_true_bin & y_pred_bin).sum().float()
    TN = (~y_true_bin & ~y_pred_bin).sum().float()
    FP = (~y_true_bin & y_pred_bin).sum().float()
    FN = (y_true_bin & ~y_pred_bin).sum().float()

    fpr = (FP / (FP + TN + eps)).item()
    fnr = (FN / (FN + TP + eps)).item()

    return fpr, fnr


def get_model_memory_stats(model):
    """Total parameters and model weight memory footprint in MB."""

    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    param_size_mb = sum(
        p.nelement() * p.element_size()
        for p in model.parameters()
    ) / (1024 ** 2)

    buffer_size_mb = sum(
        b.nelement() * b.element_size()
        for b in model.buffers()
    ) / (1024 ** 2)

    return (
        total_params,
        trainable_params,
        param_size_mb + buffer_size_mb
    )


@torch.no_grad()
def benchmark(model, size, n_warmup=50, n_runs=300):
    """
    Benchmark batch-size-1 inference.
    Timed region: forward pass, sigmoid, and thresholding
    for both edge and segmentation outputs.
    """

    model.eval()

    x = torch.randn(
        1, 3, size[1], size[0], device=device
    )

    def run():
        e, s = model(x)
        return torch.sigmoid(e) > 0.5, torch.sigmoid(s) > 0.5

    for _ in range(n_warmup):
        run()

    times = []

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

        for _ in range(n_runs):
            starter.record()
            run()
            ender.record()
            torch.cuda.synchronize()

            times.append(starter.elapsed_time(ender))

        peak_alloc = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        )
        peak_resv = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        )

    else:
        for _ in range(n_runs):
            t0 = time.perf_counter()
            run()
            times.append((time.perf_counter() - t0) * 1000.0)

        peak_alloc = float("nan")
        peak_resv = float("nan")

    mean_ms = float(np.mean(times))
    std_ms = float(np.std(times))

    print(
        f"Input: {size[0]}x{size[1]} | batch 1 | "
        f"warm-up {n_warmup} | runs {n_runs}"
    )
    print(
        f"Inference Time: {mean_ms:.2f} +/- {std_ms:.2f} ms/img | "
        f"FPS: {1000.0 / mean_ms:.2f}"
    )
    print(
        f"Peak GPU Memory (Allocated): {peak_alloc:.2f} MB | "
        f"(Reserved): {peak_resv:.2f} MB"
    )


def print_score(metrics_score, num_samples):
    """Print mean per-image scores for all 11 metrics."""

    names = [
        "Jaccard",
        "F1",
        "Recall",
        "Precision",
        "Accuracy",
        "F2",
        "Boundary IoU",
        "Boundary Dice",
        "FPR",
        "FNR"
    ]

    vals = [m / num_samples for m in metrics_score]

    print(
        " - ".join(
            f"{name}: {value:.4f}"
            for name, value in zip(names, vals)
        )
    )


def evaluate(model, save_path, test_x, test_y, size, f):
    """
    Evaluate segmentation metrics and save predicted masks/edges.

    Metric order:
    Jaccard, F1, Recall, Precision, Accuracy, F2,
    Boundary IoU, Boundary Dice, FPR, FNR.
    """

    metrics_score = [0.0] * 10

    for x, y in tqdm(zip(test_x, test_y), total=len(test_x)):

        item = y.split("/")
        name = item[-1]
        db_name = item[-3]

        # ---------------- Image ----------------
        image = cv2.imread(x, cv2.IMREAD_COLOR)

        if image is None:
            print(f"Warning: Could not read image: {x}")
            continue

        image = cv2.resize(image, size)
        save_img = image.copy()

        image = np.transpose(image, (2, 0, 1))
        image = image / 255.0
        image = np.expand_dims(image, axis=0).astype(np.float32)
        image = torch.from_numpy(image).to(device)

        # ---------------- Ground-truth mask ----------------
        mask = cv2.imread(y, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"Warning: Could not read mask: {y}")
            continue

        if db_name == "bkai-igh-neopolyp":
            mask[mask >= 32] = 255
            mask[mask < 32] = 0
            mask = mask.astype(np.uint8)

        mask = cv2.resize(mask, size)

        save_mask = np.expand_dims(mask, axis=-1)
        save_mask = np.concatenate(
            [save_mask, save_mask, save_mask], axis=2
        )

        mask = np.expand_dims(mask, axis=0)
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=0).astype(np.float32)
        mask = torch.from_numpy(mask).to(device)

        # ---------------- Prediction and evaluation ----------------
        with torch.no_grad():
            e_pred, y_pred = model(image)

            e_pred = torch.sigmoid(e_pred)
            y_pred = torch.sigmoid(y_pred)

            # Existing seven metrics from utils.calculate_metrics
            score = list(calculate_metrics(mask, y_pred))

            # Boundary metrics
            b_iou, b_dice = compute_boundary_metrics(mask, y_pred)

            # New metrics
            fpr, fnr = compute_fpr_fnr(mask, y_pred)

            
            score.extend([b_iou, b_dice, fpr, fnr])

            metrics_score = list(
                map(add, metrics_score, score)
            )

            # Write one row per image to the CSV
            f.write(f"{name}," + ",".join(f"{s:.4f}" for s in score) + "\n")

            # Convert predicted maps for visualization
            e_pred_img = process_mask(e_pred)
            y_pred_img = process_mask(y_pred)

        # ---------------- Save image, mask, prediction, edge ----------------
        line = np.ones((size[1], 10, 3), dtype=np.uint8) * 255

        cat_images = np.concatenate(
            [
                save_img,
                line,
                save_mask,
                line,
                y_pred_img,
                line,
                e_pred_img
            ],
            axis=1
        )

        cv2.imwrite(
            f"{save_path}/joint/{name}", cat_images
        )
        cv2.imwrite(
            f"{save_path}/mask/{name}", y_pred_img
        )
        cv2.imwrite(
            f"{save_path}/edge/{name}", e_pred_img
        )

    # Number of valid evaluated images, not merely the list length
    evaluated_samples = len(
        glob(os.path.join(save_path, "mask", "*"))
    )

    if evaluated_samples > 0:
        print_score(metrics_score, evaluated_samples)
    else:
        print("No images were evaluated.")

    print()


if __name__ == "__main__":

    seeding(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_model().to(device)

    model.load_state_dict(
        torch.load(
            "baeapnet_release.pth",
            map_location=device
        )
    )

    model.eval()

    total_params, trainable_params, model_mb = (
        get_model_memory_stats(model)
    )

    print("=" * 65)
    print(
        f"Total Parameters     : {total_params:,} "
        f"({total_params / 1e6:.2f} M)"
    )
    print(
        f"Trainable Parameters : {trainable_params:,} "
        f"({trainable_params / 1e6:.2f} M)"
    )
    print(f"Model Weights Size   : {model_mb:.2f} MB")
    print("=" * 65)

    size = (256, 256)
    create_dir("files")

    # ---------------- Speed and memory benchmark ----------------
    benchmark(model, size)
    print("=" * 65)

    # ---------------- Accuracy on each test set ----------------
    path = "DataSet/TestDataset/TestDataset"

    for db in [
        "CVC-300",
        "CVC-ClinicDB",
        "CVC-ColonDB",
        "ETIS-LaribPolypDB",
        "Kvasir"
    ]:

        test_x = sorted(
            glob(os.path.join(path, db, "images", "*"))
        )

        test_y = sorted(
            glob(os.path.join(path, db, "masks", "*"))
        )

        print(
            f"{db} -- Images: {len(test_x)} "
            f"- Masks: {len(test_y)}"
        )

        if len(test_x) != len(test_y):
            print(
                f"Warning: image/mask counts differ for {db}. "
                "Check that files are correctly paired."
            )

        save_path = f"results/{db}"

        for item in ["edge", "mask", "joint"]:
            create_dir(f"{save_path}/{item}")

        csv_path = f"files/{db}.csv"

        with open(csv_path, "w") as f:
            f.write(
                "ImageName,Jaccard,F1,Recall,Precision,Accuracy,"
                "F2,BoundaryIoU,BoundaryDice,FPR,FNR\n"
            )

            evaluate(
                model,
                save_path,
                test_x,
                test_y,
                size,
                f
            )

        print(f"Saved metrics to: {csv_path}")
