import torch
import piq
from PIL import Image
import argparse
import os
import numpy as np
from pathlib import Path
import sys


def load_image(path: str) -> torch.Tensor:
    """加载图像并转换为 [1, C, H, W] 的 float32 张量，值范围 [0, 1]"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = Image.open(path).convert('RGB')
    img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    return img_tensor.unsqueeze(0)


def is_image_file(filename: str) -> bool:
    """判断是否为常见图像文件"""
    return any(filename.lower().endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff'])


def compute_metrics_batch(gt_dir: str, pred_dir: str, log_file: str):
    gt_path = Path(gt_dir)
    pred_path = Path(pred_dir)

    if not gt_path.is_dir():
        raise ValueError(f"Ground truth directory does not exist: {gt_dir}")
    if not pred_path.is_dir():
        raise ValueError(f"Prediction directory does not exist: {pred_dir}")

    # 获取所有图像文件名（仅文件名，不含路径）
    gt_files = {f.name for f in gt_path.iterdir() if f.is_file() and is_image_file(f.name)}
    pred_files = {f.name for f in pred_path.iterdir() if f.is_file() and is_image_file(f.name)}

    # 取交集：只处理两个文件夹都存在的同名图像
    common_files = sorted(gt_files & pred_files)
    if not common_files:
        raise ValueError("No common image files found in both directories.")

    print(f"Found {len(common_files)} common image(s).")

    # 准备日志文件
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # 初始化累加器
    ssim_sum = ms_ssim_sum = psnr_sum = lpips_sum = 0.0
    dists_sum = pieapp_sum = vifp_sum = dss_sum = vsi_sum = 0.0
    results = []

    # 初始化模型（DISTS, LPIPS, PieAPP 都是类接口）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    try:
        lpips_model = piq.LPIPS(reduction='none').to(device)
        pieapp_model = piq.PieAPP(reduction='none', stride=32).to(device)
        dists_model = piq.DISTS(reduction='none').to(device)
    except Exception as e:
        print(f"[ERROR] Failed to initialize models: {e}")
        sys.exit(1)

    data_range = 1.0

    # 打开日志文件
    with open(log_path, 'w', encoding='utf-8') as f_log:
        def log_print(*args, **kwargs):
            """同时输出到控制台和日志文件"""
            print(*args, **kwargs)
            print(*args, **kwargs, file=f_log)

        log_print(f"Ground Truth Dir: {gt_dir}")
        log_print(f"Prediction Dir  : {pred_dir}")
        log_print(f"Common Images   : {len(common_files)}")
        log_print("=" * 80)

        for i, filename in enumerate(common_files, 1):
            gt_img_path = gt_path / filename
            pred_img_path = pred_path / filename

            try:
                x = load_image(str(pred_img_path))  # 失真/生成图像
                y = load_image(str(gt_img_path))    # 参考/真实图像

                if x.shape != y.shape:
                    log_print(f"[SKIP] Shape mismatch for {filename}: {x.shape} vs {y.shape}")
                    continue

                x = x.to(device)
                y = y.to(device)

                # 全参考指标（函数接口）
                ssim_val = piq.ssim(x, y, data_range=data_range).item()
                ms_ssim_val = piq.multi_scale_ssim(x, y, data_range=data_range).item()
                psnr_val = piq.psnr(x, y, data_range=data_range).item()
                vifp_val = piq.vif_p(x, y, data_range=data_range).item()
                dss_val = piq.dss(x, y, data_range=data_range).item()
                vsi_val = piq.vsi(x, y, data_range=data_range).item()

                # 模型类指标（需初始化）
                lpips_val = lpips_model(x, y).item()
                pieapp_val = pieapp_model(x, y).item()
                dists_val = dists_model(x, y).item()

                # Accumulate
                ssim_sum += ssim_val
                ms_ssim_sum += ms_ssim_val
                psnr_sum += psnr_val
                lpips_sum += lpips_val
                dists_sum += dists_val
                pieapp_sum += pieapp_val
                vifp_sum += vifp_val
                dss_sum += dss_val
                vsi_sum += vsi_val

                results.append((filename, ssim_val, ms_ssim_val, psnr_val, lpips_val,
                                dists_val, pieapp_val, vifp_val, dss_val, vsi_val))

                log_print(f"[{i}/{len(common_files)}] {filename}")
                log_print(f"  SSIM    : {ssim_val:.6f}")
                log_print(f"  MS-SSIM : {ms_ssim_val:.6f}")
                log_print(f"  PSNR    : {psnr_val:.6f} dB")
                log_print(f"  LPIPS   : {lpips_val:.6f}")
                log_print(f"  DISTS   : {dists_val:.6f}")
                log_print(f"  PieAPP  : {pieapp_val:.6f}")
                log_print(f"  VIFp    : {vifp_val:.6f}")
                log_print(f"  DSS     : {dss_val:.6f}")
                log_print(f"  VSI     : {vsi_val:.6f}")
                log_print("-" * 40)

            except Exception as e:
                log_print(f"[ERROR] Failed to process {filename}: {e}")
                continue

        # Compute averages
        n = len(results)
        if n == 0:
            log_print("No valid images processed.")
            return

        avg_ssim = ssim_sum / n
        avg_ms_ssim = ms_ssim_sum / n
        avg_psnr = psnr_sum / n
        avg_lpips = lpips_sum / n
        avg_dists = dists_sum / n
        avg_pieapp = pieapp_sum / n
        avg_vifp = vifp_sum / n
        avg_dss = dss_sum / n
        avg_vsi = vsi_sum / n

        log_print("=" * 80)
        log_print("AVERAGE METRICS")
        log_print("=" * 80)
        log_print(f"Total Images Processed: {n}")
        log_print(f"SSIM    : {avg_ssim:.6f}")
        log_print(f"MS-SSIM : {avg_ms_ssim:.6f}")
        log_print(f"PSNR    : {avg_psnr:.6f} dB")
        log_print(f"LPIPS   : {avg_lpips:.6f}")
        log_print(f"DISTS   : {avg_dists:.6f}")
        log_print(f"PieAPP  : {avg_pieapp:.6f}")
        log_print(f"VIFp    : {avg_vifp:.6f}")
        log_print(f"DSS     : {avg_dss:.6f}")
        log_print(f"VSI     : {avg_vsi:.6f}")
        log_print("=" * 80)
        log_print(f"Results saved to: {log_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Compute full-reference IQA metrics: SSIM, MS-SSIM, PSNR, LPIPS, DISTS, PieAPP, VIFp, DSS, VSI."
    )
    parser.add_argument("gt_dir", type=str, help="Path to ground truth image folder")
    parser.add_argument("pred_dir", type=str, help="Path to predicted/generated image folder")
    parser.add_argument("--log", type=str, default="iqa_results.log", help="Path to output log file (default: iqa_results.log)")

    args = parser.parse_args()
    compute_metrics_batch(args.gt_dir, args.pred_dir, args.log)


if __name__ == '__main__':
    main()