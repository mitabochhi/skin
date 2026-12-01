# -*- coding: utf-8 -*-
"""
05_fetch_isic_metadata.py —— 按 ISIC 图号批量查询 ISIC Archive 元数据。

用途（对应特征量化的 D 项验证）：
  从 https://api.isic-archive.com/api/v2/images/{isic_id}/ 抓取
  clin_size_long_diam_mm（临床最大长径, mm）及诊断相关字段，
  保存为 outputs/isic_metadata.csv，供后续"掩膜直径 vs 临床直径"对照。

运行：
  .venv/Scripts/python.exe tools/05_fetch_isic_metadata.py

特性：
  - 断点续传：已存在于 CSV 的图号自动跳过，可反复运行
  - 6 线程并发，单请求失败自动重试 2 次
  - 结束时打印命中率汇总
"""
import csv
import os
import sys
import time
import urllib.request
import urllib.error
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_DIR = os.path.join(PROJECT_ROOT, "data", "splits")
OUT_CSV = os.path.join(PROJECT_ROOT, "outputs", "isic_metadata.csv")
API = "https://api.isic-archive.com/api/v2/images/{}/"
FIELDS = ["isic_id", "clin_size_long_diam_mm", "diagnosis_1", "diagnosis_2",
          "diagnosis_3", "diagnosis_confirm_type", "melanocytic",
          "pixels_x", "pixels_y"]


def load_ids():
    ids = []
    for name in ["train.txt", "val.txt", "test.txt"]:
        path = os.path.join(SPLITS_DIR, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                ids += [line.strip() for line in f if line.strip()]
    return sorted(set(ids))


def load_done():
    done = set()
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(row["isic_id"])
    return done


def fetch_one(isic_id, retries=2):
    url = API.format(isic_id)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
            meta = data.get("metadata", {})
            clin = meta.get("clinical", {}) or {}
            acq = meta.get("acquisition", {}) or {}
            return {
                "isic_id": isic_id,
                "clin_size_long_diam_mm": clin.get("clin_size_long_diam_mm", ""),
                "diagnosis_1": clin.get("diagnosis_1", ""),
                "diagnosis_2": clin.get("diagnosis_2", ""),
                "diagnosis_3": clin.get("diagnosis_3", ""),
                "diagnosis_confirm_type": clin.get("diagnosis_confirm_type", ""),
                "melanocytic": clin.get("melanocytic", ""),
                "pixels_x": acq.get("pixels_x", ""),
                "pixels_y": acq.get("pixels_y", ""),
            }
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:
            if attempt == retries:
                return {"isic_id": isic_id, "clin_size_long_diam_mm": f"ERROR:{e}"}
            time.sleep(2 * (attempt + 1))


def main():
    ids = load_ids()
    done = load_done()
    todo = [i for i in ids if i not in done]
    print(f"总图号 {len(ids)}，已完成 {len(done)}，本次待查 {len(todo)}")

    if not todo:
        summarize()
        return

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    write_header = not os.path.exists(OUT_CSV)
    n_ok, n_err = 0, 0
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(fetch_one, i): i for i in todo}
            for k, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                writer.writerow(row)
                if str(row["clin_size_long_diam_mm"]).startswith("ERROR"):
                    n_err += 1
                else:
                    n_ok += 1
                if k % 200 == 0:
                    f.flush()
                    print(f"进度 {k}/{len(todo)}  成功 {n_ok}  失败 {n_err}")
    print(f"完成：成功 {n_ok}，失败 {n_err}")
    summarize()


def summarize():
    if not os.path.exists(OUT_CSV):
        print("无 CSV")
        return
    total = has_mm = 0
    with open(OUT_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            v = str(row["clin_size_long_diam_mm"])
            if v and not v.startswith("ERROR"):
                has_mm += 1
    print(f"=== 汇总：共 {total} 条，含 clin_size_long_diam_mm 的 {has_mm} 条（覆盖率 {has_mm / max(total,1):.1%}）===")


if __name__ == "__main__":
    sys.exit(main())
