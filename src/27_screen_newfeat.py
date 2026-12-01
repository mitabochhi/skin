"""创新特征候选快速筛选（val GT 掩膜口径，无 GPU）。
候选：
  ca_L / ca_A / ca_B  色彩对侧不对称：180° 对扇区均色差的归一化（颜色版不对称）
  rad_rough           径向亮度剖面粗糙度（6 环 L 剖面二阶差分）
  chrom_std           病灶内色度（sqrt(a²+b²)）标准差
  bwv                 蓝白膜占比：高亮度低色度像素比例
  tex_dir_ent         病灶内梯度方向熵（纹理方向混乱度）
  sat_c               病灶内亮度空间集中度：亮度与距质心距离的相关性
"""
import sys
sys.path.insert(0, r'E:\Desktop\skin_lesion_seg')
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.pipeline_utils import read_image

ROOT = Path(r'E:\Desktop\skin_lesion_seg\data\processed\val')
df = pd.read_csv(r'E:\Desktop\skin_lesion_seg\outputs\abcd_classify_dataset.csv')
va = df[df.split == 'val']


def feats(img, m):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = {}
    ys, xs = np.nonzero(m)
    cy, cx = ys.mean(), xs.mean()
    r = np.hypot(ys - cy, xs - cx)
    rmax = np.percentile(r, 95)
    if rmax <= 1:
        return None
    ang = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360
    L, A, B = lab[..., 0][ys, xs], lab[..., 1][ys, xs], lab[..., 2][ys, xs]
    sel_all = r < 0.9 * rmax

    def sect(v):
        s = []
        for k in range(12):
            ssel = (ang >= k * 30) & (ang < (k + 1) * 30) & sel_all
            s.append(v[ssel].mean() if ssel.sum() >= 20 else np.nan)
        return np.array(s)

    for name, v in (('L', L), ('A', A), ('B', B)):
        sv = sect(v)
        if np.isnan(sv).sum() <= 3:
            out[f'ca_{name}'] = float(np.nanmean(np.abs(sv[:6] - sv[6:])) / (v.std() + 1e-6))

    rr = np.clip((r / rmax * 6).astype(int), 0, 5)
    prof = np.array([L[rr == i].mean() if (rr == i).sum() > 20 else np.nan for i in range(6)])
    if np.isnan(prof).sum() == 0:
        out['rad_rough'] = float(np.abs(np.diff(prof, 2)).mean() / (np.ptp(prof) + 1e-6))

    ch = np.hypot(A, B)
    out['chrom_std'] = float(ch.std())
    out['bwv'] = float(((L > 140) & (ch < 12)).mean())
    out['sat_c'] = float(abs(np.corrcoef(L, r)[0, 1]))

    # 纹理方向熵：病灶内部（腐蚀后）梯度方向直方图熵
    km = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    if km.sum() > 100:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ori = np.degrees(np.arctan2(gy, gx)) % 180
        mm = (km > 0) & (mag > np.percentile(mag[km > 0], 30))
        h, _ = np.histogram(ori[mm], bins=9, range=(0, 180))
        p = h / max(h.sum(), 1)
        p = p[p > 0]
        out['tex_dir_ent'] = float(-(p * np.log2(p)).sum() / np.log2(9))
    return out


rows = []
for st in va.stem:
    mp = ROOT / 'masks' / f'{st}.png'
    ip = ROOT / 'images' / f'{st}.jpg'
    if not mp.exists() or not ip.exists():
        continue
    img = read_image(ip)
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if m is None:
        continue
    if m.shape != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if m.sum() < 500:
        continue
    f = feats(img, (m > 0).astype(np.uint8))
    if f:
        f['stem'] = st
        f['y'] = int(va[va.stem == st].y.iloc[0])
        rows.append(f)

r = pd.DataFrame(rows)
print(f'有效 {len(r)} 张\n')
for c in r.columns:
    if c in ('stem', 'y'):
        continue
    s = r.dropna(subset=[c])
    auc = roc_auc_score(s.y, s[c])
    # 若方向相反取绝对值提示
    auc_r = roc_auc_score(s.y, -s[c])
    print(f'{c:12s} val AUC {auc:.4f}（反向 {auc_r:.4f}）  n={len(s)}')
r.to_csv(r'E:\Desktop\skin_lesion_seg\outputs\newfeat_screening.csv', index=False)
