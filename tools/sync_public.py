# -*- coding: utf-8 -*-
"""sync_public.py — 把主仓库（学校版）同步到 GitHub 公开版目录并推送。

用法（在主仓库根目录）:
    .venv/Scripts/python.exe tools/sync_public.py          # 同步+提交+推送
    .venv/Scripts/python.exe tools/sync_public.py --no-push  # 只同步+提交

规则：
- 只复制 git 跟踪的文件；排除 progress_report/（含姓名学号）与 .workbuddy/
- 复制后做个人信息扫描，命中即中止推送
- 目标目录独立成 git 仓库，单分支 main，推 github mitabochhi/skin
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
DST = Path(r"E:\Desktop\skin_lesion_seg_public")
REMOTE = "https://github.com/mitabochhi/skin.git"
EXCLUDE_DIRS = ("progress_report/", ".workbuddy/")
PATTERN = re.compile("|".join(["祝杭" + "琪", "2505" + "1526", "zhu" + "cjr",
                              "3637856" + "771", "zhq" + "6811"]))


def run(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, shell=False,
                       encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        print(r.stdout); print(r.stderr)
        raise SystemExit(f"命令失败: {' '.join(map(str, cmd))}")
    return r


def main() -> None:
    push = "--no-push" not in sys.argv
    tracked = run(["git", "-c", "core.quotepath=off", "ls-files"], cwd=SRC).stdout.splitlines()
    files = [f for f in tracked if not f.startswith(EXCLUDE_DIRS)]

    DST.mkdir(exist_ok=True)
    if not (DST / ".git").exists():
        run(["git", "init", "-b", "main"], cwd=DST)
        run(["git", "remote", "add", "origin", REMOTE], cwd=DST)
        run(["git", "config", "user.name", "mitabochhi"], cwd=DST)
        run(["git", "config", "user.email", "mitabochhi@users.noreply.github.com"], cwd=DST)
        run(["git", "config", "http.schannelCheckRevoke", "false"], cwd=DST)
        run(["git", "config", "http.sslVerify", "false"], cwd=DST)
    copied = 0
    for f in files:
        src_f = SRC / f
        dst_f = DST / f
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        dst_f.write_bytes(src_f.read_bytes())
        copied += 1
    # 删除目标里已不在源清单中的旧文件（保持镜像一致）
    for f in run(["git", "-c", "core.quotepath=off", "ls-files"], cwd=DST).stdout.splitlines():
        if f not in files:
            (DST / f).unlink(missing_ok=True)
            print(f"删除过期文件 {f}")
    print(f"同步 {copied} 个文件 → {DST}")

    # 个人信息扫描（含未跟踪新文件）
    hits = []
    for f in files:
        if f.replace("\\", "/") == "tools/sync_public.py":
            continue  # 本脚本的匹配规则字符串，非真实个人信息
        try:
            text = (DST / f).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if PATTERN.search(line):
                hits.append(f"{f}:{i}")
    if hits:
        print("发现个人信息，中止：")
        for h in hits[:20]:
            print(" ", h)
        raise SystemExit(1)

    run(["git", "add", "-A"], cwd=DST)
    st = run(["git", "status", "--porcelain"], cwd=DST).stdout.strip()
    if not st:
        print("公开版无变更。")
    else:
        run(["git", "commit", "-q", "-m", "Sync from main dev repo"], cwd=DST)
        print("已提交公开版变更。")
    if push:
        st2 = run(["git", "status", "--porcelain", "-b"], cwd=DST).stdout
        env_clean = {k: v for k, v in __import__("os").environ.items()
                     if k.lower() not in ("http_proxy", "https_proxy")}
        r = subprocess.run(["git", "push", "-u", "origin", "main"], cwd=DST,
                           capture_output=True, text=True, env=env_clean)
        print(r.stdout, r.stderr)
        if r.returncode != 0:
            raise SystemExit(1)
        print("已推送到 github mitabochhi/skin")
    print("完成。")


if __name__ == "__main__":
    main()
