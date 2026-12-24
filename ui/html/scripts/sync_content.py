#!/usr/bin/env python3
"""Build the dynamic data for the CANN Learning Hub from the GitCode source repo.

The site deliberately keeps its rendering layer static.  This script is the only
place that reads the upstream repository: it turns README.md, the teaching
course structure and the research-case index into one deterministic JSON file.
The GitHub Actions workflow runs it on a schedule and commits the result.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote


SOURCE_REPO = "https://gitcode.com/cann/cann-learning-hub"
SOURCE_BRANCH = "master"


def run(cmd: list[str], cwd: str | Path | None = None) -> str:
    return subprocess.check_output(cmd, cwd=cwd, text=True).strip()


def get_source(source: Path, repo: str, branch: str) -> tuple[Path, Path | None]:
    """Return (checkout directory, temporary directory to clean up)."""
    if source:
        source = source.resolve()
        if not (source / "README.md").exists():
            raise SystemExit(f"source checkout has no README.md: {source}")
        return source, None
    tmp = Path(tempfile.mkdtemp(prefix="cann-learning-hub-"))
    checkout = tmp / "repo"
    print(f"[sync] cloning {repo} ({branch}) -> {checkout}")
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", branch, repo, str(checkout)],
        check=True,
    )
    return checkout, tmp


def meta_for(source: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return run(["git", "-C", str(source), *args])
        except Exception:
            return ""

    return {
        "branch": git("symbolic-ref", "--short", "HEAD") or SOURCE_BRANCH,
        "commit": git("rev-parse", "HEAD")[:12],
        "commitTitle": git("log", "-1", "--pretty=%s"),
        "commitDate": git("log", "-1", "--pretty=%cI"),
    }


def clean_inline(text: str) -> str:
    """Turn an inline markdown/HTML cell into plain text."""
    if not text:
        return ""
    s = html.unescape(text)
    s = re.sub(r"<br\s*/?>", " / ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = s.replace("\\|", "|")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"^[>\-*+\s]+", "", s)
    return s.strip()


def strip_emoji(text: str) -> str:
    pat = re.compile(
        "[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]"
    )
    return re.sub(r"\s+", " ", pat.sub("", text)).strip()


def looks_like_heading(text: str) -> bool:
    return text.startswith("#") or text.startswith("<summary")


def md_links(text: str) -> list[tuple[str, str]]:
    """Extract markdown links and autolinks, in order."""
    links: list[tuple[str, str]] = []
    for m in re.finditer(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text):
        links.append((clean_inline(m.group(1)), m.group(2)))
    for m in re.finditer(r"<(https?://[^>]+)>", text):
        links.append((m.group(1), m.group(1)))
    return links


def first_link(text: str) -> tuple[str, str] | None:
    found = md_links(text)
    return found[0] if found else None


def first_html_link(text: str) -> tuple[str, str] | None:
    m = re.search(
        r'<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', text or "", flags=re.S | re.I
    )
    if not m:
        return None
    return clean_inline(m.group(2)), m.group(1)


def resolve_url(url: str, repo: str, branch: str, base: str = "") -> str:
    if not url:
        return ""
    if url.startswith(("http://", "https://")):
        return url
    if url.startswith("#"):
        return f"{repo}#{url[1:]}"
    if url.startswith("mailto:"):
        return url
    path = url.split("#", 1)[0].split("?", 1)[0]
    if not path.startswith("/") and not url.startswith("http"):
        path = posixpath.normpath(posixpath.join(base, path))
    path = path.lstrip("/")
    path = path.rstrip("/")
    last_segment = path.rsplit("/", 1)[-1]
    # GitHub/GitCode use /tree/ for directories. README links often omit the
    # trailing slash for course folders, so decide by whether the final path
    # segment has a file extension.
    kind = "blob" if "." in last_segment else "tree"
    out = f"{repo}/{kind}/{branch}/{quote(path, safe='/._-')}"
    if "?" in url:
        out += "?" + url.split("?", 1)[1]
    return out


def repo_for_display(repo: str) -> str:
    return repo.replace("https://gitcode.com/", "")


def split_md_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    # README tables contain escaped pipes occasionally.
    parts = re.split(r"(?<!\\)\|", s)
    return [p.strip().replace("\\|", "|") for p in parts]


def is_separator_row(cells: Iterable[str]) -> bool:
    vals = list(cells)
    return bool(vals) and all(
        re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in vals if c != ""
    )


def tables_in(lines: list[str]) -> list[tuple[list[str], list[list[str]]]]:
    """Return (header, rows) for all pipe tables in a block."""
    out: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        block: list[str] = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i].strip())
            i += 1
        if len(block) < 2:
            continue
        header = split_md_row(block[0])
        body: list[list[str]] = []
        for line in block[1:]:
            cells = split_md_row(line)
            if is_separator_row(cells):
                continue
            body.append(cells)
        out.append((header, body))
    return out


def find_table(
    tables: Iterable[tuple[list[str], list[list[str]]]],
    *needles: str,
) -> tuple[list[str], list[list[str]]] | None:
    for header, rows in tables:
        joined = " ".join(header)
        if all(n in joined for n in needles):
            return header, rows
    return None


def cell(row: list[str], i: int) -> str:
    return row[i] if 0 <= i < len(row) else ""


def section_between(lines: list[str], start: str, end: str) -> list[str]:
    try:
        a = next(i for i, l in enumerate(lines) if start in l)
    except StopIteration:
        raise ValueError(f"source section missing: {start}")
    b = next(
        (i for i in range(a + 1, len(lines)) if end in lines[i]),
        len(lines),
    )
    return lines[a:b]


def dedupe(items: list[dict], keys: tuple[str, ...]) -> list[dict]:
    seen = set()
    out = []
    for item in items:
        key = tuple(item.get(k, "") for k in keys)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Overview and self-study
# ---------------------------------------------------------------------------


def lesson_duration(header: list[str], row: list[str]) -> dict[str, str]:
    """Keep an explicit per-lesson time if the source table supplies one."""
    for index, label in enumerate(header):
        if "时长" in clean_inline(label):
            value = clean_inline(cell(row, index))
            if re.search(r"\d", value):
                return {"duration": value}
    return {}


def parse_quick_links(section: list[str]) -> list[dict[str, Any]]:
    for header, rows in tables_in(section):
        if any("课程" in h for h in header) and any("运行" in h for h in header):
            out = []
            for row in rows:
                title_cell = next((c for c in row if ".ipynb" in c), "")
                title_link = first_link(title_cell)
                if not title_link:
                    continue
                # The description is normally the longest cell without a link.
                plain_cells = [clean_inline(c) for c in row]
                desc = max(
                    (c for c in plain_cells if len(c) > 12 and c not in (title_link[0],)),
                    key=len,
                    default="",
                )
                run_link = next(
                    (
                        lnk
                        for c in row
                        for lnk in md_links(c)
                        if "在线体验" in lnk[0] or "CANNLab" in lnk[0]
                    ),
                    None,
                )
                out.append(
                    {
                        "title": clean_inline(title_link[0]),
                        "desc": desc[:160],
                        **lesson_duration(header, row),
                        "path": title_link[1],
                        "online": run_link[1] if run_link else "",
                    }
                )
            if out:
                return out
    return []


def parse_courses_from_rows(
    header: list[str], rows: list[list[str]]
) -> list[dict[str, Any]]:
    """Turn the varying course tables into a consistent list of items."""
    header_clean = [clean_inline(h) for h in header]
    title_idx = next(
        (
            i
            for i, h in enumerate(header_clean)
            if "课程" in h and "内容" not in h and "运行" not in h and "大纲" not in h
        ),
        1,
    )
    desc_idx = next(
        (i for i, h in enumerate(header_clean) if "内容" in h or "简介" in h),
        None,
    )
    out: list[dict[str, Any]] = []
    for row in rows:
        if not row or all(not c.strip() for c in row):
            continue
        joined = " ".join(clean_inline(c) for c in row)
        if re.search(r"^(序号|类别|课程|时间|项目)\b", joined) and "http" not in joined and "](./" not in joined:
            continue
        title_cell = cell(row, title_idx)
        title_plain = clean_inline(title_cell)
        if not title_plain:
            # operator performance table uses title at index 2; longer headers
            # can shift title_idx, so take the first cell without a link that is
            # not a bare number.
            title_plain = next(
                (
                    clean_inline(c)
                    for c in row[1:]
                    if clean_inline(c) and not clean_inline(c).isdigit()
                ),
                "",
            )
        if not title_plain or title_plain in ("课程", "课程内容", "—"):
            continue
        title_link = first_link(title_cell) or first_link(" ".join(row))
        title_plain = re.sub(r"（[^）]*可选[^）]*）", lambda m: m.group(0), title_plain)
        title_plain = strip_emoji(title_plain).strip()
        if not title_plain:
            continue
        desc = ""
        if desc_idx is not None:
            desc = clean_inline(cell(row, desc_idx))
        if not desc:
            candidates = [
                clean_inline(c)
                for i, c in enumerate(row)
                if i != title_idx and len(clean_inline(c)) >= 14
            ]
            desc = max(candidates, key=len, default="")
        if not desc or desc == title_plain:
            desc = ""
        run_link = next(
            (
                lnk
                for c in row
                for lnk in md_links(c)
                if "在线体验" in lnk[0] or "CANNLab" in lnk[0]
            ),
            None,
        )
        out.append(
            {
                "title": title_plain,
                "desc": desc[:220],
                **lesson_duration(header, row),
                "path": title_link[1] if title_link else "",
                "online": run_link[1] if run_link else "",
            }
        )
    return dedupe(out, ("title", "path"))


def track_style(name: str) -> dict[str, Any]:
    styles = [
        (
            "训练",
            {
                "id": "training",
                "color": "#4E63EE",
                "soft": "#EEF1FF",
                "icon": "layers",
                "en": "TRAIN",
            },
        ),
        (
            "推理",
            {
                "id": "inference",
                "color": "#088CB9",
                "soft": "#E8F7FD",
                "icon": "spark",
                "en": "INFER",
            },
        ),
        (
            "算子",
            {
                "id": "operator",
                "color": "#7448EB",
                "soft": "#F2ECFF",
                "icon": "cpu",
                "en": "OPERATOR",
            },
        ),
        (
            "应用",
            {
                "id": "appdev",
                "color": "#1D6CEB",
                "soft": "#EAF2FF",
                "icon": "phone",
                "en": "APP",
            },
        ),
        (
            "推荐",
            {
                "id": "recsys",
                "color": "#008B79",
                "soft": "#E7F9F4",
                "icon": "bars",
                "en": "RECSYS",
            },
        ),
    ]
    # Check the longer / more specific phrase first: "应用开发（离线推理）"
    # contains "推理" but is its own application-development track.
    if "应用开发" in name:
        return styles[3][1]
    for keyword, style in styles:
        if keyword in name:
            return style
    return {
        "id": f"track-{abs(hash(name)) % 10000}",
        "color": "#4E63EE",
        "soft": "#EEF1FF",
        "icon": "layers",
        "en": "TRACK",
    }


def parse_stages(section: list[str]) -> list[dict[str, Any]]:
    """Parse every non-shared stage and its course table(s)."""
    stages: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    i = 0
    while i < len(section):
        raw = section[i].strip()
        plain = clean_inline(raw).strip()
        is_stage = bool(
            re.search(r"阶段[一二三四五六七八九十]+", plain)
            and ("：" in plain or ":" in plain)
            and not raw.startswith(("|", ">", "✅", "-"))
            and len(plain) < 180
        )
        if is_stage:
            if current is not None:
                stages.append(current)
            title = re.sub(r"^.*?阶段[一二三四五六七八九十]+[：:]\s*", "", plain)
            title = re.sub(r"（公共基础.*$", "", title).strip()
            title = strip_emoji(title).strip()
            # Some titles carry an explicit 🚧 marker in markdown.
            title = title.replace("✅", "").replace("🚧", "").strip()
            current = {
                "rawTitle": title,
                "title": title,
                "rows": [],
                "goal": "",
                "isCommon": "公共基础" in plain,
            }
            i += 1
            continue
        if current is not None and raw.startswith("|"):
            block = []
            while i < len(section) and section[i].strip().startswith("|"):
                block.append(section[i].strip())
                i += 1
            if len(block) >= 2:
                header = split_md_row(block[0])
                rows = []
                for line in block[1:]:
                    cells = split_md_row(line)
                    if not is_separator_row(cells):
                        rows.append(cells)
                current["rows"].extend(parse_courses_from_rows(header, rows))
            continue
        if current is not None and not current.get("goal") and re.search(r"目标", plain):
            goal = re.sub(r"^.*?目标\**\s*[：:]\s*", "", plain)
            if len(goal) > 9:
                current["goal"] = goal[:220]
        i += 1
    if current is not None:
        stages.append(current)

    out: list[dict[str, Any]] = []
    for stage in stages:
        if stage.get("isCommon"):
            continue
        if not stage["rows"]:
            continue
        title = stage["title"]
        duration = ""
        m = re.search(r"(?:约|≈)\s*([0-9一二三四五六七八九十]+(?:\s*[-–~]\s*[0-9]+)?\s*h)", title, re.I)
        if m:
            duration = "约 " + re.sub(r"\s+", "", m.group(1)).replace("–", "–")
        name = re.sub(r"（[^）]*h[^）]*）", "", title, flags=re.I)
        name = re.sub(r"（(?:可选|进阶|初阶|中阶|高阶)）", "", name).strip()
        name = re.sub(r"^(?:初阶|中阶|高阶|进阶|初级|高级)\s*[—–\-:：]\s*", "", name).strip()
        name = re.sub(r"\s+", " ", name)
        if "：" in name or ":" in name:
            # Keep the descriptive part, e.g. "初阶 — 跑通推理"
            name = re.sub(r"^.*?[：:]\s*", "", name).strip()
        level = ""
        if "高阶" in title or "高级" in title:
            level = "高阶"
        elif "初阶" in title or "初级" in title:
            level = "初阶"
        elif "中阶" in title or "进阶" in title:
            level = "进阶"
        out.append(
            {
                "title": name or title,
                "duration": duration or "按阶段学习",
                "level": level,
                "goal": stage.get("goal", ""),
                "courses": stage["rows"],
            }
        )
    for idx, stage in enumerate(out):
        if not stage["level"]:
            if idx == 0:
                stage["level"] = "初阶"
            elif idx == len(out) - 1 and len(out) >= 3:
                stage["level"] = "高阶"
            else:
                stage["level"] = "进阶"
        stage["id"] = f"{stage['title']}-{idx}"
        stage["index"] = idx
    return out


def parse_tracks(readme: list[str], repo: str, branch: str) -> list[dict[str, Any]]:
    section = section_between(readme, "| 主线 | 适合人群", "## 📖 完整课程体系")
    table = find_table(tables_in(section), "主线", "适合人群")
    if not table:
        raise ValueError("mainline summary table missing")
    _, rows = table

    anchor_ids = [
        "mainline-training",
        "mainline-inference",
        "mainline-operator",
        "mainline-appdev",
        "mainline-recsys",
    ]
    details: list[list[str]] = []
    for idx, anchor in enumerate(anchor_ids):
        a = next(i for i, l in enumerate(readme) if f'<a id="{anchor}"></a>' in l)
        if idx + 1 < len(anchor_ids):
            b = next(i for i, l in enumerate(readme) if f'<a id="{anchor_ids[idx + 1]}"></a>' in l)
        else:
            b = next(i for i, l in enumerate(readme) if '<a id="university"></a>' in l)
        # Don't let the standalone H2 reference section that follows the last
        # mainline bleed into the final stage's goal field.
        for j in range(a + 1, b):
            if readme[j].startswith("## "):
                b = j
                break
        details.append(readme[a:b])

    tracks = []
    for row, detail in zip(rows, details):
        name = strip_emoji(clean_inline(cell(row, 0)))
        style = track_style(name)
        # First non-empty blockquote is the track's positioning sentence.
        summary = ""
        for line in detail:
            if line.strip().startswith(">"):
                candidate = clean_inline(line)
                if len(candidate) > 15:
                    summary = candidate
                    break
        raw_difficulty = clean_inline(cell(row, 4))
        difficulty = sum(1 for c in raw_difficulty if c in "★⭐")
        if not difficulty:
            difficulty = 2
        stages = parse_stages(detail)
        for stage in stages:
            for course in stage.get("courses", []):
                course["path"] = resolve_url(course.get("path", ""), repo, branch)
        track = {
            **style,
            "name": name,
            "audience": clean_inline(cell(row, 1)),
            "duration": clean_inline(cell(row, 2)),
            "output": clean_inline(cell(row, 3)),
            "difficulty": difficulty,
            "summary": summary,
            "stages": stages,
        }
        tracks.append(track)
    return tracks


def parse_track_faq(readme: list[str]) -> list[dict[str, str]]:
    """A tiny set of common questions is enough for the first-course help sheet."""
    return []


def parse_prerequisites(readme: list[str]) -> list[dict[str, str]]:
    section = section_between(readme, "## 📋 前置基础", "## 🚀 从这里开始")
    table = find_table(tables_in(section), "基础", "需要掌握")
    out = []
    if table:
        _, rows = table
        for row in rows:
            if len(row) < 4:
                continue
            out.append(
                {
                    "name": clean_inline(cell(row, 0)),
                    "need": clean_inline(cell(row, 1)),
                    "resource": clean_inline(cell(row, 2)),
                    "related": clean_inline(cell(row, 3)),
                }
            )
    short_section = section_between(readme, "入门阶段，你只需", "查看完整前置基础清单")
    short = find_table(tables_in(short_section), "基础", "什么时候")
    short_items = []
    if short:
        for row in short[1]:
            short_items.append(
                {"name": clean_inline(cell(row, 0)), "need": clean_inline(cell(row, 1))}
            )
    return out, short_items


def parse_first_course(
    readme: list[str], source: Path, source_meta: dict[str, Any], repo: str, branch: str
) -> dict[str, Any]:
    section = section_between(readme, '<a id="cann-basics"></a>', '<a id="mainline-training"></a>')
    rows = parse_quick_links(section)
    total = re.search(r"约\s*(\d+(?:\.\d+)?)\s*(小时|分钟|h\b)", "\n".join(section), re.I)
    duration = ""
    if total:
        unit = "小时" if total[2].lower() == "h" else total[2]
        duration = f"约 {total[1]} {unit}"
    course_readme = source / "quick_start" / "cann_basics" / "README.md"
    desc = ""
    if course_readme.exists():
        txt = course_readme.read_text(errors="ignore").splitlines()
        paragraphs = [clean_inline(l) for l in txt if l.strip() and not l.startswith(("#", "|", "`", ">", "-"))]
        desc = next((p for p in paragraphs if len(p) > 30), "")
    lessons = [
        {
            **lesson,
            "path": resolve_url(lesson["path"], repo, branch),
        }
        for lesson in rows
    ]
    return {
        "eyebrow": "CANN 第一课",
        "title": "CANN 基础（第一课）",
        "subtitle": "CANN 基础与环境",
        "desc": desc or "CANN 生态的入门通识课，面向零基础初学者，理解 AI、NPU 与 CANN 的关系，并在浏览器中跑通第一个 NPU 实践。",
        "level": "入门级",
        "duration": duration,
        "count": len(rows),
        "path": resolve_url("quick_start/cann_basics/", repo, branch),
        "online": rows[0].get("online", "") if rows else "",
        "lessons": lessons,
    }


def parse_news(readme: list[str], repo: str, branch: str) -> list[dict[str, str]]:
    section = section_between(readme, "## 🔥 Latest News", "## 📄 版本与信息")
    out = []
    for line in section:
        m = re.match(r"\s*-\s*\*\*\[([^\]]+)\]\*\*\s*(.+)", line)
        if not m:
            continue
        date, raw = m.group(1), m.group(2).strip()
        text = clean_inline(raw)
        links = md_links(raw)
        first = links[0] if links else None
        title = first[0] if first else text
        tail = ""
        if first and first[1] != text:
            tail = text.replace(first[0], "", 1).strip(" ，。:：")
            tail = re.sub(r"^(?:新增|更新|上线)\s*[，,、：:]?\s*", "", tail).strip()
            if tail in ("课程", "系列课程", "教程"):
                tail = ""
        if first and len(first[0]) < 12 and len(links) > 1 and text.startswith("新增"):
            title = text
            tail = ""
        if text.startswith("新增"):
            tag = "NEW"
        elif "更新" in text or "适配" in text:
            tag = "UPDATE"
        else:
            tag = "HOT"
        out.append(
            {
                "date": date,
                "title": title,
                "desc": tail,
                "text": text,
                "tag": tag,
                "url": resolve_url(first[1], repo, branch) if first else f"{repo}#news",
            }
        )
    return out


# ---------------------------------------------------------------------------
# Teaching
# ---------------------------------------------------------------------------


def parse_atomic(readme: list[str]) -> dict[str, Any]:
    section = section_between(readme, "00 原子课程", "### CANN 课程架构总览")
    table = find_table(tables_in(section), "技术栈层", "小计")
    levels = []
    total = 0
    if table:
        for row in table[1]:
            if clean_inline(cell(row, 0)).startswith("合计"):
                continue
            try:
                subtotal = int(re.sub(r"\D", "", clean_inline(cell(row, 4))))
            except Exception:
                subtotal = 0
            total += subtotal
            levels.append(
                {
                    "name": clean_inline(cell(row, 0)),
                    "beginner": int(re.sub(r"\D", "", clean_inline(cell(row, 1))) or 0),
                    "intermediate": int(re.sub(r"\D", "", clean_inline(cell(row, 2))) or 0),
                    "advanced": int(re.sub(r"\D", "", clean_inline(cell(row, 3))) or 0),
                    "total": subtotal,
                    "directions": clean_inline(cell(row, 5)),
                }
            )
    return {"total": total or 135, "levels": levels}


def parse_bootcamp_general(bootcamp: list[str], repo: str, branch: str) -> list[dict[str, Any]]:
    section = section_between(bootcamp, "## 一、通识培训", "## 二、排课节奏")
    table = find_table(tables_in(section), "维度", "一天营")
    if not table:
        raise ValueError("bootcamp overview table missing")
    header, rows = table
    plan_names = [
        clean_inline(h) for h in header[1:] if clean_inline(h) not in ("", "维度")
    ]
    by_label: dict[str, dict[str, str]] = {}
    for row in rows:
        label = clean_inline(cell(row, 0))
        if label:
            by_label[label] = {
                plan_names[i]: clean_inline(cell(row, i + 1)) for i in range(len(plan_names))
            }
    plans = []
    for i, name in enumerate(plan_names):
        def from_label(label: str) -> str:
            for key, vals in by_label.items():
                if label in key:
                    return vals.get(name, "")
            return ""

        outline = ""
        for key, vals in by_label.items():
            if "大纲" in key:
                outline = vals.get(name, "")
                break
        if not outline:
            for key, vals in by_label.items():
                if "大纲" in key:
                    outline = vals.get(name, "")
        # Extract the first linked outline for this plan from the whole section.
        link = first_link(outline)
        if not link:
            # try table header row values again in any row containing 大纲
            link = None
        plans.append(
            {
                "id": f"plan-{i}",
                "name": name,
                "duration": from_label("总学时"),
                "allocation": from_label("学时分配"),
                "mainline": from_label("结业算子主线") or from_label("结业算子"),
                "audience": from_label("目标学员"),
                "prerequisites": from_label("前置要求"),
                "outcome": from_label("结业标准"),
                "outline": link[1] if link else "",
                "outlineTitle": link[0] if link else "",
            }
        )
    # The link row is not always selected by the simple header match above;
    # recover outlines directly from the canonical syllabus files.
    syllabus = {
        "一天营": "standard_course/01_bootcamp/syllabus_one_day_bootcamp.md",
        "两天营": "standard_course/01_bootcamp/syllabus_two_days_bootcamp.md",
        "两周营": "standard_course/01_bootcamp/syllabus_two_weeks_bootcamp.md",
        "四周营": "standard_course/01_bootcamp/syllabus_four_weeks_bootcamp.md",
    }
    for plan in plans:
        if not plan["outline"] and plan["name"] in syllabus:
            plan["outline"] = resolve_url(syllabus[plan["name"]], repo, branch)
    return plans


def parse_bootcamp_topics(bootcamp: list[str], repo: str, branch: str) -> list[dict[str, str]]:
    section = section_between(bootcamp, "专题培训清单", "## 一、通识培训")
    table = find_table(tables_in(section), "专题", "大纲状态")
    if not table:
        table = find_table(tables_in(section), "专题", "状态")
    out = []
    if table:
        _, rows = table
        for row in rows:
            title = clean_inline(cell(row, 1))
            if not title:
                continue
            status_text = clean_inline(cell(row, 2))
            material = cell(row, 3)
            link = first_link(material) or first_link(cell(row, 2))
            out.append(
                {
                    "title": strip_emoji(title),
                    "status": status_text,
                    "ready": "已就绪" in status_text,
                    "link": resolve_url(
                        link[1], repo, branch, "standard_course/01_bootcamp"
                    )
                    if link
                    else "",
                    "linkTitle": link[0] if link else "",
                }
            )
    return out


def parse_traditional(source: Path, repo: str, branch: str) -> list[dict[str, str]]:
    p = source / "standard_course" / "02_traditional_courses" / "README.md"
    lines = p.read_text(errors="ignore").splitlines()
    section = section_between(lines, "## 一、课程清单", "## 二、体系结构课三幕剧")
    table = find_table(tables_in(section), "传统课程", "融入模式")
    out = []
    if not table:
        raise ValueError("traditional course table missing")
    for row in table[1]:
        title = clean_inline(cell(row, 0))
        if not title:
            continue
        # Separate the parenthetical audience/teaching context into a subtitle.
        subtitle = ""
        mm = re.match(r"^(.*?)(（[^（）].*）)$", title)
        if mm and len(mm.group(1)) < 50:
            title, subtitle = mm.group(1).strip(), mm.group(2).strip("（）")
        link = first_link(cell(row, 3))
        out.append(
            {
                "title": title,
                "subtitle": subtitle,
                "mode": clean_inline(cell(row, 1)),
                "delivery": clean_inline(cell(row, 2)),
                "path": resolve_url(
                    link[1], repo, branch, "standard_course/02_traditional_courses"
                )
                if link
                else "",
            }
        )
    return out


def parse_brand(source: Path, repo: str, branch: str) -> dict[str, list[dict[str, str]]]:
    p = source / "standard_course" / "03-cann-signature-courses" / "README.md"
    lines = p.read_text(errors="ignore").splitlines()
    section = section_between(lines, "## 一、品牌课程体系总表", "## 二、知识地图层级覆盖矩阵")
    table = find_table(tables_in(section), "课程名称", "理论", "实践")
    general, professional = [], []
    if not table:
        raise ValueError("brand course table missing")
    header, rows = table
    for row in rows:
        title = clean_inline(cell(row, 1))
        if not title:
            continue
        year = clean_inline(cell(row, 0))
        theory = clean_inline(cell(row, 2))
        practice = clean_inline(cell(row, 3))
        status = ""
        if "已排课" in title:
            status = "已排课"
        elif "🆕" in title:
            status = "规划中"
        title = strip_emoji(title).replace("✅", "").strip()
        title = re.sub(r"\s*(?:已排课|规划中)\s*$", "", title).strip()
        item = {
            "title": title,
            "year": year,
            "theory": theory,
            "practice": practice,
            "level": clean_inline(cell(row, 4)),
            "stack": clean_inline(cell(row, 5)),
            "status": status or "规划中",
            "path": "",
        }
        if title.startswith("人工智能基本原理与工程实践"):
            general.append(item)
        else:
            professional.append(item)
    return {"general": general, "professional": professional}


def parse_collaboration(readme: list[str], repo: str, branch: str) -> list[dict[str, str]]:
    section = section_between(readme, "## 🤝 课程共建专区", "## 🔗 配套生态")
    table = find_table(tables_in(section), "课程大类", "贡献学校", "课程")
    out = []
    if not table:
        raise ValueError("course collaboration table missing")
    for row in table[1]:
        title = clean_inline(cell(row, 2))
        if not title:
            continue
        link = first_link(cell(row, 2))
        status = strip_emoji(clean_inline(cell(row, 3)))
        out.append(
            {
                "category": clean_inline(cell(row, 0)),
                "school": clean_inline(cell(row, 1)),
                "title": title,
                "status": status,
                "path": resolve_url(link[1], repo, branch) if link else "",
            }
        )
    return out


def parse_teaching(readme: list[str], source: Path, repo: str, branch: str) -> dict[str, Any]:
    bootcamp_path = source / "standard_course" / "01_bootcamp" / "README.md"
    bootcamp = bootcamp_path.read_text(errors="ignore").splitlines()
    general = parse_bootcamp_general(bootcamp, repo, branch)
    topics = parse_bootcamp_topics(bootcamp, repo, branch)
    traditional = parse_traditional(source, repo, branch)
    brand = parse_brand(source, repo, branch)
    collaboration = parse_collaboration(readme, repo, branch)
    return {
        "general": general,
        "topics": topics,
        "traditional": traditional,
        "brandGeneral": brand["general"],
        "brandProfessional": brand["professional"],
        "collaboration": collaboration,
        "atomic": parse_atomic(readme),
        "links": {
            "bootcamp": resolve_url("standard_course/01_bootcamp/README.md", repo, branch),
            "traditional": resolve_url("standard_course/02_traditional_courses/README.md", repo, branch),
            "brand": resolve_url("standard_course/03-cann-signature-courses/README.md", repo, branch),
            "atomic": resolve_url("standard_course/00_atomic_courses/README.md", repo, branch),
            "guide": resolve_url("contrib/tutorials/README.md", repo, branch),
            "newBooks": resolve_url("standard_course/04_new_books/README.md", repo, branch),
        },
    }


# ---------------------------------------------------------------------------
# Materials and contribution
# ---------------------------------------------------------------------------


def parse_blogs(readme: list[str], repo: str, branch: str) -> list[dict[str, str]]:
    start = next(i for i, l in enumerate(readme) if "查看全部技术博客" in l)
    end = next(i for i, l in enumerate(readme) if '<a id="research-cases"></a>' in l)
    text = "\n".join(readme[start:end])
    category = ""
    out = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", text, flags=re.S | re.I):
        if re.search(r"<th[^>]*colspan", r, flags=re.I):
            category = clean_inline(re.sub(r"<[^>]+>", "", r))
            continue
        cells = re.findall(r"<td[^>]*>(.*?)</td>", r, flags=re.S | re.I)
        if len(cells) < 3:
            continue
        title_raw, desc_raw, date_raw = cells[:3]
        link = first_html_link(title_raw)
        if not link:
            continue
        title = clean_inline(link[0])
        desc = clean_inline(desc_raw)
        date = clean_inline(date_raw)
        tag_words = []
        hay = f"{title} {desc}".lower()
        for label, pattern in [
            ("Ascend C", r"ascend\s*c|ascendc"),
            ("算子", r"算子|kernel|matmul|attention"),
            ("推理", r"推理|inference|vllm|decode|kv"),
            ("训练", r"训练|training|rl|sft|lora"),
            ("量化", r"量化|quant|fp8|int8"),
            ("通信", r"通信|通信|hccl|hixl|rdma"),
            ("图引擎", r"图模式|图编译|graphex|ge |graph"),
            ("性能优化", r"优化|调优|性能|throughput|latency"),
        ]:
            if re.search(pattern, hay):
                tag_words.append(label)
        tags = []
        for candidate in [category, *tag_words]:
            if candidate and candidate not in tags:
                tags.append(candidate)
        out.append(
            {
                "title": title,
                "desc": desc[:200],
                "date": date,
                "category": category,
                "tags": tags[:3] or ([category] if category else []),
                "path": resolve_url(link[1], repo, branch),
            }
        )
    return dedupe(out, ("title", "path"))


def parse_research_cases(source: Path, repo: str, branch: str) -> list[dict[str, Any]]:
    p = source / "contrib" / "blogs" / "research_cases" / "README.md"
    lines = p.read_text(errors="ignore").splitlines()
    section = section_between(lines, "## 案例列表", "## 贡献者列表")
    table = find_table(tables_in(section), "案例名称", "作者")
    out = []
    if not table:
        return out
    for row in table[1]:
        link = first_link(cell(row, 0))
        if not link:
            continue
        title = clean_inline(link[0])
        author = clean_inline(cell(row, 1))
        desc = clean_inline(cell(row, 2))
        date = clean_inline(cell(row, 3))
        out.append(
            {
                "title": title,
                "author": author,
                "desc": desc,
                "date": date,
                "path": resolve_url(
                    link[1], repo, branch, "contrib/blogs/research_cases"
                ),
                "tags": tags_for_text(f"{title} {desc}")[:3],
            }
        )
    return out


def tags_for_text(text: str) -> list[str]:
    hay = text.lower()
    tags = []
    for label, pattern in [
        ("Qwen3-VL", r"qwen3[\s-]*vl"),
        ("LoRA", r"lora"),
        ("NPU", r"npu|昇腾|ascend"),
        ("论文复现", r"复现|论文"),
        ("推理", r"推理|inference"),
        ("算子优化", r"算子|kernel|double\s*buffer"),
        ("量化", r"量化|quant"),
        ("多模态", r"多模态|视觉|vision"),
    ]:
        if re.search(pattern, hay):
            tags.append(label)
    return tags


def parse_contribution(readme: list[str], repo: str, branch: str) -> dict[str, Any]:
    section = section_between(readme, "## 🤝 参与贡献", "## 🔥 Latest News")
    table = find_table(tables_in(section), "渠道", "入口")
    channels = []
    if table:
        for row in table[1]:
            title = clean_inline(cell(row, 0))
            link = first_link(cell(row, 1))
            if title and link:
                channels.append({"title": title, "url": resolve_url(link[1], repo, branch)})
    first_paragraph = next(
        (clean_inline(l) for l in section if l.strip() and not l.strip().startswith((">", "|", "#", "-"))),
        "",
    )
    # The first body paragraph repeats the contribution invitation.
    intro = next(
        (clean_inline(l) for l in section if "欢迎贡献" in l),
        "欢迎贡献教程、文档与案例，一起建设开放的 CANN 学习社区。",
    )
    links = {c["title"]: c["url"] for c in channels}
    return {
        "intro": intro,
        "channels": channels,
        "guide": resolve_url("CONTRIBUTING.md", repo, branch),
        "community": "https://gitcode.com/cann/community",
        "issues": links.get("提问 / 反馈 Bug") or links.get("提问/反馈Bug") or f"{repo}/issues",
        "discussions": links.get("交流讨论") or f"{repo}/discussions",
        "wiki": links.get("技术专栏") or f"{repo}/wiki",
    }


def parse_ecosystem(readme: list[str], repo: str, branch: str) -> list[dict[str, str]]:
    section = section_between(readme, "## 🔗 配套生态", "## 📝 技术博客")
    table = find_table(tables_in(section), "平台", "说明")
    out = []
    if table:
        for row in table[1]:
            name_cell = cell(row, 1)
            link = first_link(name_cell)
            title = clean_inline(name_cell)
            if not title:
                continue
            out.append(
                {
                    "title": title,
                    "desc": clean_inline(cell(row, 2)),
                    "url": resolve_url(link[1], repo, branch) if link else "",
                    "badge": clean_inline(cell(row, 0)).strip("🔬🏋️📖🧪"),
                }
            )
    return out


def parse_version(readme: list[str]) -> dict[str, str]:
    section = section_between(readme, "## 📄 版本与信息", "<!--") if "<!--" in "\n".join(readme) else []
    if not section:
        section = next(
            (readme[i:] for i, l in enumerate(readme) if l.startswith("## 📄 版本与信息")),
            [],
        )
    table = find_table(tables_in(section), "CANN 版本", "验证日期")
    if table:
        row = table[1][0]
        return {"version": clean_inline(cell(row, 0)), "date": clean_inline(cell(row, 1))}
    return {"version": "", "date": ""}


def parse_knowledge_map(
    readme: list[str], repo: str, branch: str
) -> list[dict[str, Any]]:
    """Parse the HTML knowledge map and group rows into four learning lanes.

    The upstream document periodically adds rows.  Instead of hard-coding a
    snapshot we preserve every row and attach it to one of four stable lanes.
    """
    start = next(i for i, l in enumerate(readme) if "### 全栈课程体系地图" in l)
    end = next(i for i, l in enumerate(readme) if '<a id="university"></a>' in l)
    raw = "\n".join(readme[start:end])
    m = re.search(r"<table>.*?</table>", raw, flags=re.S | re.I)
    if not m:
        raise ValueError("knowledge map table missing")
    table = m.group(0)
    rows_html = re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S | re.I)
    names: list[str] = []
    for r in rows_html:
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, flags=re.S | re.I)
        if not cells:
            continue
        if "技术领域" in cells[0]:
            continue
        lane_raw = clean_inline(cells[0])
        if not lane_raw:
            continue
        # one or more <a> links per difficulty column
        levels = []
        for cellhtml in (cells[1:4] + ["", "", ""])[:3]:
            links = []
            for href, label in re.findall(
                r'<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', cellhtml, flags=re.S | re.I
            ):
                text = clean_inline(label)
                if text and text not in ("🚧",):
                    links.append(
                        {
                            "title": text,
                            "path": resolve_url(href, repo, branch),
                        }
                    )
            levels.append(links)
        names.append((lane_raw, levels))

    lane_defs = [
        ("AI 应用", ("应用开发", "AI 应用开发", "推荐系统")),
        ("AI 框架", ("大模型训练", "大模型推理", "图框架")),
        ("算子开发", ("Ascend C", "PyASC", "PyPTO", "Ascend 950", "CANNBot")),
        ("通信与工具", ("通信",)),
    ]
    lanes = []
    used = set()
    for lane_name, keywords in lane_defs:
        lane_rows = []
        for raw_name, levels in names:
            if raw_name in used:
                continue
            if any(k.lower() in raw_name.lower() for k in keywords):
                lane_rows.append({"name": strip_emoji(raw_name), "levels": levels})
                used.add(raw_name)
        if lane_rows:
            lanes.append({"name": lane_name, "rows": lane_rows})
    # Anything not matched should not disappear from the map.
    leftovers = [
        {"name": strip_emoji(n), "levels": lv} for n, lv in names if n not in used
    ]
    if leftovers:
        lanes.append({"name": "更多方向", "rows": leftovers})
    def flatten_levels(lane: dict[str, Any]) -> list[list[dict[str, str]]]:
        result: list[list[dict[str, str]]] = [[], [], []]
        for row in lane["rows"]:
            for i in range(3):
                for link in row["levels"][i]:
                    if link not in result[i]:
                        result[i].append(link)
        return result

    return [
        {"name": lane["name"], "rows": lane["rows"], "levels": flatten_levels(lane)}
        for lane in lanes
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=None, help="local checkout of the GitCode repo")
    parser.add_argument("--repo", default=SOURCE_REPO)
    parser.add_argument("--branch", default=SOURCE_BRANCH)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "site.json",
    )
    parser.add_argument(
        "--js-out",
        type=Path,
        default=None,
        help="optional JS wrapper for file:// previews",
    )
    args = parser.parse_args()

    # Browser URLs must not carry the clone-only ".git" suffix.  Normalising
    # here keeps links generated by both local runs and CI identical.
    args.repo = args.repo.rstrip("/")
    if args.repo.endswith(".git"):
        args.repo = args.repo[:-4]

    source, tmp = get_source(args.source, args.repo, args.branch)
    try:
        git_meta = meta_for(source)
        readme = (source / "README.md").read_text(errors="ignore").splitlines()
        tracks = parse_tracks(readme, args.repo, git_meta["branch"] or args.branch)
        first = parse_first_course(
            readme,
            source,
            git_meta,
            args.repo,
            git_meta["branch"] or args.branch,
        )
        prereqs, short_prereqs = parse_prerequisites(readme)
        news = parse_news(readme, args.repo, args.branch)
        teaching = parse_teaching(readme, source, args.repo, args.branch)
        blogs = parse_blogs(readme, args.repo, args.branch)
        research = parse_research_cases(source, args.repo, args.branch)
        contribution = parse_contribution(readme, args.repo, args.branch)
        ecosystem = parse_ecosystem(readme, args.repo, args.branch)
        knowledge = parse_knowledge_map(
            readme, args.repo, git_meta["branch"] or args.branch
        )
        version = parse_version(readme)
        intro = ""
        for line in readme:
            if line.startswith("> cann-learning-hub 是"):
                intro = clean_inline(line)
                intro = re.match(r"(.+?。)", intro)
                intro = intro.group(1) if intro else clean_inline(line)
                break
        blog_stats = OrderedDict()
        for b in blogs:
            blog_stats[b["category"]] = blog_stats.get(b["category"], 0) + 1
        stage_total = 1 + sum(len(t["stages"]) for t in tracks)
        stats = {
            "blogs": len(blogs),
            "researchers": len(research),
            "tracks": len(tracks),
            "collaborations": len(teaching["collaboration"]),
            "atomic": teaching["atomic"]["total"],
            "blogCategories": blog_stats,
        }
        data = {
            "meta": {
                "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": {
                    "name": "cann/cann-learning-hub",
                    "url": args.repo,
                    "branch": git_meta["branch"] or args.branch,
                    "commit": git_meta["commit"],
                    "commitTitle": git_meta["commitTitle"],
                    "commitDate": git_meta["commitDate"],
                    "display": repo_for_display(args.repo),
                    "readme": resolve_url("README.md", args.repo, git_meta["branch"] or args.branch),
                },
                "cannVersion": version["version"],
                "cannVersionDate": version["date"],
                "stats": stats,
                "stageTotal": stage_total,
            },
            "intro": intro,
            "firstCourse": first,
            "news": news,
            "prerequisites": prereqs,
            "prerequisitesShort": short_prereqs,
            "tracks": tracks,
            "knowledgeMap": knowledge,
            "teaching": teaching,
            "materials": {
                "research": research,
                "blogs": blogs,
                "blogTotal": len(blogs),
                "note": "技术博客按最后更新时间收录，点击卡片前往 GitCode 阅读原文。",
            },
            "ecosystem": ecosystem,
            "contribution": contribution,
            "links": {
                "repo": args.repo,
                "issues": contribution["issues"],
                "discussions": contribution["discussions"],
                "wiki": contribution["wiki"],
                "guide": contribution["guide"],
                "community": contribution["community"],
                "judge": next((x["url"] for x in ecosystem if "CANNJudge" in x["title"]), ""),
                "lab": next((x["url"] for x in ecosystem if "CANNLab" in x["title"]), ""),
                "competition": next((x["url"] for x in ecosystem if "大赛" in x["title"]), ""),
                "pathSkill": "downloads/cann-learning-journey-gitcode.zip",
            },
            "sections": {
                "teachingIntro": "以原子课程为基础积木，支撑启航营、传统学科课程、CANN 品牌课程与教材四大课程形态，覆盖从短期集训到高校学分课的完整教学路径。",
                "materialsIntro": "行业与科研实战案例，持续收录 CANN 实践与科研成果",
            },
        }
        # A scheduled run that sees no upstream changes must not create an
        # empty daily commit just because its clock changed.  Keep the previous
        # generatedAt when every other byte of the payload is identical.
        if args.out.exists():
            try:
                previous = json.loads(args.out.read_text(encoding="utf-8"))
                old_stamp = previous.get("meta", {}).get("generatedAt")
                current_copy = json.loads(json.dumps(data, ensure_ascii=False))
                previous_copy = json.loads(json.dumps(previous, ensure_ascii=False))
                current_copy.get("meta", {}).pop("generatedAt", None)
                previous_copy.get("meta", {}).pop("generatedAt", None)
                if old_stamp and current_copy == previous_copy:
                    data["meta"]["generatedAt"] = old_stamp
            except Exception as exc:
                print(f"[sync] previous data could not be compared: {exc}", file=sys.stderr)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        args.out.write_text(payload + "\n", encoding="utf-8")
        if args.js_out:
            args.js_out.parent.mkdir(parents=True, exist_ok=True)
            args.js_out.write_text(
                "/* Generated by scripts/sync_content.py — do not edit by hand. */\n"
                "window.CANN_HUB_DATA = "
                + payload
                + ";\n",
                encoding="utf-8",
            )
        print(
            "[sync] wrote",
            args.out,
            f"({args.out.stat().st_size // 1024} KB)",
            "| tracks",
            len(tracks),
            "| stages",
            stage_total,
            "| blogs",
            len(blogs),
            "| research",
            len(research),
            "| teaching collaborations",
            len(teaching["collaboration"]),
        )
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
