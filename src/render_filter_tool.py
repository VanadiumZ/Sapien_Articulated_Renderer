#!/usr/bin/env python3
"""Local browser UI for manually filtering rendered object videos."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parent
DEFAULT_RENDER_DIR = ROOT / "outputs" / "top5_render"
DEFAULT_DATASET_DIR = ROOT / "filtered_dataset"
LABEL_FILENAME = "manual_filter_labels.json"


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Render Filter</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --text: #18212f;
      --muted: #677283;
      --line: #d9e0ea;
      --keep: #15803d;
      --delete: #c62828;
      --adjust: #b7791f;
      --focus: #2563eb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: Arial, "Microsoft YaHei", sans-serif;
    }
    .app {
      width: min(1180px, calc(100% - 32px));
      margin: 0 auto;
      padding: 24px 0 32px;
    }
    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 16px;
    }
    h1 {
      margin: 0;
      font-size: 24px;
      line-height: 1.2;
      letter-spacing: 0;
    }
    .subtle {
      color: var(--muted);
      font-size: 14px;
    }
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 16px;
      align-items: start;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 8px 26px rgba(20, 31, 50, 0.07);
    }
    .video-panel {
      overflow: hidden;
    }
    .video-wrap {
      background: #0d1117;
      aspect-ratio: 16 / 9;
      display: grid;
      place-items: center;
    }
    video {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    .meta {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      padding: 14px;
      border-top: 1px solid var(--line);
    }
    .field {
      min-width: 0;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fbfcff;
    }
    .label {
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }
    .value {
      font-size: 16px;
      font-weight: 700;
      overflow-wrap: anywhere;
    }
    .side {
      padding: 16px;
    }
    .progress-text {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .bar {
      height: 12px;
      border-radius: 999px;
      background: #e6ebf2;
      overflow: hidden;
      margin-bottom: 12px;
    }
    .bar > div {
      height: 100%;
      width: 0%;
      background: var(--focus);
      transition: width 160ms ease;
    }
    .counts {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin: 14px 0;
    }
    .count {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px;
      background: #fbfcff;
      text-align: center;
    }
    .count strong { display: block; font-size: 20px; }
    .actions {
      display: grid;
      gap: 10px;
      margin-top: 12px;
    }
    button {
      appearance: none;
      border: 0;
      border-radius: 8px;
      color: white;
      font-size: 18px;
      font-weight: 800;
      padding: 14px 16px;
      cursor: pointer;
      min-height: 52px;
    }
    button:focus-visible {
      outline: 3px solid rgba(37, 99, 235, 0.35);
      outline-offset: 2px;
    }
    .keep { background: var(--keep); }
    .delete { background: var(--delete); }
    .adjust { background: var(--adjust); color: #1f1603; }
    .nav {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 14px;
    }
    .nav button {
      background: #344054;
      font-size: 15px;
      min-height: 44px;
      padding: 10px 12px;
    }
    .status {
      margin-top: 12px;
      min-height: 20px;
      color: var(--muted);
      font-size: 14px;
    }
    .list {
      margin-top: 16px;
      max-height: 260px;
      overflow: auto;
      border-top: 1px solid var(--line);
      padding-top: 10px;
    }
    .row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 4px;
      border-bottom: 1px solid #edf1f6;
      font-size: 13px;
    }
    .pill {
      border-radius: 999px;
      padding: 2px 8px;
      color: white;
      font-weight: 700;
      text-transform: uppercase;
      font-size: 11px;
    }
    .pill.keep { background: var(--keep); }
    .pill.delete { background: var(--delete); }
    .pill.adjust { background: var(--adjust); color: #1f1603; }
    @media (max-width: 860px) {
      .layout { grid-template-columns: 1fr; }
      header { align-items: flex-start; flex-direction: column; }
      .meta { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main class="app">
    <header>
      <div>
        <h1>Render 人工筛选</h1>
        <div class="subtle">结果会实时保存到 manual_filter_labels.json</div>
      </div>
      <div class="subtle" id="pathText"></div>
    </header>

    <section class="layout">
      <div class="panel video-panel">
        <div class="video-wrap">
          <video id="video" controls autoplay muted loop playsinline></video>
        </div>
        <div class="meta">
          <div class="field">
            <div class="label">物体编号</div>
            <div class="value" id="objectId">-</div>
          </div>
          <div class="field">
            <div class="label">类别</div>
            <div class="value" id="category">-</div>
          </div>
          <div class="field">
            <div class="label">当前标记</div>
            <div class="value" id="decision">未处理</div>
          </div>
        </div>
      </div>

      <aside class="panel side">
        <div class="progress-text">
          <span>处理进度</span>
          <span id="progressText">0 / 0</span>
        </div>
        <div class="bar"><div id="progressBar"></div></div>
        <div class="subtle" id="currentIndex">当前 0 / 0</div>

        <div class="counts">
          <div class="count"><strong id="keepCount">0</strong><span>keep</span></div>
          <div class="count"><strong id="deleteCount">0</strong><span>delete</span></div>
          <div class="count"><strong id="adjustCount">0</strong><span>adjust</span></div>
        </div>

        <div class="actions">
          <button class="keep" data-action="keep">Keep</button>
          <button class="delete" data-action="delete">Delete</button>
          <button class="adjust" data-action="adjust">Adjust</button>
        </div>

        <div class="nav">
          <button id="prevBtn">上一个</button>
          <button id="nextBtn">下一个</button>
        </div>
        <div class="status" id="status"></div>
        <div class="list" id="recent"></div>
      </aside>
    </section>
  </main>

  <script>
    const state = { items: [], labels: {}, index: 0, renderDir: "" };
    const $ = (id) => document.getElementById(id);

    async function api(path, options) {
      const res = await fetch(path, options);
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    }

    function baseCounts() {
      const counts = { keep: 0, delete: 0, adjust: 0 };
      for (const value of Object.values(state.labels)) {
        if (counts[value.decision] !== undefined) counts[value.decision]++;
      }
      return counts;
    }

    function firstUnlabeledIndex() {
      const idx = state.items.findIndex((item) => !state.labels[item.key]);
      return idx === -1 ? 0 : idx;
    }

    function render() {
      const total = state.items.length;
      const item = state.items[state.index];
      const processed = Object.keys(state.labels).length;
      const pct = total ? Math.round((processed / total) * 100) : 0;
      const counts = baseCounts();

      $("pathText").textContent = state.renderDir;
      $("progressText").textContent = `${processed} / ${total} (${pct}%)`;
      $("progressBar").style.width = `${pct}%`;
      $("currentIndex").textContent = total ? `当前 ${state.index + 1} / ${total}` : "当前 0 / 0";
      $("keepCount").textContent = counts.keep;
      $("deleteCount").textContent = counts.delete;
      $("adjustCount").textContent = counts.adjust;

      if (!item) {
        $("objectId").textContent = "-";
        $("category").textContent = "-";
        $("decision").textContent = "没有找到视频";
        $("video").removeAttribute("src");
        $("video").load();
        return;
      }

      const label = state.labels[item.key];
      $("objectId").textContent = item.object_id;
      $("category").textContent = item.category || "Unknown";
      $("decision").textContent = label ? label.decision : "未处理";

      const video = $("video");
      const nextSrc = `/media/${encodeURIComponent(item.video_path)}`;
      if (video.getAttribute("src") !== nextSrc) {
        video.src = nextSrc;
        video.load();
        video.play().catch(() => {});
      }

      $("prevBtn").disabled = state.index <= 0;
      $("nextBtn").disabled = state.index >= total - 1;
      renderRecent();
    }

    function renderRecent() {
      const rows = Object.entries(state.labels)
        .sort((a, b) => (b[1].updated_at || 0) - (a[1].updated_at || 0))
        .slice(0, 12)
        .map(([key, label]) => `<div class="row"><span>${key}</span><span class="pill ${label.decision}">${label.decision}</span></div>`)
        .join("");
      $("recent").innerHTML = rows || `<div class="subtle">还没有标记记录</div>`;
    }

    async function mark(decision) {
      const item = state.items[state.index];
      if (!item) return;
      $("status").textContent = "保存中...";
      const data = await api("/api/label", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key: item.key, decision })
      });
      state.labels = data.labels;
      $("status").textContent = `已保存 ${item.key}: ${decision}`;
      const next = state.items.findIndex((candidate, idx) => idx > state.index && !state.labels[candidate.key]);
      if (next !== -1) state.index = next;
      else if (state.index < state.items.length - 1) state.index++;
      render();
    }

    async function init() {
      try {
        const data = await api("/api/items");
        state.items = data.items;
        state.labels = data.labels;
        state.renderDir = data.render_dir;
        state.index = firstUnlabeledIndex();
        render();
      } catch (error) {
        $("status").textContent = error.message;
      }
    }

    document.querySelectorAll("[data-action]").forEach((button) => {
      button.addEventListener("click", () => mark(button.dataset.action));
    });
    $("prevBtn").addEventListener("click", () => { state.index = Math.max(0, state.index - 1); render(); });
    $("nextBtn").addEventListener("click", () => { state.index = Math.min(state.items.length - 1, state.index + 1); render(); });
    document.addEventListener("keydown", (event) => {
      if (event.target && ["INPUT", "TEXTAREA"].includes(event.target.tagName)) return;
      if (event.key === "1") mark("keep");
      if (event.key === "2") mark("delete");
      if (event.key === "3") mark("adjust");
      if (event.key === "ArrowLeft") { state.index = Math.max(0, state.index - 1); render(); }
      if (event.key === "ArrowRight") { state.index = Math.min(state.items.length - 1, state.index + 1); render(); }
    });
    init();
  </script>
</body>
</html>
"""


def base_object_id(name: str) -> str:
    match = re.match(r"^(\d+)", name)
    return match.group(1) if match else name


def read_json(path: Path, fallback):
    try:
      with path.open("r", encoding="utf-8") as file:
          return json.load(file)
    except FileNotFoundError:
        return fallback
    except json.JSONDecodeError:
        return fallback


def collect_items(render_dir: Path, dataset_dir: Path) -> list[dict]:
    items: list[dict] = []
    if not render_dir.exists():
        return items

    for object_dir in sorted(path for path in render_dir.iterdir() if path.is_dir()):
        video_path = object_dir / "view_0" / "video.mp4"
        if not video_path.exists():
            continue

        object_id = base_object_id(object_dir.name)
        dataset_meta = read_json(dataset_dir / object_id / "meta.json", {})
        render_meta = read_json(object_dir / "meta.json", {})
        category = dataset_meta.get("model_cat") or dataset_meta.get("category") or "Unknown"
        joint_name = render_meta.get("joint_name", "")

        items.append({
            "key": object_dir.name,
            "object_id": object_id,
            "category": category,
            "joint_name": joint_name,
            "video_path": video_path.relative_to(ROOT).as_posix(),
        })

    return items


class App:
    def __init__(self, render_dir: Path, dataset_dir: Path) -> None:
        self.render_dir = render_dir.resolve()
        self.dataset_dir = dataset_dir.resolve()
        self.label_path = self.render_dir / LABEL_FILENAME

    def load_labels(self) -> dict:
        data = read_json(self.label_path, {})
        if isinstance(data, dict) and "labels" in data:
            return data["labels"]
        return data if isinstance(data, dict) else {}

    def save_label(self, key: str, decision: str) -> dict:
        if decision not in {"keep", "delete", "adjust"}:
            raise ValueError("decision must be keep, delete, or adjust")
        labels = self.load_labels()
        labels[key] = {"decision": decision, "updated_at": time.time()}
        payload = {
            "render_dir": str(self.render_dir),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "labels": labels,
        }
        self.label_path.parent.mkdir(parents=True, exist_ok=True)
        with self.label_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
        return labels


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RenderFilter/1.0"

        def log_message(self, fmt, *args):
            print("%s - %s" % (self.address_string(), fmt % args))

        def send_json(self, data, status=HTTPStatus.OK):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                body = HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/items":
                items = collect_items(app.render_dir, app.dataset_dir)
                self.send_json({
                    "items": items,
                    "labels": app.load_labels(),
                    "render_dir": str(app.render_dir),
                    "label_path": str(app.label_path),
                })
                return

            if parsed.path.startswith("/media/"):
                rel = unquote(parsed.path[len("/media/"):])
                self.serve_media((ROOT / rel).resolve())
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/label":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                key = str(payload["key"])
                decision = str(payload["decision"])
                labels = app.save_label(key, decision)
                self.send_json({"ok": True, "labels": labels})
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def serve_media(self, path: Path):
            try:
                path.relative_to(ROOT)
            except ValueError:
                self.send_error(HTTPStatus.FORBIDDEN, "Outside workspace")
                return
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Media not found")
                return

            file_size = path.stat().st_size
            range_header = self.headers.get("Range")
            start, end = 0, file_size - 1
            status = HTTPStatus.OK

            if range_header:
                match = re.match(r"bytes=(\d*)-(\d*)", range_header)
                if match:
                    if match.group(1):
                        start = int(match.group(1))
                    if match.group(2):
                        end = int(match.group(2))
                    status = HTTPStatus.PARTIAL_CONTENT

            start = max(0, min(start, file_size - 1))
            end = max(start, min(end, file_size - 1))
            chunk_size = end - start + 1
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(chunk_size))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()

            with path.open("rb") as file:
                file.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    data = file.read(min(1024 * 1024, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start a local render filtering UI.")
    parser.add_argument("--render-dir", type=Path, default=DEFAULT_RENDER_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    app = App(args.render_dir, args.dataset_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Render filter UI: http://{args.host}:{args.port}")
    print(f"Render dir: {app.render_dir}")
    print(f"Labels: {app.label_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
