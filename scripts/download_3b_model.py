"""
Tulga AI Workbench — Спринт 3: Загрузчик Qwen2.5-3B-Instruct GGUF (Q4_K_M)
с поддержкой докачки (HTTP Range + .part файл) и индикатором прогресса в консоли.

Использует только стандартную библиотеку Python (urllib).
Примеры запуска:
    .\\venv\\Scripts\\python.exe scripts/download_3b_model.py --check-only
    .\\venv\\Scripts\\python.exe scripts/download_3b_model.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
DEFAULT_DEST_PATH = PROJECT_ROOT / "models_gguf" / DEFAULT_FILENAME
DEFAULT_URL = f"https://huggingface.co/{DEFAULT_REPO_ID}/resolve/main/{DEFAULT_FILENAME}"

CHUNK_SIZE = 1024 * 1024  # 1 MiB
MIN_VALID_GGUF_BYTES = 1_500_000_000  # ~1.5 GB минимальный порог для 3B Q4_K_M (~2.0-2.1 GB)


def _format_bytes(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _render_progress(downloaded: int, total: int | None, speed_mb_s: float) -> str:
    if total and total > 0:
        pct = min(100.0, (downloaded / total) * 100.0)
        bar_len = 28
        filled = int(round(bar_len * pct / 100.0))
        bar = "#" * filled + "-" * (bar_len - filled)
        rem_mb = max(0.0, (total - downloaded) / (1024.0 * 1024.0))
        eta_str = f"{rem_mb / speed_mb_s:.0f}s" if speed_mb_s > 0.05 else "--"
        return (
            f"\r[{bar}] {pct:5.1f}% | {_format_bytes(downloaded)} / {_format_bytes(total)} "
            f"| {speed_mb_s:5.2f} MB/s | ETA {eta_str}   "
        )
    return f"\rDownloaded: {_format_bytes(downloaded)} | {speed_mb_s:5.2f} MB/s   "


def check_model_status(dest_path: Path) -> dict[str, object]:
    """Проверяет локальное наличие GGUF-модели и .part-файла без сетевых обращений."""
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    exists = dest_path.exists()
    size_bytes = dest_path.stat().st_size if exists else 0
    part_exists = part_path.exists()
    part_bytes = part_path.stat().st_size if part_exists else 0

    status = {
        "dest_path": str(dest_path),
        "exists": exists,
        "size_bytes": size_bytes,
        "size_human": _format_bytes(size_bytes),
        "looks_complete": exists and size_bytes >= MIN_VALID_GGUF_BYTES,
        "part_exists": part_exists,
        "part_bytes": part_bytes,
        "part_human": _format_bytes(part_bytes),
    }
    return status


def download_with_resume(
    url: str,
    dest_path: Path,
    max_retries: int = 6,
    timeout: float = 30.0,
    hf_token: str = "",
) -> Path:
    """Скачивает файл по HTTP с поддержкой Range-докачки через временный .part-файл."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    if dest_path.exists() and dest_path.stat().st_size >= MIN_VALID_GGUF_BYTES:
        print(f"[OK] Модель уже скачана: {dest_path} ({_format_bytes(dest_path.stat().st_size)})")
        return dest_path

    token = (hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()

    for attempt in range(1, max_retries + 1):
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {
            "User-Agent": "TulgaAIWorkbench/3.0 (resumable-gguf-downloader)",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"
            print(f"[Resume] Попытка {attempt}/{max_retries}: докачка с {_format_bytes(existing_bytes)}...")
        else:
            print(f"[Download] Попытка {attempt}/{max_retries}: {url}")

        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                content_len_hdr = resp.headers.get("Content-Length")
                content_range_hdr = resp.headers.get("Content-Range", "")

                # Определяем режим записи (append при 206 Partial Content, иначе заново)
                if status_code == 206 and existing_bytes > 0:
                    mode = "ab"
                    downloaded = existing_bytes
                    total_size = None
                    if "/" in content_range_hdr:
                        try:
                            total_size = int(content_range_hdr.rsplit("/", 1)[1].strip())
                        except ValueError:
                            total_size = None
                    if total_size is None and content_len_hdr:
                        total_size = existing_bytes + int(content_len_hdr)
                else:
                    mode = "wb"
                    downloaded = 0
                    total_size = int(content_len_hdr) if content_len_hdr else None

                t_start = time.monotonic()
                session_bytes = 0
                last_print = 0.0

                with open(part_path, mode) as out_f:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        n = len(chunk)
                        downloaded += n
                        session_bytes += n
                        now = time.monotonic()
                        if (now - last_print) >= 0.25 or (total_size and downloaded >= total_size):
                            elapsed = max(now - t_start, 1e-3)
                            speed_mb = (session_bytes / (1024.0 * 1024.0)) / elapsed
                            sys.stdout.write(_render_progress(downloaded, total_size, speed_mb))
                            sys.stdout.flush()
                            last_print = now

                sys.stdout.write("\n")
                sys.stdout.flush()

                if total_size is not None and downloaded < total_size:
                    raise IOError(
                        f"Неполная загрузка: получено {_format_bytes(downloaded)} из {_format_bytes(total_size)}"
                    )

                # Атомарное переименование .part -> целевой .gguf
                part_path.replace(dest_path)
                print(f"[DONE] Сохранено: {dest_path} ({_format_bytes(dest_path.stat().st_size)})")
                return dest_path

        except urllib.error.HTTPError as he:
            if he.code == 416 and part_path.exists() and part_path.stat().st_size >= MIN_VALID_GGUF_BYTES:
                part_path.replace(dest_path)
                print(f"[DONE] Файл уже полностью загружен (HTTP 416): {dest_path}")
                return dest_path
            wait_s = min(30, 2 ** attempt)
            print(f"\n[Warn] HTTP {he.code}: {he.reason}. Повтор через {wait_s}с...")
            if attempt == max_retries:
                raise
            time.sleep(wait_s)
        except Exception as exc:
            wait_s = min(30, 2 ** attempt)
            print(f"\n[Warn] Сбой загрузки ({exc}). Повтор через {wait_s}с...")
            if attempt == max_retries:
                raise
            time.sleep(wait_s)

    raise RuntimeError("Не удалось скачать Qwen2.5-3B-Instruct GGUF после всех попыток.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Скачивание Qwen2.5-3B-Instruct-GGUF (Q4_K_M) с поддержкой докачки (.part)."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Только проверить наличие и размер файла на диске без скачивания.",
    )
    parser.add_argument(
        "--dest",
        default=str(DEFAULT_DEST_PATH),
        help=f"Путь сохранения GGUF (по умолчанию {DEFAULT_DEST_PATH}).",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help="Прямой URL файла на Hugging Face.",
    )
    parser.add_argument(
        "--hf-token",
        default="",
        help="Опциональный Hugging Face токен (или переменная HF_TOKEN).",
    )
    args = parser.parse_args()
    dest = Path(args.dest)

    if args.check_only:
        info = check_model_status(dest)
        print(f"[Check] Target : {info['dest_path']}")
        if info["exists"]:
            status_lbl = "READY" if info["looks_complete"] else "INCOMPLETE/SMALL"
            print(f"[Check] Status : {status_lbl} ({info['size_human']}, {info['size_bytes']} bytes)")
        else:
            print("[Check] Status : NOT FOUND (будет использован fallback на Qwen2.5-1.5B)")
        if info["part_exists"]:
            print(f"[Check] Partial: {info['part_human']} ({info['part_bytes']} bytes, готово к докачке)")
        return

    download_with_resume(url=args.url, dest_path=dest, hf_token=args.hf_token)


if __name__ == "__main__":
    main()
