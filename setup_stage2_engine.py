"""
Tulga AI Workbench — Этап 2: Подготовка C++ движка llama.cpp и GGUF-моделей.

Скрипт выполняет:
1. Поиск и скачивание актуального релиза llama.cpp (Windows x64, CUDA 12.4 + cudart)
   через GitHub Releases API (ggml-org/llama.cpp/releases/latest) и распаковку в bin/llama-cpp/.
2. Поиск точных имен файлов (без ошибок регистра) через HuggingFace Hub API (list_repo_files)
   и скачивание в models_gguf/:
   - Qwen/Qwen2.5-1.5B-Instruct-GGUF: q8_0, q4_k_m, q2_k
   - Qwen/Qwen2.5-0.5B-Instruct-GGUF: q4_k_m (черновик для Speculative Decoding)
3. Проверку наличия обученных адаптеров Этапа 1 в checkpoints/stage1/adapters_hf/ и adapters_gguf/.
"""

import os
import sys
import json
import shutil
import zipfile
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin" / "llama-cpp"
DOWNLOAD_CACHE_DIR = BIN_DIR / "_downloads"
MODELS_DIR = BASE_DIR / "models_gguf"
STAGE1_HF_DIR = BASE_DIR / "checkpoints" / "stage1" / "adapters_hf"
STAGE1_GGUF_DIR = BASE_DIR / "checkpoints" / "stage1" / "adapters_gguf"

GITHUB_RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=25"

REQUIRED_GGUF_MODELS = [
    {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "quant_tags": ["q8_0", "q4_k_m", "q2_k"],
        "role": "Target LLM (1.5B)"
    },
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "quant_tags": ["q4_k_m"],
        "role": "Draft LLM (0.5B, Speculative Decoding)"
    },
]

EXPECTED_STAGE1_GGUF_ADAPTERS = [
    "lora_ru_logic-f16.gguf",
    "lora_kz_native-f16.gguf",
    "lora_psyche-f16.gguf",
    "lora_anime_rp-f16.gguf",
]

EXPECTED_STAGE1_HF_ADAPTERS = [
    "lora_ru_logic",
    "lora_kz_native",
    "lora_psyche",
    "lora_anime_rp",
]


def format_size(num_bytes: int) -> str:
    """Форматирует размер в байтах в человекочитаемый вид (MB / GB)."""
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def download_file_with_progress(url: str, dest_path: Path, expected_size: int = 0) -> None:
    """Скачивает файл по URL с отображением текстового прогресс-бара."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and dest_path.stat().st_size > 0:
        current_size = dest_path.stat().st_size
        if expected_size == 0 or current_size == expected_size:
            print(f"  [SKIP] Уже скачан: {dest_path.name} ({format_size(current_size)})")
            return

    print(f"  [DOWN] Скачивание: {dest_path.name}")
    print(f"         URL: {url}")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Tulga-Workbench-Stage2/1.0"}
    )
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", expected_size or 0))
        downloaded = 0
        chunk_size = 1024 * 256  # 256 KB

        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100
                    bar_len = 28
                    filled = int(bar_len * downloaded // total)
                    bar = "#" * filled + "-" * (bar_len - filled)
                    sys.stdout.write(
                        f"\r         [{bar}] {pct:5.1f}% ({format_size(downloaded)} / {format_size(total)})"
                    )
                else:
                    sys.stdout.write(f"\r         Скачано: {format_size(downloaded)}")
                sys.stdout.flush()

    sys.stdout.write("\n")
    if dest_path.exists():
        dest_path.unlink()
    tmp_path.rename(dest_path)
    print(f"  [OK] Сохранено: {dest_path} ({format_size(dest_path.stat().st_size)})")


def select_llama_cpp_cuda_assets(assets: list[dict]) -> list[dict]:
    """
    Выбирает из списка ассетов GitHub-релиза:
    1) Основной архив бинарников Windows x64 для CUDA 12.4 (приоритет: bin-win-cuda-12.4-x64.zip,
       запасной вариант: bin-win-cuda-12.*-x64.zip или bin-win-cuda-cu12.*-x64.zip);
    2) Опционально: архив cudart-llama-bin-win-cuda-12.*-x64.zip (если присутствует в том же релизе).
    Если основного архива нет, возвращает пустой список.
    """
    win_cuda_bins = []
    win_cudart_bins = []

    for a in assets:
        name = a.get("name", "")
        name_low = name.lower()
        if not name_low.endswith(".zip"):
            continue
        if "win" not in name_low or "x64" not in name_low:
            continue
        if "cuda" not in name_low:
            continue

        if "cudart" in name_low:
            if "12." in name_low or "cu12" in name_low:
                win_cudart_bins.append(a)
        elif "bin-win-cuda-" in name_low and ("12." in name_low or "cu12" in name_low):
            win_cuda_bins.append(a)

    if not win_cuda_bins:
        return []

    def cuda_priority(asset: dict) -> tuple[int, str]:
        n = asset.get("name", "").lower()
        if "12.4" in n:
            return (0, n)
        if "12." in n or "cu12" in n:
            return (1, n)
        return (2, n)

    win_cuda_bins.sort(key=cuda_priority)
    selected = [win_cuda_bins[0]]

    if win_cudart_bins:
        win_cudart_bins.sort(key=cuda_priority)
        selected.append(win_cudart_bins[0])

    return selected


def extract_zip_flat_or_preserve(zip_path: Path, target_dir: Path) -> None:
    """
    Распаковывает архив llama.cpp в target_dir.
    Если все файлы внутри архива лежат во вложенной папке (например, build/bin/),
    переносит их в корень target_dir, чтобы llama-server.exe и .dll находились рядом.
    """
    print(f"  [UNZIP] Распаковка {zip_path.name} -> {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if not member_name:
                continue
            dest_file = target_dir / member_name
            with zf.open(member, "r") as src, open(dest_file, "wb") as dst:
                shutil.copyfileobj(src, dst)


def setup_llama_cpp_binaries() -> Path:
    """Скачивает и распаковывает llama.cpp с поддержкой CUDA 12.4 для Windows x64."""
    print("\n" + "=" * 72)
    print("ШАГ 1: Установка движка llama.cpp (Windows x64 + CUDA 12.4)")
    print("=" * 72)

    server_exe = BIN_DIR / "llama-server.exe"
    cuda_dlls = list(BIN_DIR.glob("ggml-cuda*.dll")) + list(BIN_DIR.glob("cublas64_*.dll"))

    if server_exe.exists() and len(cuda_dlls) > 0:
        print(f"  [SKIP] Движок llama.cpp уже установлен: {server_exe}")
        print(f"         Найдено CUDA DLL: {len(cuda_dlls)} шт.")
        return server_exe

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  [API] Запрос списка релизов: {GITHUB_RELEASES_URL}")
    req = urllib.request.Request(
        GITHUB_RELEASES_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "Tulga-Workbench-Stage2/1.0"
        }
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Не удалось получить список релизов llama.cpp с GitHub API: {exc}") from exc

    if not isinstance(releases, list):
        raise RuntimeError("Неожиданный формат ответа GitHub Releases API (ожидался список релизов).")

    chosen_release = None
    selected_assets: list[dict] = []
    for rel in releases:
        assets = rel.get("assets", [])
        cand = select_llama_cpp_cuda_assets(assets)
        if cand:
            chosen_release = rel
            selected_assets = cand
            break

    if not chosen_release or not selected_assets:
        checked_tags = [r.get("tag_name", "?") for r in releases[:10]]
        raise RuntimeError(
            f"Не найдены архивы Windows CUDA 12.x x64 в последних {len(releases)} релизах ({checked_tags})."
        )

    tag_name = chosen_release.get("tag_name", "unknown")
    is_pre = chosen_release.get("prerelease", False)
    print(f"  [INFO] Выбран релиз llama.cpp: {tag_name} (prerelease={is_pre}, архивов к скачиванию: {len(selected_assets)})")

    for asset in selected_assets:
        asset_name = asset["name"]
        asset_url = asset["browser_download_url"]
        asset_size = int(asset.get("size", 0))
        zip_dest = DOWNLOAD_CACHE_DIR / asset_name
        download_file_with_progress(asset_url, zip_dest, expected_size=asset_size)
        extract_zip_flat_or_preserve(zip_dest, BIN_DIR)

    if not server_exe.exists():
        # Дополнительный поиск во вложенных директориях на случай нестандартной структуры
        found = list(BIN_DIR.rglob("llama-server.exe"))
        if found:
            shutil.copy2(found[0], server_exe)
        else:
            raise FileNotFoundError(f"После распаковки архивов не найден файл {server_exe}")

    print(f"  [SUCCESS] llama-server.exe готов к работе: {server_exe} ({format_size(server_exe.stat().st_size)})")
    return server_exe


def resolve_exact_hf_filename(repo_files: list[str], quant_tag: str) -> str:
    """
    Находит точное имя .gguf файла в репозитории без ошибок регистра
    (например, 'q4_k_m' -> 'qwen2.5-1.5b-instruct-q4_k_m.gguf').
    """
    tag_low = quant_tag.lower()
    candidates = []
    for fname in repo_files:
        fname_low = fname.lower()
        if not fname_low.endswith(".gguf"):
            continue
        # Исключаем многочастные архивы вида -00001-of-00002.gguf, если есть цельный файл
        if tag_low in fname_low:
            candidates.append(fname)

    if not candidates:
        raise FileNotFoundError(
            f"Не найден GGUF-файл с квантованием '{quant_tag}'. Доступные файлы: "
            f"{[f for f in repo_files if f.lower().endswith('.gguf')]}"
        )

    # Предпочитаем файл без разбивки на части и с минимальной длиной имени
    candidates.sort(key=lambda x: ("-of-" in x.lower(), len(x)))
    return candidates[0]


def list_hf_repo_files(repo_id: str) -> list[str]:
    """
    Получает список файлов репозитория через huggingface_hub.HfApi().list_repo_files
    (с резервным обращением к HuggingFace REST API, если пакет не установлен).
    """
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        return api.list_repo_files(repo_id=repo_id)
    except ImportError:
        print("  [WARN] Пакет huggingface_hub не найден, используется прямой запрос к HF REST API...")
        api_url = f"https://huggingface.co/api/models/{repo_id}"
        req = urllib.request.Request(api_url, headers={"User-Agent": "Tulga-Workbench-Stage2/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        siblings = info.get("siblings", [])
        return [s["rfilename"] for s in siblings if "rfilename" in s]


def setup_gguf_models() -> list[Path]:
    """Скачивает целевые и черновые GGUF-модели из официальных репозиториев Qwen."""
    print("\n" + "=" * 72)
    print("ШАГ 2: Скачивание GGUF-моделей из HuggingFace Hub в models_gguf/")
    print("=" * 72)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_paths: list[Path] = []

    has_hf_hub = False
    try:
        import huggingface_hub  # noqa: F401
        has_hf_hub = True
    except ImportError:
        has_hf_hub = False

    for spec in REQUIRED_GGUF_MODELS:
        repo_id = spec["repo_id"]
        role = spec["role"]
        print(f"\n  [REPO] {repo_id} ({role})")
        repo_files = list_hf_repo_files(repo_id)

        for quant_tag in spec["quant_tags"]:
            exact_filename = resolve_exact_hf_filename(repo_files, quant_tag)
            local_target = MODELS_DIR / Path(exact_filename).name

            if local_target.exists() and local_target.stat().st_size > 10 * 1024 * 1024:
                print(
                    f"  [SKIP] Модель '{quant_tag}' уже присутствует: "
                    f"{local_target.name} ({format_size(local_target.stat().st_size)})"
                )
                downloaded_paths.append(local_target)
                continue

            print(f"  [FIND] Найдено точное имя для '{quant_tag}': {exact_filename}")
            if has_hf_hub:
                from huggingface_hub import hf_hub_download
                print(f"  [HF] Скачивание через hf_hub_download -> {local_target}")
                downloaded_file = hf_hub_download(
                    repo_id=repo_id,
                    filename=exact_filename,
                    local_dir=str(MODELS_DIR),
                    local_dir_use_symlinks=False
                )
                final_path = Path(downloaded_file)
                if final_path != local_target and final_path.exists():
                    shutil.move(str(final_path), str(local_target))
                print(f"  [OK] {local_target.name} ({format_size(local_target.stat().st_size)})")
            else:
                direct_url = f"https://huggingface.co/{repo_id}/resolve/main/{exact_filename}"
                download_file_with_progress(direct_url, local_target)

            downloaded_paths.append(local_target)

    return downloaded_paths


def verify_stage1_adapters() -> None:
    """Проверяет наличие обученных в Colab адаптеров Этапа 1 (HF PEFT и GGUF F16)."""
    print("\n" + "=" * 72)
    print("ШАГ 3: Проверка обученных LoRA-адаптеров Этапа 1")
    print("=" * 72)

    print(f"  1) Папка PEFT адаптеров: {STAGE1_HF_DIR}")
    for name in EXPECTED_STAGE1_HF_ADAPTERS:
        p = STAGE1_HF_DIR / name
        cfg = p / "adapter_config.json"
        if p.exists() and cfg.exists():
            total_sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            print(f"     [OK] {name:<18} ({format_size(total_sz)})")
        else:
            print(f"     [WARN] Не найден HF-адаптер: {p}")

    print(f"\n  2) Папка GGUF адаптеров: {STAGE1_GGUF_DIR}")
    for fname in EXPECTED_STAGE1_GGUF_ADAPTERS:
        p = STAGE1_GGUF_DIR / fname
        if p.exists():
            print(f"     [OK] {fname:<28} ({format_size(p.stat().st_size)})")
        else:
            print(f"     [WARN] Не найден GGUF-адаптер: {p}")


def print_disk_summary() -> None:
    """Выводит итоговую сводку по файлам на диске."""
    print("\n" + "=" * 72)
    print("ИТОГОВАЯ СВОДКА ФАЙЛОВ ЭТАПА 2 НА ДИСКЕ")
    print("=" * 72)

    bin_size = sum(f.stat().st_size for f in BIN_DIR.rglob("*") if f.is_file() and "_downloads" not in str(f))
    gguf_files = sorted(MODELS_DIR.glob("*.gguf")) if MODELS_DIR.exists() else []
    models_size = sum(f.stat().st_size for f in gguf_files)

    print(f"  Движок bin/llama-cpp/ : {format_size(bin_size)}")
    server_exe = BIN_DIR / "llama-server.exe"
    print(f"  llama-server.exe      : {'НАЙДЕН' if server_exe.exists() else 'ОТСУТСТВУЕТ'} ({server_exe})")
    print(f"\n  Модели models_gguf/ ({len(gguf_files)} шт., всего {format_size(models_size)}):")
    for f in gguf_files:
        print(f"    - {f.name:<42} {format_size(f.stat().st_size):>10}")

    print("\n" + "=" * 72)
    print("Готово! Теперь можно запускать честный бенчмарк:")
    print("  .\\venv\\Scripts\\python.exe benchmark_speed.py")
    print("=" * 72)


def main() -> None:
    print("Tulga AI Workbench — Автоматическая установка окружения Этапа 2")
    try:
        setup_llama_cpp_binaries()
        setup_gguf_models()
        verify_stage1_adapters()
        print_disk_summary()
    except KeyboardInterrupt:
        print("\n[ПРЕРВАНО] Установка остановлена пользователем.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[ОШИБКА] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

