#!/usr/bin/env python3
"""Переносная версия программы для ПК без Python и видеокарты (17.11.2026, docs/program.md, «Переносная версия»).

Сборка:  python src/mcnl/portable.py [--quant Q4_K_M] [--out out/portable/MCNL] [--python папка_Python] [--mc12 C:\\MC12]

Папка (копируется куда угодно, путь - латиницей):
  start.bat      - запуск окна (pythonw без консоли; -E -s: Python владельца ПК и его переменные не мешают)
  README.txt     - что это и что попробовать
  python/        - копия установленного Python 3.12 без site-packages, тестов и документации (tkinter есть)
  app/           - корень программы (ROOT модулей):
    src, data    - код и нужные ему данные (справочник, шаблоны .CIR, словарь ролей)
    out/         - рабочие файлы окна (создаются при запуске)
    llama/       - llama-server.exe и его библиотеки (llama.cpp, процессор; вариант под процессор выбирается сам)
                   и библиотеки Visual C++ (msvcp140, vcruntime140, vcruntime140_1): на чистой Windows их нет
    llama-vk/    - то же с Vulkan: берётся, только если есть дискретная видеокарта (llama_server.pick_device)
    models/      - модели режимов в GGUF (база Qwen3.5-4B с влитым адаптером) и models.json
    MC12/        - Micro-Cap 12 без mcap.dat: без него MC12 ищет библиотеки в своей папке (проверено 17.11.2026 -
                   с mcap.dat копия читала бы C:\\MC12\\LIBRARY из настроек)
Программа находит llama-server и модели через translators.llama_server.find_runtime, MC12 - через
mc12run.DEFAULT_EXES (<корень>/MC12 раньше C:\\MC12). Torch в переносной версии нет: в окне - «процессор» и baseline.
"""
import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcnl.translators.llama_server import SYSTEM32, VC_RUNTIME  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ["handbook", "cir_templates.cir", "roles_ru.json"]  # всё, что читает программа (gui, app, spice2cir, baseline)
PY_SKIP = {"site-packages", "test", "idlelib", "ensurepip", "venv", "__pycache__", "lib2to3", "pydoc_data", "turtledemo"}
PY_TOP_SKIP = {"Doc", "include", "libs", "Scripts", "Tools", "NEWS.txt"}
MC12_SKIP = {"mcap.dat", "Logs", "clipboard.dat"}  # настройки с путями C:\MC12, журналы, буфер обмена владельца
LLAMA_KEEP = ("llama-server.exe",)  # и все .dll рядом
# Библиотеки, которые есть в любой Windows 10/11 (и загрузчик Vulkan - с драйвером видеокарты; сборка Vulkan без него
# не запускается - llama_server.pick_device). Остальное, что импортируют llama-server и его DLL, должно лежать рядом.
WINDOWS_DLLS = {"kernel32.dll", "user32.dll", "advapi32.dll", "ws2_32.dll", "shell32.dll", "ole32.dll", "oleaut32.dll",
                "crypt32.dll", "psapi.dll", "bcrypt.dll", "ntdll.dll", "gdi32.dll", "shlwapi.dll", "version.dll",
                "iphlpapi.dll", "dbghelp.dll", "secur32.dll", "winmm.dll", "comdlg32.dll", "vulkan-1.dll"}
# для README: замеры на i5-10300H без видеокарты (docs/program.md, «Переносная версия»)
RAM_GB = "5"
ANSWER_TIME = "10-30 с на современном ПК и 1-3 мин на старом (без AVX)"

START_BAT = "\r\n".join([
    "@echo off",
    "rem MCNL: zapusk okna programmy (Python i model - v etoj papke)",
    'cd /d "%~dp0app"',
    'start "" "%~dp0python\\pythonw.exe" -E -s src\\mcnl\\gui.py',
    ""])


def _copytree(src, dst, skip=frozenset(), top_skip=frozenset()):
    def ignore(folder, names):
        here = Path(folder)
        out = {n for n in names if n in skip or n.endswith((".pyc", ".pyo"))}
        if here == Path(src):
            out |= {n for n in names if n in top_skip}
        return out
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def pe_imports(path):
    """Имена DLL из таблиц импорта (обычной и отложенной) файла PE (.exe, .dll) - без сторонних библиотек."""
    b = Path(path).read_bytes()
    if len(b) < 64 or b[:2] != b"MZ":
        return []  # не PE
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    if b[pe:pe + 4] != b"PE\0\0":
        return []
    nsec, optsize = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    dd = opt + (112 if struct.unpack_from("<H", b, opt)[0] == 0x20B else 96)
    secs = [struct.unpack_from("<IIII", b, opt + optsize + 40 * i + 8) for i in range(nsec)]  # vsize, va, rawsize, raw

    def off(rva):
        for vsize, va, rawsize, raw in secs:
            if va <= rva < va + max(vsize, rawsize):
                return rva - va + raw
        return None
    out = []
    for idx, step, name_at in ((1, 20, 12), (13, 32, 4)):
        o = off(struct.unpack_from("<I", b, dd + 8 * idx)[0] or 0xFFFFFFFF)
        while o is not None:
            n = off(struct.unpack_from("<I", b, o + name_at)[0] or 0xFFFFFFFF)
            if n is None:
                break
            out.append(b[n:b.index(b"\0", n)].decode("ascii", "replace").lower())
            o += step
    return out


def missing_imports(folder):
    """{файл: [DLL]} - чего не хватит на чистой Windows: не рядом, не api-ms-win-*, не из WINDOWS_DLLS."""
    folder = Path(folder)
    here = {f.name.lower() for f in folder.iterdir()}
    out = {}
    for f in folder.iterdir():
        if f.suffix.lower() in (".exe", ".dll"):
            miss = [d for d in pe_imports(f) if d not in here and d not in WINDOWS_DLLS and not d.startswith("api-ms-win-")]
            if miss:
                out[f.name] = miss
    return out


def build(out, quant="Q4_K_M", python=None, mc12=r"C:\MC12", gguf=None, server=None, server_gpu=None, log=print):
    out = Path(out)
    python = Path(python or Path(sys.base_prefix))
    gguf = Path(gguf or ROOT / "out" / "gguf")
    server = Path(server or ROOT / "out" / "tools" / "llama-bin")
    server_gpu = Path(server_gpu or ROOT / "out" / "tools" / "llama-vk")
    for need in (python / "pythonw.exe", server / "llama-server.exe", gguf / f"m1-{quant}.gguf",
                 Path(mc12) / "Micro-Cap 12.exe"):
        if not need.is_file():
            raise FileNotFoundError(f"нет {need}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    log("Python:", python)
    _copytree(python, out / "python", PY_SKIP, PY_TOP_SKIP)
    log("программа")
    _copytree(ROOT / "src", out / "app" / "src", {"__pycache__"})
    (out / "app" / "data").mkdir(parents=True)
    for name in DATA:
        src = ROOT / "data" / name
        if src.is_dir():
            shutil.copytree(src, out / "app" / "data" / name)
        else:
            shutil.copy2(src, out / "app" / "data" / name)
    log("llama-server")
    for src_dir, dst_name in ((server, "llama"), (server_gpu, "llama-vk")):
        if not (src_dir / "llama-server.exe").is_file():
            continue  # сборки с Vulkan может не быть: тогда только процессор
        lla = out / "app" / dst_name
        lla.mkdir()
        for f in src_dir.iterdir():
            if f.suffix.lower() == ".dll" or f.name in LLAMA_KEEP or f.name.startswith("LICENSE"):
                shutil.copy2(f, lla / f.name)
        for name in VC_RUNTIME:  # рядом с llama-server: каталог программы Windows просматривает раньше системного
            if not (lla / name).is_file():
                shutil.copy2(SYSTEM32 / name, lla / name)
        miss = missing_imports(lla)
        if miss:
            raise RuntimeError(f"{dst_name}: на чистой Windows не хватит библиотек: {miss}")
    log("модели", quant)
    mod = out / "app" / "models"
    mod.mkdir()
    spec = json.loads((gguf / "models.json").read_text(encoding="utf-8")) if (gguf / "models.json").is_file() else {}
    index = {}
    for mode, trained in (("mode1", "v2"), ("mode2", "v3")):
        src = gguf / f"m{mode[-1]}-{quant}.gguf"
        if src.is_file():
            shutil.copy2(src, mod / src.name)
            index[mode] = {"file": src.name, "trained_on": spec.get(mode, {}).get("trained_on", trained),
                           "adapter": spec.get(mode, {}).get("adapter", ""), "quant": quant}
    (mod / "models.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    log("MC12")
    _copytree(mc12, out / "app" / "MC12", MC12_SKIP | {n.name for n in Path(mc12).iterdir() if n.name.startswith("BACKUP-")})
    (out / "start.bat").write_bytes(START_BAT.encode("ascii"))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    readme = ROOT / "docs" / "portable_readme.txt"
    if readme.is_file():  # UTF-8 с BOM и CRLF - для Блокнота любой версии
        text = (readme.read_text(encoding="utf-8").replace("{DATE}", time.strftime("%d.%m.%Y"))
                .replace("{DISK}", f"{size / 2 ** 30 + 0.5:.0f}").replace("{RAM}", RAM_GB).replace("{TIME}", ANSWER_TIME))
        (out / "README.txt").write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8"))
    log(f"готово: {out} ({size / 2 ** 30:.2f} ГБ)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "out" / "portable" / "MCNL"))
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--python", help="папка установленного Python 3.12 (по умолчанию - тот, что запускает сборку)")
    ap.add_argument("--mc12", default=r"C:\MC12")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    build(a.out, a.quant, a.python, a.mc12)


if __name__ == "__main__":
    main()
