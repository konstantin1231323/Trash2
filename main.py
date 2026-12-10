#!/usr/bin/env python3
"""
Telegram-агент в стиле Claude Code на локальной Qwen3.5-4B (4-bit, bitsandbytes).

ШАГ 3 из 3 — ЗАВЕРШЁН. Надёжность и полировка:
  * автосжатие контекста: при заполнении ~75% окна модель суммирует старую
    часть диалога, свежие сообщения сохраняются; команда /compact;
  * CLAUDE.md в рабочей папке — постоянные инструкции, примешиваются к
    системному промпту при каждом запросе;
  * красивое оформление сообщений: вызовы инструментов — карточки с иконками,
    длинный вывод прячется в раскрывающиеся цитаты, план задач и /status со
    счётчиками и эмодзи;
  * опасные bash-команды (rm -rf, sudo, dd of=/dev/..., fork-bomb и т.п.)
    выполняются только после подтверждения inline-кнопками;
  * изоляция bash: HOME/TMPDIR/XDG/кеши заперты в рабочей папке, опциональный
    внешний sandbox через BASH_WRAPPER (firejail/bwrap);
  * логи в agent.log (ротация), глобальный обработчик ошибок диспетчера,
    повтор генерации после сжатия при переполнении контекста/OOM.

Шаг 2 (готов): web_search/web_fetch, grep/glob, фоновые процессы, venv для
pip install, todo_write, send_file, приём вложений, session.json, /status, /todo.

Запуск:  python main.py   (без аргументов)

Зависимости (один раз):
  pip install torch transformers accelerate bitsandbytes aiogram
"""
import asyncio
import fnmatch
import html
import json
import logging
import logging.handlers
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import venv
from pathlib import Path

# ============================ НАСТРОЙКИ ============================
BOT_TOKEN = "PUT_YOUR_BOT_TOKEN_HERE"      # токен от @BotFather
ALLOWED_USER_ID = 123456789                # ваш Telegram user id (бот отвечает только ему)
MODEL_ID = "Qwen/Qwen3.5-4B"               # id модели на HuggingFace
SCRIPT_DIR = Path(__file__).resolve().parent
WORKDIR = SCRIPT_DIR / "workspace"         # единственная папка для файлов агента
SESSION_FILE = SCRIPT_DIR / "session.json" # история диалога (вне рабочей папки)
LOG_FILE = SCRIPT_DIR / "agent.log"        # лог агента (вне рабочей папки)
VENV_DIR = WORKDIR / ".venv"               # venv агента: pip install ставит сюда, а не в окружение бота
UPLOAD_DIR = WORKDIR / "uploads"           # сюда сохраняются файлы, присланные в чат
CLAUDE_FILE = WORKDIR / "CLAUDE.md"        # постоянные инструкции агента
ENABLE_THINKING = True                     # режим thinking у модели
SHOW_THINKING = True                       # показывать рассуждения (раскрывающейся цитатой)
THINKING_BUDGET = 2048                     # максимум токенов на рассуждение; дальше блок закрывается принудительно
MAX_NEW_TOKENS = 4096                      # лимит токенов на один шаг генерации (thinking + ответ)
MAX_AGENT_STEPS = 25                       # лимит шагов (генераций) на одно поручение
BASH_TIMEOUT = 120                         # секунд на команду по умолчанию
MAX_TOOL_OUTPUT = 8000                     # символов вывода инструмента, попадающих в контекст
MAX_HISTORY_MESSAGES = 60                  # жёсткое окно сообщений (в дополнение к сжатию по токенам)
MAX_BG_PROCESSES = 5                       # одновременных фоновых процессов
MAX_UPLOAD_MB = 20                         # лимит Telegram на скачивание файлов ботом
TEMPERATURE, TOP_P, TOP_K = 0.6, 0.95, 20  # рекомендованные для thinking-режима Qwen
# --- шаг 3 ---
MAX_CONTEXT_TOKENS = 32768                 # контекстное окно модели (подставьте своё при необходимости)
COMPACT_ENABLED = True                     # автосжатие контекста
COMPACT_AT_RATIO = 0.75                    # сжимать при заполнении этой доли окна
COMPACT_KEEP_RECENT = 12                   # сколько свежих сообщений не сжимать
COMPACT_MAX_TOKENS = 1024                  # лимит токенов на сводку
CONFIRM_DANGEROUS = True                   # спрашивать подтверждение опасных команд
CONFIRM_TIMEOUT = 300                      # секунд на ответ кнопкой
BASH_WRAPPER = ""                          # внешний sandbox, напр. "firejail --quiet --private={workdir} -- bash -c {cmd}"
# ===================================================================

WORKDIR.mkdir(parents=True, exist_ok=True)
IS_WIN = sys.platform == "win32"
UA = "Mozilla/5.0 (compatible; TgAgent/1.0)"
SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".venv", ".tmp", ".cache"}

# Теги формата Qwen3.5 собираются из частей: в исходнике нет литеральных
# XML-последовательностей формата tool-call, чтобы файл не ломали внешние парсеры.
T_OPEN = "<" + "tool_call>"
T_CLOSE = "</" + "tool_call>"
F_OPEN = "<" + "function="
F_CLOSE = "</" + "function>"
P_OPEN = "<" + "parameter="
P_CLOSE = "</" + "parameter>"

# ============================ ЛОГИ ============================
log = logging.getLogger("agent")
log.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
_sh = logging.StreamHandler()
_sh.setFormatter(_fmt)
log.addHandler(_sh)
try:
    _fh = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    _fh.setFormatter(_fmt)
    log.addHandler(_fh)
except Exception:
    pass

try:
    import torch
    import transformers
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              StoppingCriteria, StoppingCriteriaList)
    from aiogram import Bot, Dispatcher, F
    from aiogram.client.default import DefaultBotProperties
    from aiogram.enums import ChatAction, ParseMode
    from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
    from aiogram.filters import Command
    from aiogram.types import (CallbackQuery, ErrorEvent, FSInputFile, InlineKeyboardButton,
                               InlineKeyboardMarkup, Message)
except ImportError as e:
    sys.exit(f"Не хватает библиотеки: {e.name}\n"
             "Установите: pip install torch transformers accelerate bitsandbytes aiogram")

SYSTEM_PROMPT = f"""Ты — автономный программный агент в духе Claude Code. Ты общаешься с владельцем через Telegram и выполняешь его поручения с помощью инструментов.

Рабочая папка: {WORKDIR}
Все файлы создавай и изменяй ТОЛЬКО внутри неё. Пути указывай относительно рабочей папки. Выходить за её пределы запрещено.
ОС: {sys.platform}. В консоли (bash) команды `python` и `pip` уже указывают на виртуальное окружение агента ({VENV_DIR.name}/ внутри рабочей папки). Ставь пакеты через `pip install`, не трогай ничего вне рабочей папки. HOME и временные папки тоже направлены в рабочую папку.
Файлы, которые присылает пользователь, лежат в папке uploads/.
В рабочей папке есть CLAUDE.md с постоянными инструкциями — соблюдай их; если пользователь просит запомнить правило, допиши его в CLAUDE.md через edit_file.

Правила работы:
- Сначала разберись в задаче: посмотри папку (list_dir, glob), найди нужное (grep), прочитай (read_file), потом действуй.
- Для сложных задач (3+ шагов) сначала составь план через todo_write и обновляй статусы по ходу работы. Одновременно только одна задача in_progress.
- Для правки существующего файла используй edit_file (точечная замена), а не перезапись целиком.
- Код проверяй: запускай через bash (например `python script.py`, `python -m pytest`) и читай вывод. Если ошибка — исправляй и запускай снова.
- Долгоживущие процессы (серверы, наблюдатели) запускай через bash_background, читай вывод через bash_output, останавливай через kill_bash. Обычный bash ждёт завершения команды и прерывается по таймауту.
- Опасные команды (удаление, sudo, запись на устройства) требуют подтверждения пользователем кнопкой — формулируй их только при явной необходимости.
- Для сведений из интернета: web_search для поиска, затем web_fetch для чтения страниц. Не выдумывай факты.
- Если пользователю нужен результат-файл, отправь его через send_file.
- Не придумывай результаты: опирайся на реальный вывод инструментов.
- Когда задача выполнена, ответь кратко: что сделано и где лежат файлы. Отвечай на языке пользователя.
- Не вызывай инструменты без необходимости; если для ответа они не нужны — просто ответь."""

DEFAULT_CLAUDE_MD = """# CLAUDE.md — постоянные инструкции агента

Этот файл читается при каждом запросе и добавляется к системному промпту.
Дополняйте его своими правилами (агент тоже может править его по вашей просьбе).

## Базовые правила
- Все файлы создавать и менять только внутри рабочей папки.
- Отвечать кратко, на языке пользователя (по умолчанию русский).
- Проверять код запуском, прежде чем сообщать «готово».
- Не удалять и не перезаписывать файлы без явной необходимости.
- Секреты (токены, пароли) не логировать и не отправлять в чат.
"""

COMPACT_PROMPT = ("Ты сжимаешь историю диалога программного агента с пользователем. "
                  "Перескажи максимально плотно, сохранив: исходную задачу; что уже сделано; "
                  "созданные/изменённые файлы и их пути; ключевые результаты команд и ошибок; "
                  "принятые решения и договорённости; что осталось сделать. "
                  "Пиши списком, без вводных слов, на русском. Не выдумывай факты.")


def ensure_claude_md():
    try:
        if not CLAUDE_FILE.exists():
            CLAUDE_FILE.write_text(DEFAULT_CLAUDE_MD, encoding="utf-8")
            log.info("Создан %s", CLAUDE_FILE)
    except Exception as e:
        log.warning("Не удалось создать CLAUDE.md: %s", e)


def build_system_prompt() -> str:
    extra = ""
    try:
        if CLAUDE_FILE.exists():
            extra = "\n\n# Постоянные инструкции (CLAUDE.md)\n" + truncate(
                CLAUDE_FILE.read_text(encoding="utf-8"), 4000)
    except Exception as e:
        log.warning("CLAUDE.md не прочитан: %s", e)
    return SYSTEM_PROMPT + extra


# ============================ СХЕМЫ ИНСТРУМЕНТОВ ============================


def _tool(name, description, props, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = [
    _tool("list_dir", "Показать содержимое папки (рекурсивно до глубины 3).",
          {"path": {"type": "string", "description": "Путь относительно рабочей папки, по умолчанию '.'"}}, []),
    _tool("read_file", "Прочитать текстовый файл с номерами строк.",
          {"path": {"type": "string"},
           "offset": {"type": "integer", "description": "С какой строки читать (с 1)"},
           "limit": {"type": "integer", "description": "Сколько строк прочитать (по умолчанию 500)"}}, ["path"]),
    _tool("write_file", "Создать файл или полностью перезаписать его.",
          {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _tool("edit_file", "Заменить точный фрагмент old_string на new_string в файле. old_string должен встречаться ровно один раз (или укажите replace_all=true).",
          {"path": {"type": "string"}, "old_string": {"type": "string"},
           "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}},
          ["path", "old_string", "new_string"]),
    _tool("glob", "Найти файлы по шаблону относительно рабочей папки, например '**/*.py'. Сначала новые.",
          {"pattern": {"type": "string"}}, ["pattern"]),
    _tool("grep", "Поиск по содержимому файлов регулярным выражением. Возвращает файл:строка: текст.",
          {"pattern": {"type": "string", "description": "Регулярное выражение Python"},
           "path": {"type": "string", "description": "Папка или файл, по умолчанию '.'"},
           "glob": {"type": "string", "description": "Фильтр имён файлов, например '*.py'"},
           "case_insensitive": {"type": "boolean"}}, ["pattern"]),
    _tool("bash", "Выполнить команду в консоли и дождаться завершения. Рабочая директория — рабочая папка. Для запуска программ, тестов, pip install, git и т.п. Опасные команды требуют подтверждения пользователем.",
          {"command": {"type": "string"},
           "timeout": {"type": "integer", "description": "Таймаут в секундах (по умолчанию 120, максимум 900)"}}, ["command"]),
    _tool("bash_background", "Запустить долгую команду в фоне (сервер, наблюдатель) и сразу вернуть её id. Вывод читать через bash_output.",
          {"command": {"type": "string"}}, ["command"]),
    _tool("bash_output", "Получить новый вывод фонового процесса с прошлого вызова и его статус.",
          {"bash_id": {"type": "integer"}}, ["bash_id"]),
    _tool("kill_bash", "Остановить фоновый процесс по id.",
          {"bash_id": {"type": "integer"}}, ["bash_id"]),
    _tool("web_search", "Поиск в интернете (DuckDuckGo). Возвращает заголовки, ссылки и описания.",
          {"query": {"type": "string"}}, ["query"]),
    _tool("web_fetch", "Скачать страницу по URL и вернуть её текст (HTML очищается от тегов).",
          {"url": {"type": "string"}}, ["url"]),
    _tool("todo_write", "Обновить список задач. Передавай ВЕСЬ список целиком. status: pending, in_progress или completed.",
          {"todos": {"type": "array", "items": {"type": "object", "properties": {
              "content": {"type": "string"},
              "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}},
              "required": ["content", "status"]}}}, ["todos"]),
    _tool("send_file", "Отправить файл из рабочей папки пользователю в Telegram. Подпись — обычный текст, без разметки.",
          {"path": {"type": "string"}, "caption": {"type": "string"}}, ["path"]),
]


# ============================ УТИЛИТЫ ============================
def safe_path(p: str) -> Path:
    """Разрешает путь только внутри WORKDIR (включая защиту от symlink-побегов)."""
    p = (p or ".").strip()
    path = Path(p)
    full = (path if path.is_absolute() else WORKDIR / path).resolve()
    if full != WORKDIR and WORKDIR not in full.parents:
        raise PermissionError(f"Путь вне рабочей папки запрещён: {p}")
    return full


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n...[обрезано {len(text) - limit} символов]...\n" + text[-half:]


def strip_control_tokens(text: str) -> str:
    """Убирает служебные токены чата (<|im_end|> и т.п.), сохраняя теги think."""
    return re.sub(r"<\|[^|>\n]*\|>", "", text)


def venv_bin() -> Path:
    return VENV_DIR / ("Scripts" if IS_WIN else "bin")


def ensure_venv():
    """Создаёт venv агента, чтобы pip install не ломал окружение бота."""
    py = venv_bin() / ("python.exe" if IS_WIN else "python")
    if py.exists():
        return
    log.info("[venv] Создаю окружение агента...")
    try:
        shutil.rmtree(VENV_DIR, ignore_errors=True)
        venv.create(VENV_DIR, with_pip=True)
    except Exception as e:
        shutil.rmtree(VENV_DIR, ignore_errors=True)
        log.warning("[venv] Не удалось создать venv (%s). pip install пойдёт в системное окружение.", e)


def tool_env() -> dict:
    """Окружение для bash: HOME, tmp и кеши заперты в рабочей папке."""
    tmp = WORKDIR / ".tmp"
    try:
        tmp.mkdir(parents=True, exist_ok=True)
    except Exception:
        tmp = WORKDIR
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
           "PIP_DISABLE_PIP_VERSION_CHECK": "1",
           "HOME": str(WORKDIR), "TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
           "XDG_CACHE_HOME": str(WORKDIR / ".cache"),
           "XDG_CONFIG_HOME": str(WORKDIR / ".config"),
           "XDG_DATA_HOME": str(WORKDIR / ".local"),
           "PIP_CACHE_DIR": str(WORKDIR / ".cache" / "pip"),
           "npm_config_cache": str(WORKDIR / ".cache" / "npm")}
    py = venv_bin() / ("python.exe" if IS_WIN else "python")
    if py.exists():
        env["VIRTUAL_ENV"] = str(VENV_DIR)
        env["PATH"] = str(venv_bin()) + os.pathsep + env.get("PATH", "")
        env.pop("PYTHONHOME", None)
    return env


def wrap_command(command: str) -> str:
    """Опциональный внешний sandbox (firejail/bwrap). По умолчанию выключен."""
    if BASH_WRAPPER:
        try:
            return BASH_WRAPPER.format(workdir=shlex.quote(str(WORKDIR)), cmd=shlex.quote(command))
        except Exception as e:
            log.warning("BASH_WRAPPER не применён (%s), выполняю без обёртки", e)
    return command


SPAWN_KW = {} if IS_WIN else {"start_new_session": True}


def kill_tree(proc):
    """Убивает процесс вместе с потомками."""
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def clean_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def split_html(text: str, limit: int = 4000) -> list[str]:
    """Режет текст на части, стараясь не разрывать строки и HTML-теги."""
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        if text.rfind("<", 0, cut) > text.rfind(">", 0, cut):
            cut = max(text.rfind("<", 0, cut), 1)
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    parts.append(text)
    return parts


# ============================ ФАЙЛОВЫЕ ИНСТРУМЕНТЫ ============================
def tool_list_dir(path: str = ".") -> str:
    root = safe_path(path)
    if not root.is_dir():
        return f"Ошибка: {path} не папка"
    lines = []

    def walk(d: Path, depth: int):
        for item in sorted(d.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if item.name in SKIP_DIRS:
                continue
            lines.append(f"{'  ' * depth}{item.name}{'/' if item.is_dir() else f'  ({item.stat().st_size} B)'}")
            if item.is_dir() and depth < 2 and len(lines) < 300:
                walk(item, depth + 1)
    walk(root, 0)
    return "\n".join(lines) or "(пусто)"


def tool_read_file(path: str, offset: int = 1, limit: int = 500) -> str:
    f = safe_path(path)
    if not f.is_file():
        return f"Ошибка: файл не найден: {path}"
    if f.stat().st_size > 5_000_000:
        return "Ошибка: файл больше 5 МБ. Используйте grep или bash (head/tail/sed), чтобы прочитать фрагмент."
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    offset = max(1, int(offset or 1))
    limit = max(1, int(limit or 500))
    chunk = lines[offset - 1: offset - 1 + limit]
    out = "\n".join(f"{i:>5}\t{l}" for i, l in enumerate(chunk, start=offset))
    if offset - 1 + limit < len(lines):
        out += f"\n...[ещё {len(lines) - (offset - 1 + limit)} строк, используйте offset]"
    return out or "(файл пуст)"


def tool_write_file(path: str, content: str) -> str:
    f = safe_path(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    existed = f.exists()
    f.write_text(content, encoding="utf-8")
    return f"{'Перезаписан' if existed else 'Создан'} файл {path} ({len(content.splitlines())} строк)"


def tool_edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    f = safe_path(path)
    if not f.is_file():
        return f"Ошибка: файл не найден: {path}"
    if not old_string:
        return "Ошибка: old_string пуст. Для создания/перезаписи используйте write_file."
    text = f.read_text(encoding="utf-8")
    count = text.count(old_string)
    if count == 0:
        return "Ошибка: old_string не найден в файле (проверьте пробелы и отступы)."
    if count > 1 and not replace_all:
        return f"Ошибка: old_string встречается {count} раз. Добавьте контекста или укажите replace_all=true."
    f.write_text(text.replace(old_string, new_string) if replace_all
                 else text.replace(old_string, new_string, 1), encoding="utf-8")
    return f"Файл {path} изменён ({count if replace_all else 1} замен.)"


def tool_glob(pattern: str) -> str:
    pattern = (pattern or "").strip()
    if not pattern:
        return "Ошибка: пустой шаблон"
    if pattern.startswith("/") or ".." in Path(pattern).parts:
        return "Ошибка: шаблон должен быть относительным, без '..'"
    try:
        paths = list(WORKDIR.glob(pattern))
    except (ValueError, NotImplementedError, OSError) as e:
        return f"Ошибка шаблона: {e}"
    matches = []
    for p in paths:
        r = p.resolve()
        if r != WORKDIR and WORKDIR not in r.parents:
            continue
        rel = p.relative_to(WORKDIR)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        matches.append((p.stat().st_mtime, rel.as_posix() + ("/" if p.is_dir() else "")))
    matches.sort(reverse=True)
    if not matches:
        return "Ничего не найдено"
    out = [m[1] for m in matches[:200]]
    return "\n".join(out) + (f"\n...[ещё {len(matches) - 200}]" if len(matches) > 200 else "")


def _iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            yield Path(dirpath) / fn


def tool_grep(pattern: str, path: str = ".", glob: str = None, case_insensitive: bool = False) -> str:
    root = safe_path(path)
    try:
        rx = re.compile(pattern, re.I if case_insensitive else 0)
    except re.error as e:
        return f"Ошибка регулярного выражения: {e}"
    results = []
    for f in _iter_files(root):
        rel = f.relative_to(WORKDIR).as_posix()
        if glob and not (fnmatch.fnmatch(f.name, glob) or fnmatch.fnmatch(rel, glob)):
            continue
        try:
            if f.stat().st_size > 2_000_000:
                continue
            with open(f, "r", encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    if rx.search(line):
                        results.append(f"{rel}:{i}: {line.rstrip()[:300]}")
                        if len(results) >= 100:
                            return "\n".join(results) + "\n...[показаны первые 100 совпадений]"
        except (UnicodeDecodeError, OSError):
            continue
    return "\n".join(results) or "Совпадений нет"


# ============================ КОНСОЛЬ ============================
async def tool_bash(command: str, timeout: int = BASH_TIMEOUT) -> str:
    timeout = min(max(int(timeout or BASH_TIMEOUT), 1), 900)
    proc = await asyncio.create_subprocess_shell(
        wrap_command(command), cwd=str(WORKDIR), env=tool_env(),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        stdin=asyncio.subprocess.DEVNULL, **SPAWN_KW)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        text = out.decode("utf-8", errors="replace")
        return truncate(f"{text}\n[exit code: {proc.returncode}]".strip())
    except asyncio.TimeoutError:
        kill_tree(proc)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass
        return f"Ошибка: команда прервана по таймауту ({timeout} c). Для долгих процессов используйте bash_background."
    except asyncio.CancelledError:
        kill_tree(proc)
        raise


class BgProc:
    def __init__(self, bid: int, command: str, proc):
        self.id, self.command, self.proc = bid, command, proc
        self.chunks: list[str] = []
        self.read_idx = 0
        self.size = 0
        self.started = time.time()
        self.reader = asyncio.create_task(self._read())

    async def _read(self):
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="replace")
                self.chunks.append(s)
                self.size += len(s)
                while self.size > 200_000 and len(self.chunks) > 1:
                    self.size -= len(self.chunks.pop(0))
                    self.read_idx = max(0, self.read_idx - 1)
        except Exception:
            pass
        await self.proc.wait()

    @property
    def running(self) -> bool:
        return self.proc.returncode is None

    def new_output(self) -> str:
        out = "".join(self.chunks[self.read_idx:])
        self.read_idx = len(self.chunks)
        return out

    def status(self) -> str:
        return "работает" if self.running else f"завершён (exit code {self.proc.returncode})"


BG: dict[int, BgProc] = {}
_bg_counter = 0


async def tool_bash_background(command: str) -> str:
    global _bg_counter
    if sum(1 for b in BG.values() if b.running) >= MAX_BG_PROCESSES:
        return f"Ошибка: уже запущено {MAX_BG_PROCESSES} фоновых процессов. Остановите лишние через kill_bash."
    proc = await asyncio.create_subprocess_shell(
        wrap_command(command), cwd=str(WORKDIR), env=tool_env(), limit=1 << 20,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        stdin=asyncio.subprocess.DEVNULL, **SPAWN_KW)
    _bg_counter += 1
    bp = BgProc(_bg_counter, command, proc)
    BG[bp.id] = bp
    await asyncio.sleep(1.5)
    return truncate(f"Фоновый процесс запущен, bash_id={bp.id}, статус: {bp.status()}\n{bp.new_output()}".strip())


async def tool_bash_output(bash_id: int) -> str:
    bp = BG.get(int(bash_id))
    if not bp:
        return f"Ошибка: нет процесса с id {bash_id}. Активные: {list(BG) or 'нет'}"
    if not bp.running:
        await bp.reader
    out = bp.new_output()
    return truncate(f"[статус: {bp.status()}]\n{out or '(нового вывода нет)'}")


async def tool_kill_bash(bash_id: int) -> str:
    bp = BG.get(int(bash_id))
    if not bp:
        return f"Ошибка: нет процесса с id {bash_id}"
    if bp.running:
        kill_tree(bp.proc)
        try:
            await asyncio.wait_for(bp.proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass
        return f"Процесс {bash_id} остановлен"
    return f"Процесс {bash_id} уже завершён ({bp.status()})"


def kill_all_bg():
    for bp in BG.values():
        if bp.running:
            kill_tree(bp.proc)


# ============================ ИНТЕРНЕТ ============================
def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read(2_000_000)
        charset = r.headers.get_content_charset() or "utf-8"
    text = raw.decode(charset, errors="replace")
    text = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


async def tool_web_fetch(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        return "Ошибка: нужен http(s) URL"
    try:
        return truncate(await asyncio.to_thread(_fetch, url))
    except Exception as e:
        return f"Ошибка загрузки: {e}"


def _decode_ddg_href(href: str) -> str:
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    real = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg")
    return real[0] if real else href


def _parse_ddg(page: str, link_class: str, snip_class: str, snip_end: str, limit: int = 8) -> str:
    """Общий разбор выдачи DuckDuckGo: порядок атрибутов и кавычки могут отличаться."""
    link_rx = re.compile(r"<a\b([^>]*class=['\"]" + link_class + r"['\"][^>]*)>(.*?)</a>", re.S)
    snip_rx = re.compile(r"class=['\"]" + snip_class + r"['\"][^>]*>(.*?)" + snip_end, re.S)
    matches = list(link_rx.finditer(page))
    out = []
    for i, m in enumerate(matches[:limit]):
        attrs, title = m.group(1), m.group(2)
        hm = re.search(r"href=['\"]([^'\"]+)['\"]", attrs)
        if not hm:
            continue
        url = _decode_ddg_href(hm.group(1))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(page)
        sm = snip_rx.search(page, m.end(), end)
        snippet = clean_html(sm.group(1)) if sm else ""
        out.append(f"{len(out) + 1}. {clean_html(title)}\n   {url}\n   {snippet}")
    return "\n".join(out)


def parse_search(page: str, limit: int = 8) -> str:
    return _parse_ddg(page, "result__a", "result__snippet", r"</a>", limit)


def parse_lite(page: str, limit: int = 8) -> str:
    return _parse_ddg(page, "result-link", "result-snippet", r"</td>", limit)


def _ddg_request(url: str, data: bytes = None) -> str:
    headers = {"User-Agent": UA, "Accept-Language": "ru,en;q=0.8"}
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read(1_500_000).decode("utf-8", errors="replace")


def _search(query: str) -> str:
    data = urllib.parse.urlencode({"q": query}).encode()
    qs = urllib.parse.urlencode({"q": query})
    attempts = [
        ("https://html.duckduckgo.com/html/", data),
        ("https://lite.duckduckgo.com/lite/?" + qs, None),
        ("https://html.duckduckgo.com/html/?" + qs, None),
    ]
    last_err = None
    for url, payload in attempts:
        try:
            page = _ddg_request(url, payload)
            res = parse_search(page) or parse_lite(page)
            if res:
                return res
        except Exception as e:
            last_err = e
    if last_err:
        raise last_err
    return ""


async def tool_web_search(query: str) -> str:
    try:
        res = await asyncio.to_thread(_search, query)
    except Exception as e:
        return f"Ошибка поиска: {e}"
    return res or "Ничего не найдено (или поисковик временно отказал; попробуйте переформулировать запрос)."


# ============================ TODO И ОТПРАВКА ФАЙЛОВ ============================
TODO_ICONS = {"pending": "⬜", "in_progress": "🔄", "completed": "✅"}


def fmt_todos(todos: list[dict]) -> str:
    if not todos:
        return "Задач нет."
    lines = [f"{TODO_ICONS.get(t.get('status'), '⬜')} {t.get('content', '')}" for t in todos]
    done = sum(1 for t in todos if t.get("status") == "completed")
    return "\n".join(lines) + f"\n\nВыполнено: {done} из {len(todos)}"


TOOL_ICONS = {
    "list_dir": "📂", "read_file": "📄", "write_file": "💾", "edit_file": "✏️",
    "glob": "🔍", "grep": "🔎", "bash": "🖥", "bash_background": "🚀",
    "bash_output": "ℹ️", "kill_bash": "🛑", "web_search": "🌐", "web_fetch": "🌐",
    "todo_write": "📋", "send_file": "📤",
}


def _tool_body(name: str, args: dict) -> str:
    if name in ("bash", "bash_background"):
        return str(args.get("command", ""))
    if name in ("read_file", "write_file", "edit_file", "list_dir", "send_file"):
        parts = [str(args.get("path", ""))]
        for k in ("offset", "limit"):
            if args.get(k) is not None:
                parts.append(f"{k}={args[k]}")
        return "  ".join(parts)
    if name in ("web_search", "web_fetch", "glob"):
        return str(args.get("query") or args.get("url") or args.get("pattern") or "")
    if name == "grep":
        parts = [str(args.get("pattern", ""))]
        if args.get("path"):
            parts.append(f"в {args['path']}")
        if args.get("glob"):
            parts.append(f"({args['glob']})")
        return "  ".join(parts)
    return json.dumps(args, ensure_ascii=False)


def format_tool_call(name: str, args: dict) -> str:
    icon = TOOL_ICONS.get(name, "🔧")
    title = {"bash_background": "bash (фон)"}.get(name, name)
    body = truncate(_tool_body(name, args), 600)
    return (f"{icon} <b>{html.escape(title)}</b>\n"
            f"<blockquote expandable><pre>{html.escape(body)}</pre></blockquote>")


def format_tool_result(result: str) -> str:
    icon = "❌" if result.startswith("Ошибка") else "✅"
    return f"{icon} <blockquote expandable><pre>{html.escape(truncate(result, 1500))}</pre></blockquote>"


async def tool_todo_write(bot, chat_id, todos) -> str:
    if isinstance(todos, str):
        todos = json.loads(todos)
    if not isinstance(todos, list) or not all(isinstance(t, dict) and "content" in t for t in todos):
        return "Ошибка: todos должен быть списком объектов {content, status}"
    clean = [{"content": str(t["content"]), "status": t.get("status", "pending")} for t in todos]
    agent.todos = clean
    agent.save()
    if bot:
        await send(bot, chat_id, "📋 <b>План задач</b>\n" + html.escape(fmt_todos(clean)), raw_html=True)
    return "Список задач обновлён."


async def tool_send_file(bot, chat_id, path: str, caption: str = "") -> str:
    try:
        f = safe_path(path)
    except PermissionError as e:
        return f"Ошибка: {e}"
    if not f.is_file():
        return f"Ошибка: файл не найден: {path}"
    if f.stat().st_size > 50 * 1024 * 1024:
        return "Ошибка: файл больше 50 МБ, Telegram не примет"
    if not bot:
        return "Ошибка: нет подключения к чату"
    await bot.send_document(chat_id, FSInputFile(f),
                            caption=(caption or "")[:1024] or None, parse_mode=None)
    return f"Файл {path} отправлен пользователю"


# ============================ ПОДТВЕРЖДЕНИЕ ОПАСНЫХ КОМАНД ============================
DANGEROUS_RX = [re.compile(p, re.I) for p in [
    r"\bsudo\b",
    r"\brm\s+(?:-[a-z]*[rf]|--recursive|--force)",
    r"\bmkfs(?:\.\w+)?\b",
    r"\bdd\b[^\n]*\bof=/dev/",
    r"\b(?:shutdown|reboot|halt|poweroff)\b",
    r"\bkill\s+-9\s+1\b",
    r":\(\)\s*\{[^}]*\}\s*;\s*:",
    r"\bchmod\s+-R\s+777\s+/",
    r"(?:curl|wget)\b[^|\n]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b",
    r"\bgit\s+push\b[^\n]*(?:--force|(?:^|\s)-f(?:\s|$))",
    r">\s*/dev/(?:sd|nvme|hd)",
    r"\b(?:userdel|groupdel|passwd)\b",
    r"\bcrontab\s+-r\b",
]]


def is_dangerous(command: str) -> bool:
    return any(rx.search(command or "") for rx in DANGEROUS_RX)


PENDING_CONFIRMS: dict[str, asyncio.Future] = {}
_confirm_counter = 0


def resolve_confirm(cid: str, approved: bool) -> bool:
    fut = PENDING_CONFIRMS.get(cid)
    if fut and not fut.done():
        fut.set_result(approved)
        return True
    return False


async def confirm_action(bot, chat_id, description: str) -> bool:
    """Спрашивает пользователя кнопками. Без bot (тесты/офлайн) — запрещает."""
    global _confirm_counter
    if not CONFIRM_DANGEROUS:
        return True
    if bot is None:
        return False
    _confirm_counter += 1
    cid = f"c{_confirm_counter}"
    fut = asyncio.get_running_loop().create_future()
    PENDING_CONFIRMS[cid] = fut
    kb = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="✅ Разрешить", callback_data=f"confirm:{cid}:yes"),
        InlineKeyboardButton(text="❌ Отклонить", callback_data=f"confirm:{cid}:no")]])
    try:
        await bot.send_message(
            chat_id,
            "⚠️ <b>Опасная команда</b>\n<blockquote expandable><pre>" +
            html.escape(truncate(description, 600)) +
            "</pre></blockquote>\nРазрешить выполнение?",
            parse_mode=ParseMode.HTML, reply_markup=kb)
    except Exception as e:
        PENDING_CONFIRMS.pop(cid, None)
        log.warning("Не удалось запросить подтверждение: %s", e)
        return False
    log.info("Запрошено подтверждение [%s]: %s", cid, truncate(description, 120))
    try:
        approved = await asyncio.wait_for(fut, CONFIRM_TIMEOUT)
    except asyncio.TimeoutError:
        approved = False
        log.info("Подтверждение [%s] истекло", cid)
    finally:
        PENDING_CONFIRMS.pop(cid, None)
    return approved


SYNC_TOOLS = {"list_dir": tool_list_dir, "read_file": tool_read_file, "write_file": tool_write_file,
              "edit_file": tool_edit_file, "glob": tool_glob, "grep": tool_grep}
ASYNC_TOOLS = {"bash": tool_bash, "bash_background": tool_bash_background, "bash_output": tool_bash_output,
               "kill_bash": tool_kill_bash, "web_fetch": tool_web_fetch, "web_search": tool_web_search}


async def run_tool(name: str, args: dict, bot=None, chat_id=None) -> str:
    t0 = time.time()
    try:
        if not isinstance(args, dict):
            return "Ошибка: аргументы инструмента должны быть объектом"
        if name in ("bash", "bash_background") and is_dangerous(args.get("command", "")):
            if not await confirm_action(bot, chat_id, args.get("command", "")):
                log.info("Команда отклонена: %s", truncate(args.get("command", ""), 120))
                return "Ошибка: команда отклонена пользователем (или истёк таймаут подтверждения)."
        if name in SYNC_TOOLS:
            res = truncate(SYNC_TOOLS[name](**args))
        elif name in ASYNC_TOOLS:
            res = await ASYNC_TOOLS[name](**args)
        elif name == "todo_write":
            res = await tool_todo_write(bot, chat_id, **args)
        elif name == "send_file":
            res = await tool_send_file(bot, chat_id, **args)
        else:
            return f"Ошибка: неизвестный инструмент {name}"
        log.info("tool %s за %.2fs -> %d симв.", name, time.time() - t0, len(res))
        return res
    except TypeError as e:
        log.warning("tool %s: ошибка аргументов %s", name, e)
        return f"Ошибка аргументов инструмента {name}: {e}"
    except Exception as e:
        log.exception("tool %s упал", name)
        return f"Ошибка {type(e).__name__}: {e}"


# ============================ МОДЕЛЬ ============================
class LLM:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.think_end_id = None

    def load(self):
        log.info("[model] Загрузка %s в 4-bit...", MODEL_ID)
        if not torch.cuda.is_available():
            log.warning("[model] CUDA не найдена. bitsandbytes 4-bit почти наверняка не заработает на CPU.")
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        try:
            ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        except Exception:
            ver = (0, 0)
        dtype_kw = {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}
        kwargs = dict(quantization_config=bnb, device_map="auto", trust_remote_code=True, **dtype_kw)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
        except Exception as e:
            log.warning("[model] AutoModelForCausalLM не подошёл (%s); пробую ImageTextToText", e)
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        tid = self.tokenizer.convert_tokens_to_ids("</think>")
        unk = self.tokenizer.unk_token_id
        self.think_end_id = tid if isinstance(tid, int) and tid >= 0 and tid != unk else None
        log.info("[model] Готово. think_end_id=%s, бюджет рассуждений=%s.", self.think_end_id, THINKING_BUDGET)

    def _generate_sync(self, messages: list[dict], tools=TOOLS, enable_thinking=ENABLE_THINKING,
                       max_new_tokens=MAX_NEW_TOKENS) -> str:
        tok = self.tokenizer
        prompt = tok.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking)
        inputs = tok(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]
        stop_event = self.stop_event
        think_end_id = self.think_end_id

        class Stopper(StoppingCriteria):
            """Остановка по /stop и бюджету thinking."""

            def __init__(self, budget):
                self.budget = budget
                self.budget_hit = False
                self.steps = 0

            def __call__(self, input_ids, scores, **kw):
                if stop_event.is_set():
                    return True
                self.steps += 1
                if self.budget is not None:
                    new = input_ids[0, input_len:]
                    if new.shape[0] >= self.budget and think_end_id not in new.tolist():
                        self.budget_hit = True
                        return True
                return False

        gen_kwargs = dict(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K)
        budget = THINKING_BUDGET if (enable_thinking and think_end_id is not None) else None
        with self.lock, torch.inference_mode():
            stopper = Stopper(budget)
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      stopping_criteria=StoppingCriteriaList([stopper]), **gen_kwargs)
            new_ids = out[0][input_len:]
            if stopper.budget_hit and not stop_event.is_set():
                remaining = max_new_tokens - int(new_ids.shape[0]) - 1
                if remaining > 0:
                    inj = torch.tensor([think_end_id], dtype=out.dtype, device=out.device)
                    closed = torch.cat([out[0], inj]).unsqueeze(0)
                    mask = torch.ones(closed.shape, dtype=torch.long, device=closed.device)
                    out2 = self.model.generate(input_ids=closed, attention_mask=mask,
                                               max_new_tokens=remaining,
                                               stopping_criteria=StoppingCriteriaList([Stopper(None)]),
                                               **gen_kwargs)
                    new_ids = out2[0][input_len:]
        text = tok.decode(new_ids, skip_special_tokens=False)
        return strip_control_tokens(text)

    async def generate(self, messages: list[dict]) -> str:
        return await asyncio.to_thread(self._generate_sync, messages)

    def _count_sync(self, messages: list[dict]) -> int:
        if self.tokenizer is None:
            return sum(len(m.get("content") or "") for m in messages) // 3 + 16 * len(messages)
        text = self.tokenizer.apply_chat_template(
            messages, tools=TOOLS, tokenize=False, add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING)
        return len(self.tokenizer(text)["input_ids"])

    async def count_tokens(self, messages: list[dict]) -> int:
        return await asyncio.to_thread(self._count_sync, messages)

    async def summarize(self, old_messages: list[dict]) -> str:
        rendered = []
        for m in old_messages:
            rendered.append(f"{m.get('role')}: {truncate(m.get('content') or '', 1500)}")
        text = "\n".join(rendered)[-24000:]
        msgs = [{"role": "system", "content": COMPACT_PROMPT}, {"role": "user", "content": text}]
        raw = await asyncio.to_thread(self._generate_sync, msgs, None, False, COMPACT_MAX_TOKENS)
        if "</think>" in raw:
            raw = raw.split("</think>")[-1]
        return raw.strip()


llm = LLM()


# ============================ ПАРСИНГ ОТВЕТА ============================
def split_thinking(text: str) -> tuple[str, str]:
    if "</think>" in text:
        think, content = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), content.strip()
    if ENABLE_THINKING:
        return text.replace("<think>", "").strip(), ""
    return "", text.strip()


def _coerce(name: str, key: str, value: str):
    for t in TOOLS:
        if t["function"]["name"] == name:
            typ = t["function"]["parameters"]["properties"].get(key, {}).get("type")
            if typ == "integer":
                try:
                    return int(value.strip())
                except ValueError:
                    return value
            if typ == "boolean":
                return value.strip().lower() in ("true", "1", "yes")
            if typ in ("array", "object"):
                try:
                    return json.loads(value)
                except ValueError:
                    return value
    return value


def parse_tool_calls(content: str) -> tuple[str, list[dict]]:
    calls = []
    tc_rx = re.escape(T_OPEN) + r"(.*?)(?:" + re.escape(T_CLOSE) + r"|$)"
    for block in re.findall(tc_rx, content, flags=re.S):
        block = block.strip()
        if block.startswith("{"):
            try:
                d = json.loads(block)
                args = d.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"name": d["name"], "arguments": args})
            except Exception:
                continue
    fn_rx = re.escape(F_OPEN) + r"([^>\s]+)>(.*?)(?:" + re.escape(F_CLOSE) + r"|$)"
    for m in re.finditer(fn_rx, content, flags=re.S):
        name, body = m.group(1), m.group(2)
        args = {}
        parts = re.split(re.escape(P_OPEN) + r"([^>\s]+)>", body)
        for i in range(1, len(parts) - 1, 2):
            key = parts[i]
            val = re.sub(re.escape(P_CLOSE) + r"\s*$", "", parts[i + 1])
            if val.startswith("\n"):
                val = val[1:]
            if val.endswith("\n"):
                val = val[:-1]
            args[key] = _coerce(name, key, val)
        calls.append({"name": name, "arguments": args})
    text = re.sub(tc_rx, "", content, flags=re.S)
    text = re.sub(fn_rx, "", text, flags=re.S)
    text = text.replace(T_OPEN, "").replace(T_CLOSE, "").strip()
    return text, calls


def _is_overflow_error(e: Exception) -> bool:
    s = str(e).lower()
    return any(k in s for k in ("out of memory", "cuda", "index out of range",
                                "maximum sequence length", "sequence length", "kv cache"))


# ============================ АГЕНТ ============================
class Agent:
    def __init__(self):
        self.history: list[dict] = []
        self.todos: list[dict] = []
        self.task: asyncio.Task | None = None

    def reset(self):
        self.history.clear()
        self.todos.clear()
        try:
            SESSION_FILE.unlink()
        except FileNotFoundError:
            pass

    def save(self):
        try:
            self.history = self.history[-MAX_HISTORY_MESSAGES * 3:]
            tmp = SESSION_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps({"history": self.history, "todos": self.todos},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(SESSION_FILE)
        except Exception as e:
            log.warning("[session] не удалось сохранить: %s", e)

    def load(self):
        try:
            data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
            self.history = data.get("history", [])
            self.todos = data.get("todos", [])
            log.info("[session] Загружено сообщений: %d", len(self.history))
        except FileNotFoundError:
            pass
        except Exception as e:
            log.warning("[session] не удалось прочитать (%s); начинаю с чистого листа", e)

    def _messages(self) -> list[dict]:
        hist = self.history[-MAX_HISTORY_MESSAGES:]
        while hist and hist[0]["role"] != "user":
            hist = hist[1:]
        return [{"role": "system", "content": build_system_prompt()}] + hist

    async def compact(self, bot, chat_id, force: bool = False):
        """Сжимает старую часть истории в сводку, свежие сообщения сохраняет."""
        if len(self.history) <= COMPACT_KEEP_RECENT + 2 and not force:
            return
        before = await llm.count_tokens(self._messages())
        old = self.history[:-COMPACT_KEEP_RECENT] if len(self.history) > COMPACT_KEEP_RECENT else []
        recent = self.history[-COMPACT_KEEP_RECENT:]
        summary = ""
        if old:
            try:
                summary = await llm.summarize(old)
            except Exception as e:
                log.warning("Сжатие не удалось (%s); просто обрезаю старое", e)
        if not summary:
            summary = "(ранняя часть диалога опущена)"
        self.history = [{"role": "user", "content": "[Сводка ранней части диалога]\n" + summary}] + recent
        # если после сжатия всё ещё много — режем самые старые из recent
        while len(self.history) > 3 and await llm.count_tokens(self._messages()) > MAX_CONTEXT_TOKENS:
            del self.history[1]
        self.save()
        after = await llm.count_tokens(self._messages())
        log.info("Контекст сжат: ~%d -> ~%d токенов", before, after)
        if bot:
            await send(bot, chat_id, f"🗜 Контекст сжат: ~{before} → ~{after} токенов.")

    async def maybe_compact(self, bot, chat_id):
        if not COMPACT_ENABLED:
            return
        try:
            tokens = await llm.count_tokens(self._messages())
        except Exception:
            return
        if tokens >= int(MAX_CONTEXT_TOKENS * COMPACT_AT_RATIO):
            await self.compact(bot, chat_id)

    async def _generate_step(self, bot, chat_id):
        """Один шаг генерации; при переполнении контекста — сжатие и повтор."""
        async def do_gen():
            return await llm.generate(self._messages())

        try:
            return await do_gen()
        except Exception as e:
            if _is_overflow_error(e):
                log.warning("Переполнение при генерации (%s); сжимаю контекст и повторяю", e)
                await self.compact(bot, chat_id, force=True)
                return await do_gen()
            raise

    async def run(self, user_text: str, bot: Bot, chat_id: int):
        self.history.append({"role": "user", "content": user_text})
        llm.stop_event.clear()
        log.info("Запрос: %s", truncate(user_text, 200))
        typing_task = asyncio.create_task(self._typing(bot, chat_id))
        try:
            for step in range(1, MAX_AGENT_STEPS + 1):
                await self.maybe_compact(bot, chat_id)
                raw = await self._generate_step(bot, chat_id)
                if llm.stop_event.is_set():
                    await send(bot, chat_id, "⛔ Остановлено.")
                    return
                thinking, content = split_thinking(raw)
                text, calls = parse_tool_calls(content)

                if SHOW_THINKING and thinking:
                    snippet = thinking if len(thinking) < 3000 else thinking[:1500] + "\n...\n" + thinking[-1400:]
                    await send(bot, chat_id,
                               f"💭 <b>Рассуждения</b>\n<blockquote expandable>{html.escape(snippet)}</blockquote>",
                               raw_html=True)
                if text:
                    await send(bot, chat_id, text)

                self.history.append({"role": "assistant", "content": content or "(пустой ответ)"})

                if not calls:
                    if not content:
                        if thinking:
                            await send(bot, chat_id, "⚠️ Рассуждение оборвано по лимиту токенов. "
                                                     "Попробуйте переформулировать задачу проще или разбить её на части.")
                        else:
                            await send(bot, chat_id, "⚠️ Модель не дала ответа (возможно, упёрлась в лимит токенов).")
                    return

                for call in calls:
                    name, args = call["name"], call["arguments"]
                    if name != "todo_write":
                        await send(bot, chat_id, format_tool_call(name, args), raw_html=True)
                    result = await run_tool(name, args, bot, chat_id)
                    if name not in ("todo_write", "send_file"):
                        await send(bot, chat_id, format_tool_result(result), raw_html=True)
                    self.history.append({"role": "tool", "content": result})
                self.save()
            await send(bot, chat_id, f"⚠️ Достигнут лимит шагов ({MAX_AGENT_STEPS}). Напишите «продолжай», если нужно.")
        except asyncio.CancelledError:
            await send(bot, chat_id, "⛔ Задача отменена.")
            raise
        except Exception as e:
            log.exception("Ошибка агента")
            await send(bot, chat_id,
                       f"❌ <b>Ошибка агента</b>\n<code>{html.escape(type(e).__name__ + ': ' + str(e))}</code>",
                       raw_html=True)
        finally:
            typing_task.cancel()
            self.save()

    @staticmethod
    async def _typing(bot: Bot, chat_id: int):
        while True:
            try:
                await bot.send_chat_action(chat_id, ChatAction.TYPING)
            except Exception:
                pass
            await asyncio.sleep(4)

    def busy(self) -> bool:
        return bool(self.task and not self.task.done())


agent = Agent()


# ============================ TELEGRAM ============================
async def send_raw(bot: Bot, chat_id: int, html_text: str):
    for part in split_html(html_text) or [""]:
        try:
            await bot.send_message(chat_id, part, parse_mode=ParseMode.HTML)
        except TelegramRetryAfter as e:
            await asyncio.sleep(e.retry_after)
            try:
                await bot.send_message(chat_id, part, parse_mode=ParseMode.HTML)
            except Exception:
                pass
        except Exception:
            plain = html.unescape(re.sub(r"<[^>]+>", "", part))
            try:
                await bot.send_message(chat_id, plain, parse_mode=None)
            except Exception:
                log.warning("Не удалось отправить сообщение", exc_info=True)


async def send(bot: Bot, chat_id: int, text: str, raw_html: bool = False):
    await send_raw(bot, chat_id, text if raw_html else html.escape(text))


HELP = ("🤖 <b>Агент на Qwen3.5-4B</b>\n\n"
        "Напишите поручение — я выполню его в рабочей папке. Можно присылать файлы "
        "(они сохраняются в <code>uploads/</code>); с подписью файл сразу уходит в работу.\n"
        "Постоянные инструкции — в файле <code>CLAUDE.md</code> рабочей папки.\n\n"
        "<b>Команды</b>\n"
        "/clear — очистить контекст и сессию\n"
        "/stop — остановить текущую задачу\n"
        "/compact — сжать контекст вручную\n"
        "/status — состояние агента и фоновых процессов\n"
        "/todo — текущий план задач\n"
        "/help — эта справка")


async def main():
    if BOT_TOKEN.startswith("PUT_") or not ALLOWED_USER_ID:
        sys.exit("Заполните BOT_TOKEN и ALLOWED_USER_ID в начале main.py")

    ensure_claude_md()
    await asyncio.to_thread(ensure_venv)
    await asyncio.to_thread(llm.load)
    agent.load()

    bot = Bot(BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.message.filter(F.from_user.id == ALLOWED_USER_ID)
    dp.callback_query.filter(F.from_user.id == ALLOWED_USER_ID)

    @dp.error()
    async def on_error(event: ErrorEvent):
        log.error("Ошибка диспетчера: %s", event.exception, exc_info=event.exception)

    @dp.message(Command("start", "help"))
    async def cmd_help(m: Message):
        await m.answer(HELP)

    @dp.message(Command("clear"))
    async def cmd_clear(m: Message):
        if agent.busy():
            await m.answer("⏳ Сначала остановите задачу: /stop")
            return
        agent.reset()
        await m.answer("🧹 Контекст и сессия очищены.")

    @dp.message(Command("stop"))
    async def cmd_stop(m: Message):
        if agent.busy():
            llm.stop_event.set()
            agent.task.cancel()
        else:
            await m.answer("Сейчас нет активной задачи.")

    @dp.message(Command("compact"))
    async def cmd_compact(m: Message):
        if agent.busy():
            await m.answer("⏳ Сначала остановите задачу: /stop")
            return
        await agent.compact(bot, m.chat.id, force=True)

    @dp.message(Command("todo"))
    async def cmd_todo(m: Message):
        await m.answer("📋 <b>План задач</b>\n" + html.escape(fmt_todos(agent.todos)))

    @dp.message(Command("status"))
    async def cmd_status(m: Message):
        try:
            tokens = await llm.count_tokens(agent._messages())
        except Exception:
            tokens = -1
        busy = agent.busy()
        lines = ["🤖 <b>Статус агента</b>", "",
                 f"🧠 Модель: <code>{html.escape(MODEL_ID)}</code> (4-bit)",
                 f"💭 Thinking: {'вкл' if ENABLE_THINKING else 'выкл'} (бюджет {THINKING_BUDGET} токенов)",
                 f"📏 Контекст: ~{tokens} / {MAX_CONTEXT_TOKENS} токенов (сжатие при {int(MAX_CONTEXT_TOKENS * COMPACT_AT_RATIO)})",
                 f"{'🟡 Состояние: занят' if busy else '🟢 Состояние: свободен'}",
                 f"💬 Сообщений в истории: {len(agent.history)}",
                 f"📝 CLAUDE.md: {'есть' if CLAUDE_FILE.exists() else 'нет'}",
                 f"📁 Рабочая папка: <code>{html.escape(str(WORKDIR))}</code>"]
        running = [b for b in BG.values() if b.running]
        if running:
            lines.append("")
            lines.append(f"⚙️ <b>Фоновые процессы</b> ({len(running)})")
            for b in running:
                lines.append(f"  • #{b.id} <code>{html.escape(b.command[:60])}</code> ({int(time.time() - b.started)} c)")
        else:
            lines.append("⚙️ Фоновых процессов нет")
        await m.answer("\n".join(lines))

    @dp.callback_query(F.data.startswith("confirm:"))
    async def on_confirm(cb: CallbackQuery):
        try:
            _, cid, verdict = cb.data.split(":")
        except ValueError:
            await cb.answer("Некорректные данные")
            return
        approved = verdict == "yes"
        ok = resolve_confirm(cid, approved)
        await cb.answer("Разрешено" if approved else "Отклонено")
        try:
            await cb.message.edit_text(
                ("✅ Разрешено" if approved else "❌ Отклонено") + ("" if ok else " (истекло)"),
                reply_markup=None)
        except Exception:
            pass

    @dp.message(F.document | F.photo | F.video | F.audio | F.voice | F.animation)
    async def on_file(m: Message):
        if agent.busy():
            await m.answer("⏳ Я ещё занят предыдущей задачей. /stop — чтобы остановить.")
            return
        if m.document:
            tg_file = m.document
            name = m.document.file_name or f"file_{m.document.file_unique_id}"
        elif m.photo:
            tg_file = m.photo[-1]
            name = f"photo_{tg_file.file_unique_id}.jpg"
        elif m.video:
            tg_file = m.video
            name = m.video.file_name or f"video_{m.video.file_unique_id}.mp4"
        elif m.audio:
            tg_file = m.audio
            name = m.audio.file_name or f"audio_{m.audio.file_unique_id}.mp3"
        elif m.voice:
            tg_file = m.voice
            name = f"voice_{m.voice.file_unique_id}.ogg"
        else:
            tg_file = m.animation
            name = m.animation.file_name or f"animation_{m.animation.file_unique_id}.mp4"
        name = Path(name).name
        name = re.sub(r"[^\w.\- ]", "_", name).lstrip(".") or "file"
        if (tg_file.file_size or 0) > MAX_UPLOAD_MB * 1024 * 1024:
            await m.answer(f"Файл больше {MAX_UPLOAD_MB} МБ, Telegram не позволяет боту его скачать.")
            return
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOAD_DIR / name
        stem, suffix = Path(name).stem, Path(name).suffix
        i = 1
        while dest.exists():
            dest = UPLOAD_DIR / f"{stem}_{i}{suffix}"
            i += 1
        await bot.download(tg_file, destination=dest)
        note = f"[Пользователь загрузил файл: uploads/{dest.name}]"
        caption = (m.caption or "").strip()
        if caption:
            agent.task = asyncio.create_task(agent.run(f"{note}\n{caption}", bot, m.chat.id))
        else:
            agent.history.append({"role": "user", "content": note})
            agent.save()
            await m.answer(f"📥 Сохранено: <code>uploads/{html.escape(dest.name)}</code>. Напишите, что с ним сделать.")

    @dp.message(F.text)
    async def on_text(m: Message):
        if agent.busy():
            await m.answer("⏳ Я ещё занят предыдущей задачей. /stop — чтобы остановить.")
            return
        agent.task = asyncio.create_task(agent.run(m.text, bot, m.chat.id))

    log.info("[bot] Запущен. Пользователь: %s. Папка: %s", ALLOWED_USER_ID, WORKDIR)
    try:
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot)
    finally:
        kill_all_bg()
        try:
            await bot.session.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        kill_all_bg()
        log.info("[bot] Остановлен.")
