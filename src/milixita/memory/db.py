"""Gestión de conexiones SQLite WAL, carga de sqlite-vec y transacciones BEGIN IMMEDIATE."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import weakref
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TypeVar

import aiosqlite
import sqlite_vec


T = TypeVar("T")

SCHEMA_PATH: Path = Path(__file__).resolve().with_name("schema.sql")

_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode = WAL;",
    "PRAGMA synchronous = NORMAL;",
    "PRAGMA foreign_keys = ON;",
    "PRAGMA busy_timeout = 5000;",
    "PRAGMA temp_store = MEMORY;",
    "PRAGMA cache_size = -32768;",
)


def configure_sync_connection(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Aplica los PRAGMAs obligatorios y carga la extensión `sqlite-vec`."""
    conn.row_factory = sqlite3.Row
    for pragma in _PRAGMAS:
        conn.execute(pragma)
    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)
    return conn


async def configure_async_connection(conn: aiosqlite.Connection) -> aiosqlite.Connection:
    """Aplica los PRAGMAs obligatorios y carga `sqlite-vec` en una conexión `aiosqlite`."""
    conn.row_factory = sqlite3.Row
    for pragma in _PRAGMAS:
        await conn.execute(pragma)
    await conn.enable_load_extension(True)
    try:
        await conn.load_extension(sqlite_vec.loadable_path())
    finally:
        await conn.enable_load_extension(False)
    return conn


class DatabaseManager:
    """Administrador central de SQLite WAL + FTS5 + `sqlite-vec` (CPU, sin bloqueo)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        schema_path: Path | None = None,
    ) -> None:
        self._raw_path = str(db_path)
        self._is_memory = self._raw_path == ":memory:" or self._raw_path.startswith("file::memory:")
        self.db_path: Path | None = None if self._is_memory else Path(db_path).expanduser()
        self.schema_path: Path = schema_path or SCHEMA_PATH

        self._sync_lock = threading.RLock()
        self._sync_conn: sqlite3.Connection | None = None
        self._async_conn: aiosqlite.Connection | None = None
        self._async_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
            weakref.WeakKeyDictionary()
        )
        self._initialized = False

    @property
    def is_memory(self) -> bool:
        """Indica si la base de datos opera en memoria."""
        return self._is_memory

    def _ensure_parent_dir(self) -> None:
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._async_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._async_locks[loop] = lock
        return lock

    def open_sync(self) -> sqlite3.Connection:
        """Abre una conexión síncrona nueva con PRAGMAs WAL y `sqlite-vec` cargado."""
        self._ensure_parent_dir()
        target = self._raw_path if self._is_memory else str(self.db_path)
        conn = sqlite3.connect(
            target,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            configure_sync_connection(conn)
        except Exception:
            conn.close()
            raise
        return conn

    async def open_async(self) -> aiosqlite.Connection:
        """Abre una conexión asíncrona nueva con PRAGMAs WAL y `sqlite-vec` cargado."""
        self._ensure_parent_dir()
        target = self._raw_path if self._is_memory else str(self.db_path)
        conn = await aiosqlite.connect(
            target,
            timeout=5.0,
            isolation_level=None,
        )
        try:
            await configure_async_connection(conn)
        except Exception:
            await conn.close()
            raise
        return conn

    def _get_or_open_managed_sync(self) -> sqlite3.Connection:
        if self._sync_conn is None:
            self._sync_conn = self.open_sync()
        return self._sync_conn

    async def _get_or_open_managed_async(self) -> aiosqlite.Connection:
        if self._async_conn is None:
            self._async_conn = await self.open_async()
        return self._async_conn

    def initialize(self) -> None:
        """Ejecuta `schema.sql` de manera idempotente en modo síncrono."""
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self._sync_lock:
            conn = self._get_or_open_managed_sync()
            # executescript emite COMMIT implícito si hay transacción abierta y ejecuta DDL completo.
            conn.executescript(schema_sql)
            self._initialized = True

    async def initialize_async(self) -> None:
        """Ejecuta `schema.sql` de manera idempotente en modo asíncrono."""
        if self._is_memory:
            self.initialize()
            return
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        lock = self._get_async_lock()
        async with lock:
            conn = await self._get_or_open_managed_async()
            await conn.executescript(schema_sql)
            self._initialized = True

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Entrega la conexión síncrona gestionada para lecturas rápidas bajo lock."""
        with self._sync_lock:
            conn = self._get_or_open_managed_sync()
            yield conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Abre una transacción corta `BEGIN IMMEDIATE` síncrona con rollback automático."""
        with self._sync_lock:
            conn = self._get_or_open_managed_sync()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT")

    @asynccontextmanager
    async def async_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Abre una transacción corta `BEGIN IMMEDIATE` asíncrona con rollback automático."""
        lock = self._get_async_lock()
        async with lock:
            conn = await self._get_or_open_managed_async()
            await conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                if conn.in_transaction:
                    await conn.execute("ROLLBACK")
                raise
            else:
                if conn.in_transaction:
                    await conn.execute("COMMIT")

    async def run_sync_read(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Ejecuta una lectura síncrona segura sin bloquear el loop de eventos."""

        def _exec() -> T:
            with self.connection() as conn:
                return fn(conn)

        return await asyncio.to_thread(_exec)

    async def run_sync_tx(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Ejecuta una transacción `BEGIN IMMEDIATE` síncrona en hilo trabajador."""

        def _exec() -> T:
            with self.transaction() as conn:
                return fn(conn)

        return await asyncio.to_thread(_exec)

    def integrity_check(self) -> str:
        """Ejecuta `PRAGMA integrity_check` y retorna el resultado textual."""
        with self.connection() as conn:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            return str(row[0]) if row is not None else ""

    def close(self) -> None:
        """Cierra la conexión síncrona gestionada (ejecuta checkpoint WAL si aplica)."""
        with self._sync_lock:
            if self._sync_conn is not None:
                try:
                    if not self._is_memory:
                        self._sync_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error:
                    pass
                finally:
                    self._sync_conn.close()
                    self._sync_conn = None

    async def aclose(self) -> None:
        """Cierra conexiones asíncronas y síncronas gestionadas."""
        if self._async_conn is not None:
            try:
                await self._async_conn.close()
            finally:
                self._async_conn = None
        self.close()


__all__ = [
    "DatabaseManager",
    "SCHEMA_PATH",
    "configure_async_connection",
    "configure_sync_connection",
]
