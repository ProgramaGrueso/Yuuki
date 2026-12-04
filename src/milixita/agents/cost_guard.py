"""Control de cuotas, presupuestos de tokens/pasos y circuit breaker para agentes."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


class TaskQuotaError(RuntimeError):
    """Error base por violación de cuota, presupuesto o circuit breaker."""


class ActiveTaskLimitError(TaskQuotaError):
    """Se alcanzó el límite máximo de tareas activas simultáneas."""


class BudgetExceededError(TaskQuotaError):
    """Se agotó el presupuesto de pasos o tokens de la tarea."""


class TaskWallTimeoutError(TaskQuotaError):
    """La tarea excedió su tiempo máximo de pared (`max_wall_time_s`)."""


class CircuitBreakerOpenError(TaskQuotaError):
    """Circuit breaker activado tras errores consecutivos de herramientas."""


@dataclass(frozen=True, slots=True)
class TaskQuota:
    """Cuota inmutable asignada a cada tarea delegada en segundo plano."""

    max_wall_time_s: float = 120.0
    max_tokens_budget: int = 16000
    max_steps: int = 10
    max_active_tasks: int = 4

    def __post_init__(self) -> None:
        if self.max_wall_time_s <= 0.0:
            raise ValueError(f"max_wall_time_s debe ser > 0, recibido {self.max_wall_time_s}")
        if self.max_tokens_budget <= 0:
            raise ValueError(f"max_tokens_budget debe ser > 0, recibido {self.max_tokens_budget}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps debe ser > 0, recibido {self.max_steps}")
        if self.max_active_tasks <= 0:
            raise ValueError(f"max_active_tasks debe ser > 0, recibido {self.max_active_tasks}")


@dataclass(slots=True)
class CircuitBreaker:
    """Detector de fallos consecutivos de herramienta (umbral por defecto: 2)."""

    max_consecutive_errors: int = 2
    consecutive_errors: int = 0
    total_errors: int = 0
    last_error: str | None = None
    tripped: bool = False

    def __post_init__(self) -> None:
        if self.max_consecutive_errors < 1:
            raise ValueError(
                f"max_consecutive_errors debe ser >= 1, recibido {self.max_consecutive_errors}"
            )

    @property
    def is_open(self) -> bool:
        """Indica si el circuit breaker se disparó e impide continuar."""
        return self.tripped

    def record_success(self) -> None:
        """Reinicia la racha de errores consecutivos tras un paso exitoso."""
        self.consecutive_errors = 0

    def record_error(self, error_message: str) -> bool:
        """Registra un error de herramienta y devuelve `True` si dispara el breaker."""
        self.consecutive_errors += 1
        self.total_errors += 1
        self.last_error = str(error_message).strip() or "Error desconocido de herramienta"
        if self.consecutive_errors >= self.max_consecutive_errors:
            self.tripped = True
        return self.tripped

    def reset(self) -> None:
        """Restablece por completo el estado del circuit breaker."""
        self.consecutive_errors = 0
        self.total_errors = 0
        self.last_error = None
        self.tripped = False

    def summary_es(self) -> str:
        """Resume en español claro el motivo de apertura del circuit breaker."""
        detail = self.last_error or "error repetido de herramienta"
        return (
            f"Tarea detenida por circuit breaker tras {self.consecutive_errors} "
            f"errores consecutivos de herramienta ({detail})."
        )


@dataclass(slots=True)
class TaskCostTracker:
    """Seguimiento de consumo de pared, pasos, tokens y fallos para una tarea."""

    task_id: str
    quota: TaskQuota
    circuit_breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    started_at_monotonic: float = field(default_factory=time.monotonic)
    tokens_in: int = 0
    tokens_out: int = 0
    steps: int = 0

    @property
    def total_tokens(self) -> int:
        """Total acumulado de tokens de entrada y salida."""
        return self.tokens_in + self.tokens_out

    @property
    def estimated_cost_units(self) -> float:
        """Unidades de costo estimadas normalizadas para auditoría y UI."""
        return round((self.total_tokens / 1000.0) + (self.steps * 0.05), 4)

    def elapsed_s(self) -> float:
        """Tiempo de pared transcurrido desde el inicio de la tarea."""
        return max(0.0, time.monotonic() - self.started_at_monotonic)

    def remaining_wall_time_s(self) -> float:
        """Tiempo de pared restante respecto a `quota.max_wall_time_s`."""
        return max(0.0, self.quota.max_wall_time_s - self.elapsed_s())

    def check_wall_time(self) -> float:
        """Valida que no se haya superado `max_wall_time_s` y retorna el tiempo restante."""
        elapsed = self.elapsed_s()
        if elapsed > self.quota.max_wall_time_s:
            raise TaskWallTimeoutError(
                f"La tarea excedió el tiempo máximo de pared ({self.quota.max_wall_time_s:.1f} s)."
            )
        return self.quota.max_wall_time_s - elapsed

    def record_step(
        self,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
        tool_error: str | None = None,
    ) -> None:
        """Contabiliza un paso, tokens y resultado de herramienta verificando cuotas."""
        self.check_wall_time()

        if self.circuit_breaker.is_open:
            raise CircuitBreakerOpenError(self.circuit_breaker.summary_es())

        self.steps += 1
        if self.steps > self.quota.max_steps:
            raise BudgetExceededError(
                f"La tarea superó el límite de pasos ({self.quota.max_steps})."
            )

        self.tokens_in += max(0, int(tokens_in))
        self.tokens_out += max(0, int(tokens_out))
        if self.total_tokens > self.quota.max_tokens_budget:
            raise BudgetExceededError(
                f"La tarea superó el presupuesto de tokens ({self.total_tokens} > "
                f"{self.quota.max_tokens_budget})."
            )

        if tool_error is not None:
            tripped = self.circuit_breaker.record_error(tool_error)
            if tripped:
                raise CircuitBreakerOpenError(self.circuit_breaker.summary_es())
        else:
            self.circuit_breaker.record_success()


class CostGuard:
    """Guardia global de cuotas activas simultáneas y fábrica de trackers por tarea."""

    def __init__(
        self,
        default_quota: TaskQuota | None = None,
        *,
        max_consecutive_errors: int = 2,
    ) -> None:
        self.default_quota = default_quota or TaskQuota()
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))

    def check_can_enqueue(
        self,
        active_tasks_count: int,
        quota: TaskQuota | None = None,
    ) -> None:
        """Verifica que no se exceda `max_active_tasks` antes de encolar una tarea nueva."""
        resolved = quota or self.default_quota
        if active_tasks_count >= resolved.max_active_tasks:
            raise ActiveTaskLimitError(
                f"Se alcanzó el límite de {resolved.max_active_tasks} tareas activas simultáneas."
            )

    def create_tracker(
        self,
        task_id: str,
        quota: TaskQuota | None = None,
    ) -> TaskCostTracker:
        """Crea un `TaskCostTracker` aislado para la tarea dada."""
        resolved = quota or self.default_quota
        return TaskCostTracker(
            task_id=task_id,
            quota=resolved,
            circuit_breaker=CircuitBreaker(max_consecutive_errors=self.max_consecutive_errors),
        )


__all__ = [
    "ActiveTaskLimitError",
    "BudgetExceededError",
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "CostGuard",
    "TaskCostTracker",
    "TaskQuota",
    "TaskQuotaError",
    "TaskWallTimeoutError",
]
