"""VRAM budgeting: deciding what fits on the GPU and what does not.

The README notes that the three models want about 10 GB and an RTX 4070 Laptop
has 8. That is not a footnote, it is the binding constraint on the whole design,
and "just use a smaller model" is a decision that should be made from arithmetic
rather than by watching an out-of-memory error.

This module does the arithmetic. Give it a device budget and a set of models,
and it produces a :class:`ResidencyPlan` saying what stays on the GPU, what goes
to the CPU, and what gets paged in and out — plus what that costs in latency, so
the trade-off is explicit.

Paging
------
When everything cannot be resident, something has to move. The right thing to
move is whatever is used least often and loads fastest, which in this pipeline
is Whisper: it runs once per turn and its weights are small compared to the LLM.
The LLM must never be paged, because prompt processing after a reload pays the
full prefill cost again.

GPU probing via ``nvidia-smi`` is implemented. The planner is implemented. What
is stubbed is the actual moving of weights, which is backend-specific.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

log = logging.getLogger("thozhan.residency")

MB = 1024 * 1024
GB = 1024 * MB


class Placement(str, Enum):
    """Where a model lives."""

    GPU = "gpu"
    """Resident in VRAM for the whole session."""

    CPU = "cpu"
    """Runs on the CPU. Slower, but frees VRAM entirely."""

    PAGED = "paged"
    """Loaded to VRAM on demand and evicted after use."""

    PARTIAL = "partial"
    """Some layers on the GPU, the rest on the CPU. llama.cpp does this well."""


@dataclass(frozen=True, slots=True)
class ModelFootprint:
    """What one model costs and what it is worth.

    Attributes:
        name: Identifier.
        weights_bytes: Size of the weights in VRAM.
        activation_bytes: Peak working memory during inference — KV cache for
            the LLM, mel buffers and beams for Whisper. Routinely forgotten in
            back-of-envelope budgets, and routinely the reason they are wrong.
        calls_per_turn: How often it runs. Drives paging decisions.
        load_seconds: Cold load time, paid on every page-in.
        cpu_penalty: How much slower this model is on the CPU. XTTS is roughly
            20x and therefore unusable; Whisper is about 4x and survivable.
        pageable: Whether it may be evicted at all.
    """

    name: str
    weights_bytes: int
    activation_bytes: int = 0
    calls_per_turn: float = 1.0
    load_seconds: float = 2.0
    cpu_penalty: float = 4.0
    pageable: bool = True

    @property
    def total_bytes(self) -> int:
        """Peak VRAM needed while this model is resident and running."""
        return self.weights_bytes + self.activation_bytes

    @property
    def gb(self) -> float:
        """Peak requirement in gigabytes."""
        return self.total_bytes / GB

    def paging_cost_per_turn(self) -> float:
        """Seconds per turn added if this model is paged rather than resident."""
        return self.load_seconds * self.calls_per_turn


# Footprints for the default stack. Numbers are from published model sizes plus
# the usual allowances for activations; they have not been measured on the
# target hardware, and measuring them is the first thing to do once the models
# actually load.
LLAMA_31_8B_Q4_K_M = ModelFootprint(
    name="llama-3.1-8b-q4_k_m",
    weights_bytes=int(4.9 * GB),
    activation_bytes=int(1.0 * GB),  # KV cache at 8k context
    calls_per_turn=1.0,
    load_seconds=8.0,
    cpu_penalty=15.0,
    pageable=False,  # paging the LLM means paying prefill twice
)

WHISPER_LARGE_V3 = ModelFootprint(
    name="whisper-large-v3",
    weights_bytes=int(2.0 * GB),
    activation_bytes=int(0.5 * GB),
    calls_per_turn=1.0,
    load_seconds=3.0,
    cpu_penalty=4.0,
)

WHISPER_MEDIUM = ModelFootprint(
    name="whisper-medium",
    weights_bytes=int(1.0 * GB),
    activation_bytes=int(0.3 * GB),
    calls_per_turn=1.0,
    load_seconds=1.8,
    cpu_penalty=4.0,
)

WHISPER_SMALL = ModelFootprint(
    name="whisper-small",
    weights_bytes=int(0.5 * GB),
    activation_bytes=int(0.2 * GB),
    calls_per_turn=1.0,
    load_seconds=1.0,
    cpu_penalty=3.0,
)

XTTS_V2 = ModelFootprint(
    name="xtts-v2",
    weights_bytes=int(1.8 * GB),
    activation_bytes=int(0.4 * GB),
    calls_per_turn=2.5,  # once per sentence, and replies are short
    load_seconds=6.0,
    cpu_penalty=20.0,  # far below real time on CPU; effectively unusable
    pageable=False,  # 6 s load, 2.5 times a turn — paging it is absurd
)

DEFAULT_STACK: tuple[ModelFootprint, ...] = (
    LLAMA_31_8B_Q4_K_M,
    WHISPER_LARGE_V3,
    XTTS_V2,
)


@dataclass(frozen=True, slots=True)
class Assignment:
    """Where one model ended up, and why.

    Attributes:
        model: The model.
        placement: Where it goes.
        gpu_bytes: VRAM it occupies under this placement.
        cost_note: Human-readable consequence.
    """

    model: ModelFootprint
    placement: Placement
    gpu_bytes: int
    cost_note: str


@dataclass(slots=True)
class ResidencyPlan:
    """A complete placement decision for one device.

    Attributes:
        device_bytes: Total VRAM.
        reserve_bytes: Held back for the driver, display, and fragmentation.
        assignments: Where each model goes.
    """

    device_bytes: int
    reserve_bytes: int
    assignments: list[Assignment] = field(default_factory=list)

    @property
    def budget_bytes(self) -> int:
        """VRAM available to models."""
        return max(0, self.device_bytes - self.reserve_bytes)

    @property
    def used_bytes(self) -> int:
        """VRAM the plan consumes."""
        return sum(a.gpu_bytes for a in self.assignments)

    @property
    def free_bytes(self) -> int:
        """Headroom left over."""
        return self.budget_bytes - self.used_bytes

    @property
    def fits(self) -> bool:
        """Whether the plan is within the VRAM budget.

        Note that a plan can fit and still be useless: pushing the LLM to the
        CPU frees plenty of VRAM and makes the assistant unusable. Check
        :attr:`viable` before celebrating.
        """
        return self.free_bytes >= 0

    @property
    def viable(self) -> bool:
        """Whether the plan is actually usable for interactive conversation.

        False when a model with a severe CPU penalty was pushed off the GPU.
        XTTS at 20x and the LLM at 15x are both far below real time on CPU, so a
        plan that relocates either is not a working assistant regardless of how
        much VRAM it saved.
        """
        return self.fits and not any(
            a.placement is Placement.CPU and a.model.cpu_penalty >= 10
            for a in self.assignments
        )

    def added_latency_s(self) -> float:
        """Latency this plan adds per turn versus everything being resident.

        Returns:
            Seconds. Paged models pay their load time; CPU models pay their
            penalty against an assumed 300 ms GPU baseline.
        """
        total = 0.0
        for assignment in self.assignments:
            if assignment.placement is Placement.PAGED:
                total += assignment.model.paging_cost_per_turn()
            elif assignment.placement is Placement.CPU:
                total += 0.3 * (assignment.model.cpu_penalty - 1) * assignment.model.calls_per_turn
        return total

    def summary(self) -> str:
        """Multi-line rendering of the plan and its cost."""
        lines = [
            f"device:    {self.device_bytes / GB:.1f} GB "
            f"(reserve {self.reserve_bytes / GB:.1f} GB, "
            f"budget {self.budget_bytes / GB:.1f} GB)",
        ]
        for assignment in self.assignments:
            lines.append(
                f"  {assignment.model.name:<24} {assignment.placement.value:<8} "
                f"{assignment.gpu_bytes / GB:>5.1f} GB  {assignment.cost_note}"
            )
        lines.append(
            f"total:     {self.used_bytes / GB:.1f} GB used, "
            f"{self.free_bytes / GB:.1f} GB free"
        )
        added = self.added_latency_s()
        if added > 0:
            lines.append(f"cost:      +{added * 1000:.0f}ms per turn versus all-resident")
        if not self.fits:
            lines.append("PLAN DOES NOT FIT — reduce model sizes or context length")
        elif not self.viable:
            lines.append(
                "PLAN FITS BUT IS NOT VIABLE — a model that cannot run on CPU was "
                "pushed there. See suggest_alternatives()."
            )
        return "\n".join(lines)


def plan_residency(
    device_bytes: int,
    models: Iterable[ModelFootprint] = DEFAULT_STACK,
    reserve_bytes: int = int(0.8 * GB),
) -> ResidencyPlan:
    """Decide where each model goes.

    The algorithm is greedy and deliberately simple, because the decision space
    is three models:

    1. Sort by value density — how much latency each byte of VRAM buys.
    2. Make everything resident that fits.
    3. For whatever does not, choose the cheaper of paging and CPU execution,
       respecting ``pageable``.

    Args:
        device_bytes: Total VRAM on the device.
        models: Models to place.
        reserve_bytes: VRAM held back for the driver and display. 800 MB is
            realistic on a laptop running a desktop; a headless box needs less.

    Returns:
        The plan. Check :attr:`ResidencyPlan.fits` — a plan that does not fit is
        still returned, with every model placed, so the summary explains what
        went wrong.
    """
    plan = ResidencyPlan(device_bytes=device_bytes, reserve_bytes=reserve_bytes)

    def density(model: ModelFootprint) -> float:
        """Latency saved per byte by keeping this model on the GPU."""
        saved = 0.3 * (model.cpu_penalty - 1) * model.calls_per_turn
        return saved / model.total_bytes if model.total_bytes else 0.0

    def priority(model: ModelFootprint) -> tuple[int, float]:
        """Placement order: non-pageable models first, then by value density.

        A pageable model can always be evicted later, so handing it VRAM ahead
        of one that has no fallback is backwards — it strands the model that
        cannot move on the CPU while the flexible one sits resident.
        """
        return (0 if not model.pageable else 1, -density(model))

    remaining = plan.budget_bytes

    for model in sorted(models, key=priority):
        if model.total_bytes <= remaining:
            plan.assignments.append(
                Assignment(model, Placement.GPU, model.total_bytes, "resident")
            )
            remaining -= model.total_bytes
            continue

        if not model.pageable:
            # Cannot page it, cannot fit it. CPU is the only option, and for
            # XTTS that means the plan is effectively unusable — say so.
            note = (
                f"{model.cpu_penalty:.0f}x slower on CPU"
                if model.cpu_penalty < 10
                else f"{model.cpu_penalty:.0f}x slower — not viable interactively"
            )
            plan.assignments.append(Assignment(model, Placement.CPU, 0, note))
            continue

        paging_cost = model.paging_cost_per_turn()
        cpu_cost = 0.3 * (model.cpu_penalty - 1) * model.calls_per_turn

        if paging_cost <= cpu_cost and model.total_bytes <= plan.budget_bytes:
            plan.assignments.append(
                Assignment(
                    model,
                    Placement.PAGED,
                    0,
                    f"loaded on demand, +{paging_cost * 1000:.0f}ms/turn",
                )
            )
        else:
            plan.assignments.append(
                Assignment(model, Placement.CPU, 0, f"{model.cpu_penalty:.0f}x slower on CPU")
            )

    return plan


def query_gpu_memory() -> list[tuple[str, int, int]]:
    """Ask nvidia-smi what GPUs are present and how much memory they have.

    Implemented rather than stubbed, because it is a subprocess call and a
    regex, and having the real number beats guessing at the 8-versus-12 GB
    question that decides the whole plan.

    Returns:
        ``(name, total_bytes, free_bytes)`` per GPU. Empty when nvidia-smi is
        missing or fails — treat that as "no CUDA", not as an error.
    """
    binary = shutil.which("nvidia-smi")
    if binary is None:
        log.debug("nvidia-smi not found; assuming no CUDA device")
        return []

    try:
        output = subprocess.run(
            [
                binary,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("nvidia-smi failed: %s", exc)
        return []

    gpus: list[tuple[str, int, int]] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        name, total_mib, free_mib = parts
        try:
            gpus.append((name, int(total_mib) * MB, int(free_mib) * MB))
        except ValueError:
            continue

    return gpus


def has_cuda() -> bool:
    """Whether a usable NVIDIA GPU is present.

    Cheap enough to call at startup — a subprocess, not a torch import.

    Returns:
        True when nvidia-smi reports at least one device.
    """
    return bool(query_gpu_memory())


def plan_for_this_machine(
    models: Iterable[ModelFootprint] = DEFAULT_STACK,
) -> ResidencyPlan | None:
    """Build a plan for the GPU actually installed.

    Args:
        models: Models to place.

    Returns:
        The plan for GPU 0, or None when there is no CUDA device.
    """
    gpus = query_gpu_memory()
    if not gpus:
        return None

    name, total, free = gpus[0]
    log.info("planning for %s: %.1f GB total, %.1f GB free", name, total / GB, free / GB)
    return plan_residency(device_bytes=total, models=models)


def suggest_alternatives(plan: ResidencyPlan) -> list[str]:
    """Concrete ways to make a plan that does not fit, fit.

    Args:
        plan: A plan, typically one where :attr:`ResidencyPlan.fits` is False or
            something landed on the CPU.

    Returns:
        Suggestions in rough order of least-to-most quality loss.
    """
    if plan.fits and all(a.placement is Placement.GPU for a in plan.assignments):
        return []

    shortfall = max(0, -plan.free_bytes)
    out: list[str] = []

    if shortfall:
        out.append(f"short by {shortfall / GB:.1f} GB")

    out.append(
        "drop Whisper large-v3 to medium: saves 1.2 GB, costs accuracy on Tamil "
        "— measure PER before and after, the loss may be larger than the English "
        "benchmarks suggest"
    )
    out.append(
        "halve LLAMA_N_CTX from 8192 to 4096: saves ~500 MB of KV cache, costs "
        "conversation history depth"
    )
    out.append(
        "drop the LLM to Q3_K_M: saves ~900 MB, and Tamil degrades before English "
        "does under quantisation — verify with the eval set, do not assume"
    )
    out.append(
        "run Whisper on CPU: frees 2.5 GB at roughly 4x decode time, which "
        "streaming STT partly hides since decode overlaps with speech"
    )
    return out
