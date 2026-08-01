"""VRAM budgeting.

The arithmetic here decides whether the project runs on the target hardware at
all, so the tests pin the specific conclusion the README claims: the default
stack does not fit in 8 GB, and does fit in 12.
"""

from __future__ import annotations

import pytest

from thozhan.residency import (
    GB,
    DEFAULT_STACK,
    Assignment,
    LLAMA_31_8B_Q4_K_M,
    WHISPER_LARGE_V3,
    WHISPER_MEDIUM,
    XTTS_V2,
    ModelFootprint,
    Placement,
    ResidencyPlan,
    has_cuda,
    plan_for_this_machine,
    plan_residency,
    query_gpu_memory,
    suggest_alternatives,
)


class TestModelFootprint:
    def test_total_includes_activations(self) -> None:
        # Activation memory is routinely forgotten in back-of-envelope budgets,
        # and is routinely the reason they are wrong.
        model = ModelFootprint("m", weights_bytes=GB, activation_bytes=GB // 2)
        assert model.total_bytes == GB + GB // 2

    def test_gb_property(self) -> None:
        assert ModelFootprint("m", weights_bytes=2 * GB).gb == pytest.approx(2.0)

    def test_paging_cost_scales_with_call_frequency(self) -> None:
        model = ModelFootprint("m", weights_bytes=GB, load_seconds=2.0, calls_per_turn=2.5)
        assert model.paging_cost_per_turn() == pytest.approx(5.0)


class TestPlanning:
    def test_everything_fits_on_a_large_card(self) -> None:
        plan = plan_residency(device_bytes=24 * GB)
        assert plan.fits
        assert all(a.placement is Placement.GPU for a in plan.assignments)
        assert plan.added_latency_s() == 0.0

    def test_twelve_gb_fits_the_default_stack(self) -> None:
        # The README's claim that some 4070 Laptop configurations are fine.
        plan = plan_residency(device_bytes=12 * GB)
        assert plan.fits

    def test_eight_gb_does_not_fit_everything(self) -> None:
        # The binding constraint on the whole design.
        plan = plan_residency(device_bytes=8 * GB)
        assert any(a.placement is not Placement.GPU for a in plan.assignments)

    def test_fitting_is_not_the_same_as_viable(self) -> None:
        # Pushing the LLM to CPU frees plenty of VRAM and makes the assistant
        # unusable. A plan can fit and still be worthless.
        plan = plan_residency(device_bytes=8 * GB)
        assert plan.fits
        assert not plan.viable
        assert "NOT VIABLE" in plan.summary()

    def test_a_large_card_is_viable(self) -> None:
        assert plan_residency(device_bytes=24 * GB).viable

    def test_llm_is_never_paged(self) -> None:
        # Paging the LLM means paying prompt prefill twice.
        plan = plan_residency(device_bytes=6 * GB)
        llm = next(a for a in plan.assignments if a.model.name == LLAMA_31_8B_Q4_K_M.name)
        assert llm.placement is not Placement.PAGED

    def test_xtts_is_never_paged(self) -> None:
        # A 6 s load, 2.5 times a turn, is absurd.
        plan = plan_residency(device_bytes=6 * GB)
        xtts = next(a for a in plan.assignments if a.model.name == XTTS_V2.name)
        assert xtts.placement is not Placement.PAGED

    def test_whisper_is_the_one_that_moves(self) -> None:
        # At 9 GB exactly one model has to give. Whisper is the right victim:
        # least frequently used, fastest to load, smallest CPU penalty.
        plan = plan_residency(device_bytes=9 * GB)
        placements = {a.model.name: a.placement for a in plan.assignments}
        assert placements[LLAMA_31_8B_Q4_K_M.name] is Placement.GPU
        assert placements[XTTS_V2.name] is Placement.GPU
        assert placements[WHISPER_LARGE_V3.name] is not Placement.GPU

    def test_smaller_whisper_helps(self) -> None:
        # 10.5 GB fits medium but not large-v3.
        device = int(10.5 * GB)
        large = plan_residency(device_bytes=device)
        medium = plan_residency(
            device_bytes=device, models=(LLAMA_31_8B_Q4_K_M, WHISPER_MEDIUM, XTTS_V2)
        )
        assert all(a.placement is Placement.GPU for a in medium.assignments)
        assert not all(a.placement is Placement.GPU for a in large.assignments)

    def test_every_model_is_placed_even_when_it_does_not_fit(self) -> None:
        plan = plan_residency(device_bytes=2 * GB)
        assert len(plan.assignments) == len(DEFAULT_STACK)

    def test_reserve_is_deducted(self) -> None:
        plan = plan_residency(device_bytes=10 * GB, reserve_bytes=2 * GB)
        assert plan.budget_bytes == 8 * GB

    def test_added_latency_is_reported(self) -> None:
        plan = plan_residency(device_bytes=8 * GB)
        assert plan.added_latency_s() > 0

    def test_summary_mentions_every_model(self) -> None:
        summary = plan_residency(device_bytes=12 * GB).summary()
        for model in DEFAULT_STACK:
            assert model.name in summary

    def test_summary_flags_an_impossible_plan(self) -> None:
        plan = ResidencyPlan(device_bytes=GB, reserve_bytes=0)
        plan.assignments.append(
            Assignment(WHISPER_LARGE_V3, Placement.GPU, 4 * GB, "resident")
        )
        assert not plan.fits
        assert "DOES NOT FIT" in plan.summary()


class TestSuggestions:
    def test_a_fitting_plan_needs_no_suggestions(self) -> None:
        assert suggest_alternatives(plan_residency(device_bytes=24 * GB)) == []

    def test_a_tight_plan_gets_concrete_advice(self) -> None:
        suggestions = suggest_alternatives(plan_residency(device_bytes=8 * GB))
        assert suggestions
        assert any("medium" in s for s in suggestions)
        assert any("N_CTX" in s for s in suggestions)


class TestGpuProbe:
    def test_query_returns_a_list(self) -> None:
        # Runs on machines with and without nvidia-smi; absence is not an error.
        gpus = query_gpu_memory()
        assert isinstance(gpus, list)
        for name, total, free in gpus:
            assert isinstance(name, str)
            assert total > 0
            assert 0 <= free <= total

    def test_has_cuda_matches_the_probe(self) -> None:
        assert has_cuda() == bool(query_gpu_memory())

    def test_plan_for_this_machine_returns_none_without_a_gpu(self) -> None:
        plan = plan_for_this_machine()
        if not has_cuda():
            assert plan is None
        else:
            assert plan is not None and plan.device_bytes > 0
