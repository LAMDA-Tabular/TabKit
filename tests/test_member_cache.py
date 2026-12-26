import pickle
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import torch
from tiny_models import small_kumo_architecture

from tabkit import (
    KumoConfig,
    KumoForTabClassification,
    KumoForTabRegression,
    MemberBatchCache,
    MemberBatchContext,
    TabTask,
)
from tabkit.frozen_weights import frozen_checkpoint_head
from tabkit.member_cache import iter_member_batches, iter_member_outputs, record_member_transfers
from tabkit.preprocessing.ensemble import member_ranges


def test_group_query_order_matches_prefill_widths_and_support_fallback():
    from types import SimpleNamespace

    from tabkit.member_cache import context_groups, iter_group_queries

    events = []

    def caches():
        for size in (2, 1):
            events.append(("load", size))
            yield SimpleNamespace(context_shape=(size, 7))

    queries = ("a", "b")
    for members, state, index, batch in iter_group_queries(context_groups(caches()), queries):
        assert len(members) == state.context_shape[0]
        assert queries[index] == batch
        events.append((tuple(members), batch))
    assert events == [
        ("load", 2), ((0, 1), "a"), ((0, 1), "b"),
        ("load", 1), ((2,), "a"), ((2,), "b"),
    ]
    assert list(context_groups(None, support_members=3)) == [(range(3), None)]
    with pytest.raises(TypeError, match="replayable"):
        list(iter_group_queries([], iter(queries)))


@pytest.mark.parametrize("cached", [True, False])
def test_query_slices_reuse_one_group_and_keep_member_order(cached):
    context = MemberBatchContext()
    if cached:
        assert context.fit_groups([2, 7], lambda i: torch.tensor(i), stream_from_cpu=False)
    events = []

    def prepare(member, cache):
        events.append(member)
        assert (cache is None) == (not cached)
        rows = torch.arange(5)[None] + (member if cache is None else cache)

        def decode(batch):
            events.append((batch.start, batch.stop))
            return rows[:, batch]

        return decode

    scores = list(context.predict_groups(
        [2, 7], prepare, rows=5, batch_rows=2, device="cpu", row_axis=1
    ))
    batches = [(0, 2), (2, 4), (4, 5)]
    assert events == [2, *batches, 7, *batches]
    torch.testing.assert_close(torch.cat(scores), torch.arange(5) + torch.tensor([[2], [7]]))


def test_icl_cache_prefers_smaller_payload_and_skips_reprojection_on_ties():
    from tabkit.context import icl_cache_content

    assert icl_cache_content("auto", 8) == "repr"
    assert icl_cache_content("auto", 8, 4) == "kv"
    assert icl_cache_content("auto", 8, 1) == "kv"
    assert icl_cache_content("auto", 8, kv_format="fp8_per_head") == "kv"
    assert icl_cache_content("repr", 8, 1) == "repr"


def test_cpu_replay_of_mixed_precision_gpu_cache():
    cache = MemberBatchCache()
    values = torch.tensor([1.5], dtype=torch.float16)
    labels = torch.tensor([1])
    cache.build([0], lambda _: (values, labels))
    ((_, (restored, ids)),) = iter_member_batches(
        [0], cache=cache, device="cpu", cpu_dtype=torch.float32
    )
    assert restored.dtype == torch.float32 and torch.equal(restored, values.float())
    assert ids is labels and cache.batches[0][0].dtype == torch.float16


def test_member_context_support_cached_and_failed_refit():
    context = MemberBatchContext()
    groups = (0, 1, 2)
    assert list(context.replay_groups(groups, device="cpu")) == [(i, None) for i in groups]
    context.fit_groups(groups, lambda i: torch.tensor(i), stream_from_cpu=True)
    assert context.staging_caches() == (context.cache,)
    assert [int(state) for _, state in context.resident_groups(groups)] == list(groups)

    def fail_after_first(i):
        if i:
            raise RuntimeError("incomplete")
        return torch.tensor(100)

    with pytest.raises(RuntimeError, match="incomplete"):
        context.fit_groups(groups, fail_after_first, stream_from_cpu=True)
    assert not context.fit_groups(
        groups, lambda i: torch.tensor(100) if i == 0 else None, stream_from_cpu=True
    )
    assert [int(state) for _, state in context.replay_groups(groups, device="cpu")] == list(groups)
    assert all(state is None for _, state in context.replay_groups(groups, device="cpu", cached=False))


def test_member_group_boundaries_and_output_order():
    members = [0] * 10 + [1, 0, 0]
    fixed = list(member_ranges(members, 4, group_key=int))
    assert [len(g) for g in fixed] == [4, 4, 2, 1, 2]
    balanced = list(member_ranges(members[:10], 4, balanced=True))
    assert [len(g) for g in balanced] == [4, 3, 3]
    assert list(member_ranges([], None)) == []
    assert list(member_ranges(members, None)) == [range(len(members))]
    cache = MemberBatchCache()
    cache.build(fixed, lambda group: tuple(members[i] for i in group))
    outputs = iter_member_outputs(
        fixed, lambda g, state: state, cache=cache, device="cpu"
    )
    assert list(outputs) == list(enumerate(members))
    groups = [slice(1, 5, 2), (6, 0)]
    outputs = iter_member_outputs(groups, lambda group, state: ("a", "b"), device="cpu")
    assert list(outputs) == [(1, "a"), (3, "b"), (6, "a"), (0, "b")]
    with pytest.raises(ValueError):
        list(iter_member_outputs(fixed, lambda g, state: [], device="cpu"))


def test_member_replay_is_lazy_and_checks_group_count():
    groups = iter(range(3))
    direct = iter_member_batches(groups, device="cpu")
    assert next(direct) == (0, None)
    assert next(groups) == 1

    cache = MemberBatchCache()
    cache.build(["first", "second"], str)
    for mismatched in ([4], [4, 7, 9]):
        with pytest.raises(ValueError):
            list(iter_member_batches(mismatched, cache=cache, device="cpu"))


@pytest.mark.parametrize(
    "task,classes", [("classification", 3), ("classification", 12), ("regression", 0)]
)
@pytest.mark.parametrize("limit", [200_000, 13])
def test_grouped_predictions_and_cache_roundtrip(task, classes, limit):
    config = KumoConfig(
        task=task, num_estimators=5, seed=13, max_context=limit, **small_kumo_architecture()
    )
    head_cls = KumoForTabClassification if classes else KumoForTabRegression
    head = head_cls(config).eval()
    rng = np.random.default_rng(33)
    x = rng.normal(size=(18, 4))
    y = np.arange(len(x)) % classes if classes else rng.normal(size=len(x))
    table = TabTask(x, y, x[:3])
    ref = head.predict(table)
    head.config = replace(config, member_batch_size=2)
    grouped = head.predict(table)
    with head.prepare_context(x, y, stream_from_cpu=True) as context:
        groups = {
            t.members
            for t in context.cache_info().tensors
            if t.component == "row_representation"
        }
        assert groups == {(0, 1), (2, 3), (4,)}
        with pickle.loads(pickle.dumps(context)) as restored:
            restored._state.cache_traversal = "member_first"
            with record_member_transfers() as transfers:
                replay = restored.predict(table.x_query, query_batch_size=1)
            assert transfers.reads == len(groups)
        predictions = (grouped, context.predict(table.x_query), replay)
    for prediction in predictions:
        if classes:
            np.testing.assert_array_equal(prediction.classes, ref.classes)
            np.testing.assert_allclose(
                prediction.probabilities, ref.probabilities, atol=2e-5
            )
        else:
            np.testing.assert_allclose(prediction.mean, ref.mean, atol=2e-5)
            np.testing.assert_allclose(prediction.quantiles, ref.quantiles, atol=2e-5)


def test_frozen_head_reuses_storage_and_keeps_the_fold_private(tmp_path):
    calls = []

    class Factory:
        @staticmethod
        def from_native_checkpoint(name, path, device, **options):
            calls.append(name)
            config = KumoConfig(**small_kumo_architecture(**options))
            model = KumoForTabClassification(config).to(device)
            model.register_buffer("counter", torch.zeros(1, device=device))
            return model

    path = tmp_path / "checkpoint"
    path.touch()

    def load(seed, backend="native"):
        return frozen_checkpoint_head(
            Factory,
            "small",
            path,
            device="cpu",
            num_estimators=3,
            seed=seed,
            attention_backend=backend,
        )

    a, b = load(1), load(2)
    p, q = next(a.parameters()), next(b.parameters())
    assert a.config.seed == 1 and b.config.seed == 2
    assert not p.requires_grad and p is not q and p.data_ptr() == q.data_ptr()
    a.counter.add_(1)
    assert b.counter.item() == 0
    a.double()
    assert next(b.parameters()).dtype == torch.float32
    assert next(load(3).parameters()).data_ptr() == q.data_ptr()
    assert len(calls) == 1
    path.write_bytes(b"replaced")
    assert next(load(1).parameters()).data_ptr() != q.data_ptr()
    assert len(calls) == 2
    alternative = load(2, backend="chunked_sdpa")
    assert alternative.network.icl_block.layers[0].attn.sdpa.backend == "chunked_sdpa"
    assert b.network.icl_block.layers[0].attn.sdpa.backend == "sdpa"
    assert len(calls) == 3
    mapped = {"icl": "sdpa", "row_embedding": "chunked_sdpa"}
    a = load(3, backend=mapped)
    b = load(4, backend=dict(reversed(mapped.items())))
    assert next(a.parameters()).data_ptr() == next(b.parameters()).data_ptr()
    assert a.network.row_embedding.row_blocks[0].attn.sdpa.backend == "chunked_sdpa"
    assert len(calls) == 4


def test_validation_network_is_exclusive_and_keeps_backend_and_device_separate():
    from tabkit.frozen_weights import validation_network

    source = torch.nn.Linear(4, 2).eval().requires_grad_(False)
    first, second = torch.nn.Module(), torch.nn.Module()
    a = validation_network(source, first, ("auto", "torch"))
    b = validation_network(source, second, ("auto", "torch"))
    assert a is not b and b is not source
    assert a.weight is not source.weight and a.weight.data_ptr() == source.weight.data_ptr()
    del second
    third = torch.nn.Module()
    assert validation_network(source, third, ("auto", "torch")) is b
    del third
    fourth = torch.nn.Module()
    c = validation_network(source, fourth, ("torch", "torch"))
    assert c is not b
    c.double()
    del fourth
    d = validation_network(source, torch.nn.Module(), ("torch", "torch"))
    assert source.weight.dtype == d.weight.dtype == torch.float32 and d is not c


def test_frozen_head_keeps_private_aliases_to_a_borrowed_parameter(tmp_path):
    class Factory:
        @staticmethod
        def from_native_checkpoint(name, path, device):
            model = torch.nn.Module()
            model.config = KumoConfig()
            model.network = torch.nn.Linear(4, 2)
            model.aliases = [model.network.weight, model.network.weight]
            return model.eval()

    path = tmp_path / "checkpoint"
    path.touch()
    kwargs = dict(device="cpu", seed=0, num_estimators=1, readonly_modules=("network",))
    first, second = [frozen_checkpoint_head(Factory, "test", path, **kwargs) for _ in range(2)]
    assert first.network is second.network and first.aliases is not second.aliases
    assert first.aliases[0] is first.aliases[1] and first.aliases[0] is not second.aliases[0]
    assert first.aliases[0] is not first.network.weight
    assert first.aliases[0].data_ptr() == first.network.weight.data_ptr()


def test_host_storage_is_per_tensor_and_preserves_strided_values():
    cache = MemberBatchCache(stream_from_cpu=True)
    base = torch.arange(24).reshape(4, 6)
    cache.append({"kv": (base.T, base[::2, ::2]), "empty": base[:0], "label": "first"})
    assert cache.staging_buffer_bytes == cache.largest_staging_bytes == 384
    cache.append(torch.ones(2))
    for store in (cache, pickle.loads(pickle.dumps(cache))):
        # The 192-byte and 48-byte tensors begin at 0 and 256. The empty
        # tensor begins at the next aligned offset, as it does on the GPU.
        assert store.largest_staging_bytes == 384
        assert store.staging_buffer_bytes == 768
        group = next(store.resident_batches())
        k, v = group["kv"]
        assert k.untyped_storage().data_ptr() != v.untyped_storage().data_ptr()
        for value, expected in ((k, base.T), (v, base[::2, ::2])):
            torch.testing.assert_close(value, expected)
            assert value.untyped_storage().nbytes() == value.nbytes
        assert group["empty"].shape == (0, 6) and group["label"] == "first"


def test_member_buffer_pickle_preserves_tensor_bits_and_other_leaves():
    from tabkit.member_cache import dump_with_member_buffers

    cache = MemberBatchCache(stream_from_cpu=True)
    values = (
        torch.tensor([0x8000, 0x7FC1], dtype=torch.uint16).view(torch.bfloat16),
        torch.empty(0, 4),
        torch.tensor(3),
        np.arange(3),
    )
    cache.append(values)
    stream = BytesIO()
    dump_with_member_buffers(cache, stream)
    stream.seek(0)
    got = next(pickle.load(stream).resident_batches())
    assert torch.equal(got[0].view(torch.uint16), values[0].view(torch.uint16))
    for i in (1, 2):
        torch.testing.assert_close(got[i], values[i])
    np.testing.assert_array_equal(got[3], values[3])


@pytest.mark.parametrize("version, option", [
    ("2.13.0+cu130", "pinned_max_cached_size_mb"),
    ("2.14.1+cu130", "pinned_max_round_threshold_mb"),
])
def test_pinned_allocator_keeps_explicit_settings_and_handles_older_builds(monkeypatch, version, option):
    from tabkit import _pinned_memory as pin

    settings = ["max_split_size_mb:256"]
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch, "__version__", torch.torch_version.TorchVersion(version))
    monkeypatch.setattr(torch._C, "_accelerator_getAllocatorSettings", lambda: settings[-1], raising=False)
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", settings.append, raising=False)
    pin._configure_pinned_allocator()
    pin._configure_pinned_allocator()
    assert settings == ["max_split_size_mb:256", f"max_split_size_mb:256,{option}:1"]
    for explicit in ("pinned_max_round_threshold_mb:64", "pinned_max_cached_size_mb:32"):
        settings.append(explicit)
        pin._configure_pinned_allocator()
        assert settings[-1] == explicit

    def reject_unknown_option(value):
        settings.append(value)
        if option in value:
            raise ValueError(f"Unrecognized key '{option}'")

    settings.append(settings[0])
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", reject_unknown_option)
    pin._configure_pinned_allocator()
    assert settings[-2:] == [settings[1], settings[0]]
    monkeypatch.delattr(torch._C, "_accelerator_getAllocatorSettings")
    pin._configure_pinned_allocator()
    assert settings[-1] == settings[0]


def test_pinning_budget_counts_pool_and_outstanding_reservations(monkeypatch):
    from types import SimpleNamespace

    from tabkit import _cgroup_memory as memory
    from tabkit import _pinned_memory as pin

    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: SimpleNamespace(total=2000, available=1200))
    monkeypatch.setattr(memory, "_cgroup_memory_headroom", lambda **kw: 400)
    monkeypatch.setattr(pin, "_configure_pinned_allocator", lambda: None)
    monkeypatch.setattr(
        torch.cuda.memory, "host_memory_stats", lambda: {"allocated_bytes.current": 60},
        raising=False,
    )
    # A 100-byte budget leaves 40 bytes after the pool, including idle blocks.
    assert pin.try_pin(21, object) is None
    with pin.reserve_pinned_memory(20) as allowed:
        assert allowed and pin.try_pin(1, object) is None

    def invalid_copy():
        raise RuntimeError("invalid argument")

    with pytest.raises(RuntimeError, match="invalid argument"):
        pin.try_pin(20, invalid_copy)
    assert pin.try_pin(20, object) is not None
    monkeypatch.setattr(memory, "_cgroup_memory_headroom", lambda **kw: 0)
    assert pin.try_pin(1, object) is None


def test_reload_rechecks_pinned_budget_once_after_completed_copies(monkeypatch):
    from tabkit import _pinned_memory as pin

    pool = {"allocated_bytes.current": 80}
    released = []

    def release():
        released.append(pool["allocated_bytes.current"])
        pool["allocated_bytes.current"] = 20  # still in use

    monkeypatch.setattr(pin, "_pin_budget", lambda: 100)
    monkeypatch.setattr(pin, "_configure_pinned_allocator", lambda: None)
    monkeypatch.setattr(torch.cuda.memory, "host_memory_stats", lambda: pool, raising=False)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", release, raising=False)
    assert pin.try_pin(40, object) is None and not released
    with pin.reserve_pinned_memory(40, reclaim_on_pressure=True) as allowed:
        assert allowed and released == [80]
        assert pin.try_pin(1, object) is None
    with pin.reserve_pinned_memory(40, reclaim_on_pressure=True) as allowed:
        assert allowed and released == [80]
    with pin.reserve_pinned_memory(41, reclaim_on_pressure=True) as allowed:
        assert not allowed and released == [80, 20]


@pytest.mark.parametrize("retry_budget", [0, 64])
def test_pin_retry_rechecks_budget_and_preserves_successes(monkeypatch, retry_budget):
    from tabkit import _pinned_memory as pin

    # Simulate a transient allocation failure without requiring a CUDA device.
    sources = [torch.arange(n, dtype=torch.float32) for n in (4, 8, 12)]
    allocations = []
    empty = torch.empty

    def allocate(shape, **kwargs):
        assert kwargs.pop("pin_memory")
        allocations.append(shape.numel())
        if len(allocations) == 2:
            raise torch.OutOfMemoryError
        return empty(shape, **kwargs)

    monkeypatch.setattr(pin, "_configure_pinned_allocator", lambda: None)
    monkeypatch.setattr(pin, "_host_pool_bytes", lambda: 0)
    monkeypatch.setattr(pin, "_pin_budget", lambda: 192 if not allocations else retry_budget)
    monkeypatch.setattr(pin, "_release_idle_blocks", lambda: None)
    monkeypatch.setattr(torch, "empty", allocate)
    copies = pin.try_pinned_copies(sources)
    assert allocations == [4, 8, 12] + ([8] if retry_budget else [])
    assert [a is b for a, b in zip(sources, copies)] == [False, not retry_budget, False]
    assert all(torch.equal(a, b) for a, b in zip(sources, copies))
    assert pin._pending_payload == 0


def test_partial_host_copy_failure_does_not_append_or_retry(monkeypatch):
    import weakref

    copy = torch.ops.aten._to_copy.default
    calls = []
    first = None

    def fail_second(tensor, **kwargs):
        nonlocal first
        calls.append(tensor.numel())
        if len(calls) == 2:
            raise RuntimeError("host allocation failed")
        out = copy(tensor, **kwargs)
        first = weakref.ref(out)
        return out

    cache = MemberBatchCache(stream_from_cpu=True)
    monkeypatch.setattr(torch.ops.aten._to_copy, "default", fail_second)
    with pytest.raises(RuntimeError, match="host allocation failed"):
        cache.append((torch.zeros(7), torch.zeros(13)))
    assert calls == [7, 13] and not cache.batches
    assert first() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transfer and stream lifetime")
@pytest.mark.parametrize("pin", [True, False])
def test_cuda_member_placement_and_slot_reuse_on_fit_and_reload(monkeypatch, pin):
    if not pin:
        monkeypatch.setattr("tabkit._pinned_memory._pin_budget", lambda: 0)
    cache = MemberBatchCache(stream_from_cpu=True)
    source = torch.arange(97 * 127, dtype=torch.int32, device="cuda").reshape(97, 127)
    for i in range(5):
        cache.append({"k": (source + i).T, "v": source[:, ::3], "empty": source[:0], "id": i})
    for store in (cache, pickle.loads(pickle.dumps(cache))):
        it = store.iter_on("cuda")
        first = next(it)["k"].clone()
        it.close()
        pointers, sums = set(), []
        with record_member_transfers() as transfers:
            for i, group in enumerate(store.iter_on("cuda")):
                assert group["id"] == i and group["empty"].shape == (0, 127)
                pointers.add(group["k"].untyped_storage().data_ptr())
                # Defer host synchronization until both staging slots have been reused.
                sums.append((group["k"] - i - source.T).abs().sum())
                sums.append((group["v"] - source[:, ::3]).abs().sum())
        assert len(pointers) == 2 and not torch.stack(sums).any()
        torch.testing.assert_close(first, source.T)
        assert transfers.groups == 5
        assert transfers.nbytes == 5 * (source.nbytes + source[:, ::3].nbytes)
        assert transfers.pinned_bytes == (transfers.nbytes if pin else 0)
        for group in store.resident_batches():
            k, v = group["k"], group["v"]
            assert k.is_pinned() == v.is_pinned() == pin
            assert k.untyped_storage().data_ptr() != v.untyped_storage().data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host pinning")
@pytest.mark.parametrize("error", [
    torch.OutOfMemoryError("pinned host allocation"),
    RuntimeError("CUDA error: invalid argument\nSearch for cudaErrorInvalidValue"),
])
def test_partial_pin_failure_retries_only_the_missing_tensor(monkeypatch, error):
    from tabkit import _pinned_memory as pin

    source = torch.arange(32, device="cuda")
    empty = torch.empty
    copy = torch.Tensor.copy_
    attempts, releases = [], []

    def fail_middle(shape, **kwargs):
        if kwargs.get("pin_memory"):
            attempts.append(shape.numel())
            if shape.numel() == 16:
                raise type(error)(*error.args)
        return empty(shape, **kwargs)

    def check_transfer(dst, src, **kwargs):
        if dst.is_cuda and src.is_cpu:
            assert kwargs["non_blocking"] == src.is_pinned()
        return copy(dst, src, **kwargs)

    cache = MemberBatchCache(stream_from_cpu=True)
    monkeypatch.setattr(pin, "_release_idle_blocks", lambda: releases.append(1))
    monkeypatch.setattr(torch, "empty", fail_middle)
    monkeypatch.setattr(torch.Tensor, "copy_", check_transfer)
    inputs = (source, source[::2], source[:7])
    cache.append(inputs)
    assert attempts == [32, 16, 7, 16]
    for store in (cache, pickle.loads(pickle.dumps(cache))):
        with record_member_transfers() as transfers:
            for _ in range(2):
                for batch in store.iter_on("cuda"):
                    torch.testing.assert_close(batch, inputs)
        assert [t.is_pinned() for t in next(store.resident_batches())] == [True, False, True]
        assert transfers.pinned_bytes == 2 * (source.nbytes + inputs[2].nbytes)
        assert transfers.nbytes == transfers.pinned_bytes + 2 * inputs[1].nbytes
    assert attempts == [32, 16, 7, 16] * 2 and len(releases) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host pinning")
def test_cuda_copy_failure_is_not_a_pinning_failure(monkeypatch):
    cache = MemberBatchCache(stream_from_cpu=True)
    source = torch.arange(8, device="cuda")
    copy = torch.Tensor.copy_

    def fail_copy(dst, src, **kwargs):
        if dst.is_pinned() and src.is_cuda:
            raise RuntimeError("CUDA error: invalid argument")
        return copy(dst, src, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_copy)
    with pytest.raises(RuntimeError, match="CUDA error: invalid argument"):
        cache.append((source,))
    assert not cache.batches


def test_kumo_fp8_per_head_cache_survives_host_serialization():
    from tabkit.member_cache import dump_with_member_buffers
    from tabkit.nn.kv_cache import FP8PerHeadTensor

    cfg = KumoConfig(size="medium", kv_cache_format="fp8_per_head", **small_kumo_architecture(num_icl_layers=2))
    model = KumoForTabClassification(cfg).eval()
    x = np.random.default_rng(317).normal(size=(16, 3))
    with model.prepare_context(x, np.arange(16) % 3, stream_from_cpu=True) as context:
        (state,) = context._state.cache.resident_batches()
        k, v = state["row_attention", 0]
        assert isinstance(k, FP8PerHeadTensor)
        assert k.scale.shape[-3:] == v.scale.shape[-3:] == (1, 2, 1)
        assert k.data.dtype == torch.float8_e4m3fn and k.scale.dtype == torch.float32
        assert isinstance(state["column_attention", 0][0], torch.Tensor)
        stream = BytesIO()
        dump_with_member_buffers(context, stream)
        restored = pickle.loads(stream.getvalue())
        np.testing.assert_array_equal(
            restored.predict(x[:5]).probabilities, context.predict(x[:5]).probabilities
        )


def test_query_windows_keep_complete_batches_and_bound_host_spill(monkeypatch):
    from tabkit.batching import query_windows

    def plan(**options):
        return list(query_windows(11, 3, max_bytes=64, **options))

    windows = plan(bytes_per_row=10)
    assert [w.span for w in windows] == [slice(0, 6), slice(6, 11)]
    expected = [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 11)]
    assert [batch for window in windows for batch in window] == expected
    assert [w.span for w in plan(bytes_per_row=100)] == expected
    assert [w.span for w in plan(bytes_per_row=0, member_first=False)] == expected
    assert list(plan(bytes_per_row=0)[0]) == expected
    # With spare RAM, let all four batches share the same cache traversal.
    monkeypatch.setattr("tabkit.batching.host_query_budget", lambda: 120)
    assert list(query_windows(11, 3, bytes_per_row=10)) == plan(bytes_per_row=0)
    assert len(plan(bytes_per_row=10)) == 2

    # Device windows must also fit the available workspace and per-op ceiling.
    monkeypatch.setattr("tabkit.batching.workspace_budget", lambda device, cap: 160)
    monkeypatch.setattr("tabkit.batching.chunk_memory_limit", lambda device: 100)
    assert list(query_windows(11, 3, bytes_per_row=10, device="cuda")) == windows
    monkeypatch.setattr("tabkit.batching.chunk_memory_limit", lambda device: 10)
    assert [w.span for w in query_windows(11, 3, bytes_per_row=10, device="cuda")] == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA staging")
@pytest.mark.parametrize("groups, transfers", [(1, 1), (2, 2), (3, 9)])
def test_window_prefetch_reuses_slots_only_within_one_request(groups, transfers):
    from tabkit.member_cache import prefetch_first_group

    context = MemberBatchContext()
    context.cache = MemberBatchCache.from_host_views([torch.tensor([i]) for i in range(groups)])
    device = torch.device("cuda")
    with pytest.raises(RuntimeError, match="failed transform"), prefetch_first_group([context.cache], device):
        raise RuntimeError("failed transform")
    for _ in range(2):
        with record_member_transfers() as totals, context.replay_windows(
            9, 2, bytes_per_row=16, max_bytes=64, member_first=True
        ) as windows:
            for i, window in enumerate(windows):
                assert len(window) == (2, 2, 1)[i]
                with prefetch_first_group([context.cache], device):
                    if i == 0:
                        assert totals.groups == 1 and totals.reads == 0
                    assert [g.item() for g in context.cache.iter_on(device)] == list(range(groups))
        assert totals.groups == transfers and totals.reads == groups * 3


def test_support_projection_budget_and_staging_slot_reuse():
    from tabkit._projection import next_projection_group, project_once, projection_window

    rows = torch.ones(2, 3)
    layer = object()
    calls = 0

    def project(x):
        nonlocal calls
        calls += 1
        return (x + 1).chunk(2)

    with projection_window(budget=rows.nbytes), torch.no_grad():
        first = project_once(layer, rows, project)
        assert project_once(layer, rows[:], project) is first
        assert calls == 1  # both views share one allocation
        next_projection_group()
        rows.zero_()  # reuse the same transfer slot for the next member
        assert project_once(layer, rows, project)[0].eq(1).all()
        assert calls == 2
        with projection_window(budget=rows.nbytes - 1):
            project_once(layer, rows, project)
            project_once(layer, rows, project)
            assert calls == 4
        with torch.enable_grad():
            assert project_once(layer, rows.requires_grad_(), project)[0].requires_grad
    with torch.no_grad():
        project_once(layer, rows, project)
    assert calls == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA layer prefetch and replay")
def test_layer_prefetch_oom_before_first_yield_replays_in_order(monkeypatch):
    from tabkit.member_cache import stage_layers

    source = torch.arange(12).reshape(3, 4).unbind()
    allocate = torch.empty
    attempts = 0

    def fail_second_slot(*args, **kwargs):
        nonlocal attempts
        if kwargs.get("dtype") == torch.uint8:
            attempts += 1
            if attempts == 2:
                raise torch.cuda.OutOfMemoryError
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_second_slot)
    with record_member_transfers() as totals:
        outputs = [layer.clone() for layer in stage_layers(source, "cuda")]
    torch.testing.assert_close(torch.stack(outputs).cpu(), torch.stack(source))
    # Count the abandoned first prefetch as well as the three single-layer copies.
    assert attempts == 2 and totals.groups == 0 and totals.nbytes == 4 * source[0].nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA layer prefetch and replay")
@pytest.mark.parametrize("pin", [True, False])
def test_layer_prefetch_reuses_two_slots_and_counts_member_payload(monkeypatch, pin):
    from tabkit.member_cache import prefetch_first_group, stage_layers

    if not pin:
        monkeypatch.setattr("tabkit._pinned_memory._pin_budget", lambda: 0)
    cache = MemberBatchCache(stream_from_cpu=True)
    source = torch.arange(97 * 127, dtype=torch.float32, device="cuda").reshape(97, 127)
    for group in range(3):
        cache.append({"layers": [source + 10 * group + i for i in range(5)], "base": source + group},
                     layer_key="layers")
    assert cache.staging_buffer_bytes == 4 * source.nbytes
    for store in (cache, pickle.loads(pickle.dumps(cache))):
        for _ in range(2):
            checks = []
            with record_member_transfers() as transfers, prefetch_first_group([store], source.device):
                for g, batch in enumerate(store.iter_on(source.device)):
                    assert batch["base"].is_cuda
                    assert all(t.is_cpu and t.is_pinned() == pin for t in batch["layers"])
                    checks.append((batch["base"] - source - g).abs().max())
                    slots = set()
                    for i, layer in enumerate(stage_layers(batch["layers"], source.device)):
                        slots.add(layer.data_ptr())
                        checks.append((layer - source - 10 * g - i).abs().max())
                    assert len(slots) == 2
            assert transfers.groups == transfers.reads == 3
            assert transfers.nbytes == store.transfer_bytes == 18 * source.nbytes
            assert transfers.pinned_bytes == (transfers.nbytes if pin else 0)
            assert not torch.stack(checks).any()
