import gc
import io
import pickle
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_kumo_architecture

from tabkit import AutoModelForTabClassification, KumoConfig


def test_fitted_members_from_before_shared_feature_processing():
    from tabkit.models.kumo.recipe import Member as KumoMember
    from tabkit.models.seldon.recipe import Member as SeldonMember
    from tabkit.models.tabfm.processing_tabfm import Member as TabFMMember

    # Recreate the small fitted objects without bundling a pickle or a checkpoint.
    kumo = KumoMember(0, "identity")
    seldon = SeldonMember(0, 0)
    tabfm = TabFMMember(0, "identity")
    mask = torch.tensor([False, True])
    for member in (seldon, tabfm):
        member.register_buffer("mask", mask)
    for member in (kumo, seldon):
        member.categorical = torch.nn.Identity()
        member.register_buffer("order", torch.tensor([1, 0]))
        member.register_buffer("sign", torch.tensor([-1.0]))
    kumo.numeric = seldon.numerical = torch.nn.Identity()
    seldon.permutations = []
    seldon.register_buffer("num_index", torch.tensor([0]))
    seldon.register_buffer("cat_index", torch.tensor([0]))
    kumo, seldon, tabfm = pickle.loads(pickle.dumps((kumo, seldon, tabfm)))
    for member in (seldon, tabfm):
        torch.testing.assert_close(member.categorical_mask, mask)
    for member in (kumo, seldon):
        values = member.features(torch.tensor([[3.0]]), torch.tensor([[2.0]]))
        torch.testing.assert_close(values, torch.tensor([[2.0, -3.0]]))


def test_tabpfn_execution_weights_roundtrip_as_independently_movable_aliases():
    from tabkit.member_cache import dump_with_member_buffers
    from tabkit.models._tabpfn_shared.official import OfficialContext

    source = torch.nn.Linear(4, 4).requires_grad_(False)
    private = torch.nn.Linear(4, 4).requires_grad_(False)
    private.weight = torch.nn.Parameter(source.weight.detach(), requires_grad=False)
    private.bias.fill_(3)
    state = OfficialContext()
    state.estimator = SimpleNamespace(models_=[private])
    owner = SimpleNamespace(network=source)
    refs = state.checkpoint_execution_reductions(owner)
    assert set(refs) == {id(private.weight)}
    stream = io.BytesIO()
    dump_with_member_buffers((owner, state), stream, refs)
    owner, state = pickle.loads(stream.getvalue())
    private = state.estimator.models_[0]
    assert private.weight is not owner.network.weight and private.weight.is_set_to(owner.network.weight)
    torch.testing.assert_close(private.bias, torch.full_like(private.bias, 3))
    assert set(state.checkpoint_execution_reductions(owner)) == {id(private.weight)}
    private.double()
    assert owner.network.weight.dtype == torch.float32
    assert state.checkpoint_execution_reductions(owner) == {}


def test_fitted_context_roundtrip_and_invalidation():
    head = AutoModelForTabClassification.from_config(
        KumoConfig(**small_kumo_architecture())
    ).eval()
    x = pd.DataFrame({"n": range(12)})
    ctx = head.prepare_context(x, np.arange(12) % 3)
    expected = ctx.predict(x[:2]).probabilities
    ctx.offload()
    ctx.move_with_owner("cpu")
    restored_head, restored_ctx = pickle.loads(pickle.dumps((head, ctx)))
    assert restored_ctx.cache_info().status == "offloaded"
    np.testing.assert_allclose(restored_ctx.predict(x[:2]).probabilities, expected)
    restored_head.invalidate_contexts()
    with pytest.raises(RuntimeError, match="Model changed"):
        pickle.dumps(restored_ctx)

    # A weight update also invalidates an offloaded context before its next transfer.
    with torch.no_grad():
        next(head.parameters()).add_(0.01)
    assert ctx.cache_info().status == "stale"
    with pytest.raises(RuntimeError, match="Model changed"):
        ctx.predict(x[:2])
    with pytest.raises(RuntimeError, match="Model changed"):
        ctx.prefetch()


def _fit_tiny_kumo(
    tmp_path,
    monkeypatch,
    *,
    device="cpu",
    cache_context=True,
    cache_device="cpu_members",
):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations.tabarena import NativeTabArenaModel

    def tiny_head(self, params, target):
        return AutoModelForTabClassification.from_config(
            KumoConfig(num_estimators=3, estimator_batch_size=2, **small_kumo_architecture())
        ).to(target)

    monkeypatch.setattr(NativeTabArenaModel, "load_head", tiny_head)
    model = NativeTabArenaModel(
        path=str(tmp_path),
        name="Kumo",
        problem_type="binary",
        eval_metric="roc_auc",
        hyperparameters={
            "model_name": "Kumo-Small",
            "cache_device": cache_device,
            "cache_context": cache_context,
        },
    )
    x = pd.DataFrame({"n": np.arange(24, dtype=float)})
    model.fit(
        X=x,
        y=pd.Series(np.arange(len(x)) % 2),
        num_cpus=1,
        num_gpus=int(device == "cuda"),
    )
    return model, x


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize(
    "cache_device,cache_context,train_device,expect_pin",
    [
        ("cpu_members", True, "cuda", True),
        ("cpu_members", True, "cpu", False),
        ("cpu_members", False, "cuda", False),
        ("device", True, "cuda", False),
    ],
)
def test_tabarena_load_selects_pinning_from_fitted_cache(
    tmp_path, monkeypatch, cache_device, cache_context, train_device, expect_pin
):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations import _tabarena_save

    tensor_pickle = _tabarena_save._tensor_pickle
    if tensor_pickle is None or not hasattr(tensor_pickle, "_read_tensors"):
        pytest.skip("AutoGluon with split tensor loading")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, x = _fit_tiny_kumo(
        tmp_path, monkeypatch, cache_context=cache_context, cache_device=cache_device
    )
    expected = model.predict_proba(x.iloc[:4])
    model.device_train = train_device  # Exercise loading CUDA artifacts on a CPU host.
    path = model.save()
    reads = []
    read_tensors = tensor_pickle._read_tensors

    def record(path, pin, **kwargs):
        reads.append(pin)
        return read_tensors(path, pin, **kwargs)

    monkeypatch.setattr(tensor_pickle, "_read_tensors", record)
    restored = type(model).load(path)
    assert reads == [expect_pin]
    np.testing.assert_array_equal(restored.predict_proba(x.iloc[:4]), expected)
    assert type(model).pin_tensors_on_load is False

    if expect_pin:
        # Previous split artifacts have identical contents up to the pickle STOP.
        metadata = Path(path) / model.model_file_name
        marker = _tabarena_save._PINNED_MEMBERS_TRAILER
        with metadata.open("r+b") as stream:
            stream.truncate(metadata.stat().st_size - len(marker))
        restored = type(model).load(path)
        assert reads == [True, False]
        np.testing.assert_array_equal(restored.predict_proba(x.iloc[:4]), expected)


@pytest.mark.parametrize(
    "device,expect_pin", [
        pytest.param("cpu", False, marks=pytest.mark.tabarena_cpu),
        ("cuda", True),
        ("cuda", False),
    ],
)
def test_tabarena_load_prepares_host_cache_before_predict(
    tmp_path, monkeypatch, device, expect_pin
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA host pinning")
    from tabkit.integrations._tabarena_save import loads_pinned_members
    from tabkit.member_cache import _PackedBatch

    model, x = _fit_tiny_kumo(tmp_path, monkeypatch, device=device)
    expected = model.predict_proba(x.iloc[:4])
    path = model.save()

    def unexpected_copy(*args, **kwargs):
        pytest.fail("Member KV was staged on the GPU while loading the model")

    with monkeypatch.context() as load:
        load.setattr(_PackedBatch, "copy_to", unexpected_copy)
        if device == "cuda" and not expect_pin:
            load.setattr("tabkit._pinned_memory._pin_budget", lambda: 0)
        if loads_pinned_members(path, model.model_file_name):
            pin = _PackedBatch.pin

            def already_pinned(batch, device):
                tensors = torch.utils._pytree.tree_leaves(batch.resident())
                assert all(
                    t.is_pinned() == expect_pin for t in tensors if torch.is_tensor(t) and t.numel()
                )
                return pin(batch, device)

            load.setattr(_PackedBatch, "pin", already_pinned)
        restored = type(model).load(path)
    groups = list(restored.model.context._state.cache.resident_batches())
    assert len(groups) == 2
    for group in groups:
        leaves = [
            t
            for t in torch.utils._pytree.tree_leaves(group)
            if isinstance(t, torch.Tensor) and t.numel()
        ]
        assert leaves and all(
            t.is_cpu and t.is_pinned() == expect_pin for t in leaves
        )

    def unexpected_pin(*args, **kwargs):
        pytest.fail("Member KV was first pinned during prediction")

    monkeypatch.setattr("tabkit._pinned_memory._pin_budget", unexpected_pin)
    np.testing.assert_array_equal(restored.predict_proba(x.iloc[:4]), expected)


@pytest.mark.tabarena_cpu
def test_tabarena_inline_resave_drops_pinned_load_hint(tmp_path, monkeypatch):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations import _tabarena_save

    if _tabarena_save._tensor_pickle is None:
        pytest.skip("AutoGluon with split tensor loading")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, x = _fit_tiny_kumo(tmp_path, monkeypatch)
    model.device_train = "cuda"
    expected = model.predict_proba(x.iloc[:4])
    path = model.save()
    assert _tabarena_save.loads_pinned_members(path, model.model_file_name)
    monkeypatch.setattr(
        _tabarena_save._tensor_pickle, "_save_tensors", lambda *args: False
    )
    model.save(path)
    assert not _tabarena_save.loads_pinned_members(path, model.model_file_name)
    assert not (Path(path) / model.model_tensors_file_name).exists()
    np.testing.assert_array_equal(
        type(model).load(path).predict_proba(x.iloc[:4]), expected
    )


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("failure", ["write_tensors", "publish_pickle"])
def test_failed_member_cache_resave_preserves_checkpoint(tmp_path, monkeypatch, failure):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations import _tabarena_save

    model, x = _fit_tiny_kumo(tmp_path, monkeypatch)
    path = model.save()
    expected = model.predict_proba(x[:4])

    def interrupted(*args, **kwargs):
        raise OSError("disk full")

    target = Path(path) / model.model_file_name
    replace = _tabarena_save.os.replace

    def interrupted_publish(source, dest):
        if dest == target:
            raise OSError("disk full")
        return replace(source, dest)

    with monkeypatch.context() as patch:
        if failure == "publish_pickle":
            patch.setattr(_tabarena_save.os, "replace", interrupted_publish)
        elif _tabarena_save._tensor_pickle is None:
            patch.setattr(_tabarena_save, "dump_with_member_buffers", interrupted)
        else:
            patch.setattr(torch, "save", interrupted)
        with pytest.raises(OSError, match="disk full"):
            model.save(path)
    np.testing.assert_array_equal(model.predict_proba(x[:4]), expected)
    np.testing.assert_array_equal(type(model).load(path).predict_proba(x[:4]), expected)


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("cache_context", [True, False])
def test_tabarena_retained_and_discarded_fold(tmp_path, monkeypatch, cache_context):
    model, x = _fit_tiny_kumo(tmp_path, monkeypatch, cache_context=cache_context)
    expected = model.predict_proba(x.iloc[:4])
    restored = type(model).load(model.save())
    np.testing.assert_array_equal(restored.predict_proba(x.iloc[:4]), expected)

    head = weakref.ref(restored.model.head)
    data = weakref.ref(
        restored.model.context if cache_context else restored.model.support[0]
    )
    restored.model = None  # AutoGluon drops a validation fold after recording its OOF.
    gc.collect()
    assert head() is None and data() is None
    assert type(model).load(restored.save()).model is None
