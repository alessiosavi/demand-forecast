"""Evidence-only location and scale learning, with the legacy forward as a control."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from demand_forecast.data.episode import collate
from demand_forecast.models.v5 import V5Model, v5_loss
from demand_forecast.models.v5.batch_forecast import _batch_to_model
from tests.test_models.test_v5_mix_evidence import guarded_model, two_measured_paths
from tests.test_models.test_v5_naive_mix import episode, model, panel


def _corrected(*, space="linear"):
    config = replace(guarded_model().config, evidence_correction=True, output_space=space)
    return model(config=config)


def _mixed_batch():
    batch = two_measured_paths()
    seen = batch.naive_seen.clone()
    seen[..., 1, :] = False
    seen[..., 2, :2] = False
    return replace(batch, naive_seen=seen)


def _patch_fan(monkeypatch, net, index, value):
    mix_naive = net._mix_naive

    def mix_with_fan_value(*args):
        anchor, mix, fan, evidence, saturation = mix_naive(*args)
        fan = fan.clone()
        fan[index] = value
        return anchor, mix, fan, evidence, saturation

    monkeypatch.setattr(net, "_mix_naive", mix_with_fan_value)


def test_disabled_has_the_main_state_keys_and_residual_forward():
    net = guarded_model()
    # State keys from main at 6a9d24e, using the same seeded residual model.
    expected_keys = Path(__file__).with_name("fixtures") / "v5_residual_state.keys"
    assert set(net.state_dict()) == set(expected_keys.read_text().splitlines())
    assert net.config.evidence_correction is False
    batch = _mixed_batch()
    heads = []
    with (
        net.head.register_forward_hook(lambda _, _inputs, head: heads.append(head)),
        torch.no_grad(),
    ):
        out = net(batch)
    (head,) = heads
    # Replay the main residual formula in this process using the seeded head and mix.
    paths = batch.naive_seen.any(-1) & (torch.arange(head.shape[-2]) < batch.horizon[0])
    ordinary = torch.where(paths[..., None], head + out.anchor[..., None], head)
    median = head[..., 4:5]
    knots = out.anchor[..., None] + out.fan
    knots = knots + net.head_gain.abs() * median + 1e-3 * (head - median).detach()
    assert out.evidence.any() and (~out.evidence).any()
    assert torch.equal(out.quantiles, torch.where(out.evidence[..., None], knots, ordinary))


def test_constructor_preserves_rng_and_shared_parameters():
    config = guarded_model().config
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        disabled = V5Model(config)
        disabled_rng = torch.get_rng_state()
        torch.manual_seed(37)
        enabled = V5Model(replace(config, evidence_correction=True))
        enabled_rng = torch.get_rng_state()
    assert torch.equal(enabled_rng, disabled_rng)
    before, after = disabled.state_dict(), enabled.state_dict()
    assert after.keys() - before.keys() == {
        "correction_projection.weight",
        "correction_projection.bias",
    }
    for name, value in before.items():
        assert torch.equal(after[name], value), name
    assert torch.equal(enabled.correction_projection.weight, torch.zeros((2, config.d_out)))
    assert torch.equal(enabled.correction_projection.bias, torch.zeros(2))


@pytest.mark.parametrize("space", ["linear", "asinh"])
@pytest.mark.parametrize(
    ("dtype", "autocast"),
    [
        (torch.float32, False),
        (torch.float64, False),
        (torch.float16, False),
        (torch.bfloat16, False),
        (torch.float32, True),
    ],
)
def test_zero_projection_has_exact_forecast_parity(space, dtype, autocast):
    enabled = _corrected(space=space).to(dtype)
    disabled = model(config=replace(enabled.config, evidence_correction=False)).to(dtype)
    batch = _batch_to_model(_mixed_batch(), torch.device("cpu"), dtype)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        before, after = disabled(batch), enabled(batch)
    assert before.evidence.any() and torch.equal(before.evidence, after.evidence)
    assert torch.isfinite(after.quantiles).all()
    assert before.quantiles.dtype == after.quantiles.dtype
    assert torch.equal(before.quantiles, after.quantiles)
    if space == "asinh":
        assert before.compressed.dtype == after.compressed.dtype
        assert torch.equal(before.compressed, after.compressed)
    else:
        assert before.compressed is after.compressed is None


def test_nonzero_projection_changes_only_cells_with_evidence():
    net = _corrected(space="asinh")
    reference = model(config=replace(net.config, evidence_correction=False))
    batch = _mixed_batch()
    with torch.no_grad():
        net.correction_projection.weight.fill_(0.025)
        net.correction_projection.bias.copy_(torch.tensor([1.5, -0.5]))
        before, after = reference(batch), net(batch)
    evidence = before.evidence
    assert evidence[..., 0].all()
    assert not evidence[..., 1:3].any()
    assert torch.equal(before.evidence, after.evidence)
    for field in ("quantiles", "compressed"):
        old, new = getattr(before, field), getattr(after, field)
        assert torch.equal(old[~evidence], new[~evidence])
        assert (old[evidence] != new[evidence]).any(-1).all()
    for field in ("anchor", "mix", "fan"):
        assert torch.equal(getattr(before, field), getattr(after, field))


@pytest.mark.parametrize("log_scale_bias", [-3.0, 0.0, 3.0])
def test_random_projection_preserves_order_and_clamps_log_scale(log_scale_bias):
    net = _corrected()
    rng = torch.Generator().manual_seed(17)
    batch = _mixed_batch()
    steps = []
    with (
        net.head.register_forward_pre_hook(lambda _, inputs: steps.append(inputs[0])),
        torch.no_grad(),
    ):
        before = net(batch)
        projection = net.correction_projection
        projection.weight.normal_(std=0.01, generator=rng)
        projection.bias.copy_(torch.tensor([0.25, log_scale_bias]))
        after = net(batch)
        shift, raw_scale = projection(steps[-1])[after.evidence].unbind(-1)
    assert after.evidence.any() and (~after.evidence).any()
    assert (after.quantiles.diff(dim=-1) >= 0).all()
    if log_scale_bias < -2:
        assert (raw_scale < -2).all()
    elif log_scale_bias > 2:
        assert (raw_scale > 2).all()
    else:
        assert (raw_scale.abs() < 2).all()
    knots = before.quantiles[after.evidence]
    centre = knots[..., 4:5]
    expected = centre + (knots - centre) * raw_scale.clamp(-2, 2).exp()[:, None]
    torch.testing.assert_close(after.quantiles[after.evidence], expected + shift[:, None])


@pytest.mark.parametrize(
    ("values", "log_scale"),
    [
        ([0.0, 0.1, 0.13000014424324036, 0.13000015914440155, 1.0, 2.0, 3.0, 4.0, 5.0], -2.0),
        ([0.01, 1.0, 2.0, 3.0, 524288.0, 524289.0, 524290.0, 600000.0, 800000.0], -(2**-26)),
    ],
    ids=["adjacent-knots", "large-median"],
)
def test_narrowing_preserves_float32_knot_order_and_bounds(monkeypatch, values, log_scale):
    net = _corrected()
    knots = torch.tensor(values, dtype=torch.float32)
    mix_naive = net._mix_naive

    def fixed_knots(*args):
        anchor, mix, fan, evidence, saturation = mix_naive(*args)
        return torch.zeros_like(anchor), mix, knots.expand_as(fan), evidence, saturation

    monkeypatch.setattr(net, "_mix_naive", fixed_knots)
    with (
        net.head.register_forward_hook(lambda _, _inputs, head: torch.zeros_like(head)),
        torch.no_grad(),
    ):
        net.correction_projection.bias[1] = log_scale
        out = net(two_measured_paths())
    assert out.evidence.any()
    actual = out.quantiles[out.evidence]
    assert (actual.diff(dim=-1) >= 0).all()
    centre = knots[4]
    expected = knots[0].item() * math.exp(log_scale) - centre.item() * math.expm1(log_scale)
    rounded = knots.new_tensor(expected)
    ulp = rounded.nextafter(rounded.new_tensor(torch.inf)) - rounded
    assert ((actual[:, 0].double() - expected).abs() <= ulp).all()
    assert (actual >= torch.minimum(knots, centre)).all()
    assert (actual <= torch.maximum(knots, centre)).all()


def test_narrowing_keeps_a_lower_knot_on_its_side_of_the_median():
    net = _corrected()
    batch = two_measured_paths()
    centre = torch.tensor(1.43)
    lower = centre.nextafter(torch.tensor(0.0))
    seen = torch.zeros_like(batch.naive_seen)
    seen[..., 0] = True
    residuals = torch.zeros_like(batch.naive_resq)
    residuals[..., 0, :4] = lower
    residuals[..., 0, 4:] = centre
    batch = replace(
        batch,
        naive_seen=seen,
        naive_paths=torch.zeros_like(batch.naive_paths),
        naive_resq=residuals,
    )
    with torch.no_grad():
        net.head.projection.weight.zero_()
        net.head.projection.bias.fill_(-150)
        net.head.projection.bias[4] = 0
        before = net(batch)
        net.correction_projection.bias[1] = -2
        after = net(batch)
    assert before.evidence[0, 0, 0, 0] and after.evidence[0, 0, 0, 0]
    old, new = before.quantiles[0, 0, 0, 0], after.quantiles[0, 0, 0, 0]
    assert old[3] == lower and old[4] == centre
    # One float step below the median: rounding must not carry the knot past it.
    assert new[3] <= old[4] and new[4] == old[4], (old.tolist(), new.tolist())


@pytest.mark.parametrize("value", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_masked_nonfinite_knot_keeps_correction_gradients_finite(monkeypatch, value):
    net = _corrected()
    cell = (0, 0, 0, 1)
    _patch_fan(monkeypatch, net, (*cell, 0), value)
    with torch.no_grad():
        net.correction_projection.bias[1] = -0.5
    out = net(_mixed_batch())
    assert not out.evidence[cell]
    assert out.evidence.any()
    assert not out.fan[(*cell, 0)].isfinite()
    evidence_quantiles = out.quantiles[out.evidence]
    assert evidence_quantiles.isfinite().all()
    evidence_quantiles.sum().backward()
    for parameter in net.correction_projection.parameters():
        assert parameter.grad is not None
        assert parameter.grad.isfinite().all()


def test_overflowing_float32_spread_has_zero_projection_parity_and_finite_gradients(monkeypatch):
    net = _corrected()
    reference = model(config=replace(net.config, evidence_correction=False))
    cell = (0, 0, 0, 0)
    limit = 2.0**127
    knots = torch.tensor([-limit] * 4 + [limit] * 5, dtype=torch.float32)
    _patch_fan(monkeypatch, net, cell, knots)
    _patch_fan(monkeypatch, reference, cell, knots)
    batch = _mixed_batch()
    with torch.no_grad():
        before = reference(batch)
    after = net(batch)
    assert before.evidence[cell]
    assert torch.equal(before.quantiles[cell], knots)
    assert (knots[0] - knots[4]).isinf()
    assert after.quantiles.isfinite().all()
    assert torch.equal(after.quantiles, before.quantiles)
    # Supply the gradient directly so the loss does not have to sum extreme knots.
    after.quantiles.backward(torch.ones_like(after.quantiles))
    assert net.correction_projection.weight.grad is not None
    assert net.correction_projection.bias.grad is not None
    for parameter in net.parameters():
        if parameter.grad is not None:
            assert parameter.grad.isfinite().all()


def test_half_projection_promotes_before_multiplying_steps():
    net = _corrected(space="asinh").half()
    batch = _batch_to_model(_mixed_batch(), torch.device("cpu"), torch.float16)
    with torch.no_grad():
        net.step_projection.weight.zero_()
        net.step_projection.bias.view(-1, net.config.d_out)[:, 0] = 40_000
        before = net(batch)
        net.correction_projection.weight[0, 0] = 2
        after = net(batch)
    assert before.evidence.any()
    assert after.compressed.dtype == torch.float32
    assert torch.isfinite(after.compressed).all()
    assert torch.equal(
        after.compressed[before.evidence], before.compressed[before.evidence] + 80_000
    )


@pytest.mark.parametrize("case", ["evidence", "empty_mask", "bypass_mix"])
def test_loss_trains_both_projection_rows_only_on_evidence(case):
    net = _corrected(space="asinh")
    batch = (
        two_measured_paths() if case != "bypass_mix" else collate([episode(panel(), frozenset())])
    )
    if case == "empty_mask":
        batch = replace(batch, naive_error_seen=torch.zeros_like(batch.naive_error_seen))
    label_mask = torch.zeros_like(batch.label_mask)
    label_mask[..., 0] = True
    batch = replace(batch, labels=torch.full_like(batch.labels, 5), label_mask=label_mask)
    with torch.no_grad():
        net.head_gain.zero_()
        net.step_projection.weight.zero_()
        net.step_projection.bias.fill_(1)
    output = net(batch)
    assert bool(output.evidence[label_mask].any()) is (case == "evidence")
    loss, parts = v5_loss(output, batch, net.config)
    assert parts["n_labels"] == 1
    loss.backward()
    grad = net.correction_projection.weight.grad
    if case == "bypass_mix":
        assert grad is None
    else:
        assert torch.isfinite(grad).all()
        if case == "evidence":
            assert (output.compressed[label_mask].diff(dim=-1) > 0).all()
            assert (grad.abs().amax(dim=1) > 0).all()
        else:
            assert torch.equal(grad, torch.zeros_like(grad))
