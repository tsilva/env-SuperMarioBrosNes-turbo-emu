import io
import sys
from contextlib import ExitStack
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from rom_helpers import require_rom

torch = pytest.importorskip("torch")
train = import_module("train")


def test_policy_has_seven_unmasked_actions_and_a_value():
    net = train.model()
    pixels = torch.zeros((2, 4, 84, 84), dtype=torch.uint8)
    dist, value = train.policy(net, pixels)
    assert value.shape == (2,)
    assert dist.probs.shape == (2, 7)
    assert (dist.probs > 0).all()


def test_policy_depends_only_on_current_frame_stack():
    net = train.model()
    frames = torch.randint(256, (2, 4, 84, 84), dtype=torch.uint8)
    with torch.inference_mode():
        dist, values = train.policy(net, frames)
        train.policy(net, 255 - frames)
        again, estimates = train.policy(net, frames)
    torch.testing.assert_close(again.logits, dist.logits)
    torch.testing.assert_close(estimates, values)


def test_advantages_stop_at_episode_boundary():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    discounts = torch.tensor([[0.5], [0.0], [0.5]])
    values = torch.ones_like(rewards)
    adv = train.advantages(rewards, discounts, values, torch.tensor([4.0]), 0.8)
    torch.testing.assert_close(adv, torch.tensor([[0.9], [1.0], [4.0]]))


def test_random_action_error():
    actions = np.tile(np.arange(7), 100_000)
    changed = train.perturb(actions, 0.01, np.random.default_rng(42))
    offsets = np.bincount((changed - actions) % 7)
    assert 0 <= changed.min() <= changed.max() <= 6
    assert 6800 <= offsets[1:].sum() <= 7200
    assert np.all((offsets[1:] > 1000) & (offsets[1:] < 1350))


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("error", [0, 1])
def test_evaluation_passes_through_every_decision(sample, error):
    class Lane:
        frames = 0
        delays = [0]

        def reset(self, rng):
            self.actions = []
            return np.array([[0]])

        def step(self, action):
            self.actions.append(int(action[0]))
            self.frames += 4
            done = len(self.actions) == 7
            return np.array([[len(self.actions)]]), 0, np.array([done]), np.array([done])

    def logits(pixels):
        index = (pixels[:, 0] + 2) * 64
        return torch.eye(8)[index.long()]

    lane = Lane()
    args = SimpleNamespace(seed=14, repeats=1, sample=sample, action_error=error)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        expected = [torch.distributions.Categorical(logits=row).sample().item()
                    for row in torch.eye(7).split(1)] if sample else list(range(7))
        torch.manual_seed(args.seed)
        train.evaluate(args, [lane], logits, torch.device("cpu"))
    assert len(lane.actions) == len(expected)
    assert all((a != b) == bool(error) for a, b in zip(lane.actions, expected))


def test_level11_start_and_actions():
    with ExitStack() as stack:
        level = train.Level(stack, require_rom())
        rng = np.random.default_rng(42)
        delays = set()
        for _ in range(512):
            obs = level.reset(rng)
            delays.add(level.delays[0])
            if len(delays) == 31:
                break
        assert delays == set(range(31))
        assert obs.shape == (1, 4, 84, 84)
        assert np.all(obs[:, :, :11] == 0)
        assert level.env.action_meanings == (
            "noop",
            "right",
            "right_b",
            "right_a",
            "right_a_b",
            "a",
            "left",
        )
        before = level.frames
        for action in range(7):
            assert not level.step(np.array([action]))[2]
        assert level.frames == before + 28


def test_masked_reset_preserves_active_lanes_and_counts_only_new_noops():
    with ExitStack() as stack:
        level = train.Level(stack, require_rom(), 4)
        rng = np.random.default_rng(42)
        level.reset(rng)
        obs, _, _, _ = level.step(np.arange(4))
        previous = obs.copy()
        frames = level.frames
        reset = np.array([True, False, True, False])
        obs = level.reset(rng, reset)
        np.testing.assert_array_equal(obs[~reset], previous[~reset])
        np.testing.assert_array_equal(level.t, [0, 1, 0, 1])
        assert level.frames == frames + level.delays[reset].sum()


def test_task_reward_and_termination_are_lane_local():
    # A scroll increase, a clear, simultaneous life loss and level change,
    # a stall and an episode timeout in the same vector step.
    class Batch:
        def step(self, actions):
            info = {
                "lives": np.array([3, 3, 2, 3, 3]),
                "levelHi": np.zeros(5, int),
                "levelLo": np.array([0, 1, 1, 0, 0]),
                "xscrollHi": np.array([1, 1, 0, 0, 0]),
                "xscrollLo": np.array([4, 9, 0, 0, 5]),
            }
            return None, None, np.zeros(5, bool), np.zeros(5, bool), info

    level = train.Level.__new__(train.Level)
    level.env, level.n, level.frames = Batch(), 5, 0
    level.lives = np.full(5, 3)
    level.peak = np.array([255, 0, 0, 0, 0])
    level.t = np.array([299, 0, 0, 299, 4499])
    level.last = np.zeros(5, int)
    _, rewards, done, win = level.step(np.zeros(5, int))
    np.testing.assert_allclose(rewards, [4.999, -0.001, -25.001, -0.001, 4.999])
    np.testing.assert_array_equal(done, [False, True, True, True, True])
    np.testing.assert_array_equal(win, [False, True, False, False, False])


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_fixed_phase_uses_fresh_rollouts_and_saves_at_its_end(tmp_path, noise, monkeypatch):
    executed, sampled = [], []
    def replace(actions, probability, rng):
        assert probability == 1
        sampled.append(actions.copy())
        return (actions + 1) % 7

    monkeypatch.setattr(train, "perturb", replace)

    class Batch:
        n = 2
        frames = 0

        def reset(self, rng, mask=None):
            return np.zeros((2, 4, 84, 84), np.uint8)

        def step(self, actions):
            executed.append(actions.copy())
            self.frames += 8
            return self.reset(None), np.ones(2), np.ones(2, bool), np.ones(2, bool)

    class TinyPolicy(torch.nn.Linear):
        def forward(self, pixels):
            return super().forward(pixels[:, :, 0, 0])

    net, env = TinyPolicy(4, 8), Batch()
    initial = net.weight.detach().clone()
    args = SimpleNamespace(seed=14, steps=4096, policy=tmp_path / "policy.pt")
    train.train(args, env, net, torch.device("cpu"), 2048, 512, 3e-5, 0.12, -0.5,
                noise=noise, stall_entropy=0.025 if noise else None)
    if noise:
        np.testing.assert_array_equal(executed, (np.array(sampled) + 1) % 7)
    else:
        assert not sampled
    assert env.frames == 512 * 4
    assert not torch.equal(initial, net.weight)
    torch.testing.assert_close(torch.load(args.policy, weights_only=True), net.state_dict())


@pytest.mark.parametrize("options, expected", [
    ([], [122880, 98304, 53248]),
    (["--steps", "2048"], [2048]),
    (["--steps", "274431"], [122880, 98304, 49152]),
    (["--steps", "399999", "--polish", "30"], [122880, 98304, 53248, 122880]),
    (["--steps", "399999", "--polish", "31"], None),
    (["--polish", "8"], [122880, 98304, 53248, 32768]),
    (["--action-error", "0.01"], None),
    (["--eval", "--action-error", "1.01"], None),
    (["--eval", "--action-error", "nan"], None),
    (["--noisy"], [122880, 32768, 147456, 57344, 36864]),
    (["--noisy", "--steps", "399999"], [122880, 32768, 147456, 57344, 36864]),
    (["--noisy", "--polish", "1"], None),
    (["--adaptive", "--noisy"], None),
    (["--adaptive", "--polish", "1"], None),
    (["--tune", "a.pt", "--eval"], None),
    (["--temperature", "0.5"], None),
    (["--eval", "--sample", "--temperature", "nan"], None),
    (["--eval", "--sample", "--temperature", "0"], None),
    (["--eval", "--sample", "--temperature", "-0.1"], None),
    (["--steps", "274432", "--polish", "8"], None),
])
def test_training_budget(monkeypatch, tmp_path, options, expected):
    phases = []

    def record(args, env, net, device, start, duration, *params):
        assert start == sum(phases)
        assert duration % (env.n * 128) == 0
        assert start + duration <= args.steps
        phases.append(duration)

    monkeypatch.setattr(train, "train", record)
    monkeypatch.setattr(train, "Level", lambda stack, rom, n=1: SimpleNamespace(n=n))
    monkeypatch.setattr(train, "model", lambda: torch.nn.Identity())
    monkeypatch.setattr(train, "evaluate", lambda *args: None)
    monkeypatch.setattr(sys, "argv", ["train.py", "--policy", str(tmp_path / "policy.pt"), *options])
    if expected is None:
        with pytest.raises(SystemExit):
            train.main()
        assert not phases
    else:
        train.main()
        assert phases == expected


def test_adaptive_temperature_is_metadata_and_native_logits_are_recoverable(tmp_path):
    net = train.model(adaptive=True)
    pixels = torch.randint(256, (8, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        raw = net((pixels.float() - 128) / 32)
        net.temperature = 0.1
        dist, values = train.policy(net, pixels)
        torch.testing.assert_close(dist.probs, (raw[:, :7] / 0.1).softmax(1))
        torch.testing.assert_close(values, raw[:, 7])
        assert torch.equal(dist.probs.argmax(1), raw[:, :7].argmax(1))
        path = tmp_path / "adaptive.pt"
        train.save_policy(net, path)
        data = torch.load(path, weights_only=True)
        assert data["temperature"] == 0.1 and "log_gain" not in data["model"]
        restored = train.load_policy(path, "cpu")
        torch.testing.assert_close(train.policy(restored, pixels)[0].probs, dist.probs)
        native, _ = train.policy(restored, pixels, 1)
        torch.testing.assert_close(native.probs, raw[:, :7].softmax(1))
        assert restored.temperature == 0.1


@pytest.mark.parametrize("old_gain", [None, 2.0])
def test_loads_previous_state_dict(tmp_path, old_gain):
    state = train.model().state_dict()
    if old_gain is not None:
        state["log_gain"] = torch.tensor(old_gain)
    path = tmp_path / "previous.pt"
    torch.save(state, path)
    net = train.load_policy(path, "cpu")
    assert net.adaptive == (old_gain is not None)
    assert net.temperature == pytest.approx(np.exp(-(old_gain or 0)))


@pytest.mark.parametrize("qualifies", [False, True])
def test_one_temperature_must_pass_for_every_checkpoint(monkeypatch, tmp_path, qualifies):
    paths = [tmp_path / "a.pt", tmp_path / "b.pt"]
    for path in paths:
        train.save_policy(train.model(True), path)
    before = [path.read_bytes() for path in paths]
    monkeypatch.setattr(train, "balanced_seeds", lambda *args: np.arange(31))
    calls = []

    def run(env, starts, net, device, seed, t, fail_fast):
        assert fail_fast
        calls.append(t)
        return (np.ones(31, bool) if qualifies and (len(calls) == 1 or t <= .3) else None), 31

    monkeypatch.setattr(train, "sample_panel", run)
    args = paths, SimpleNamespace(n=31, frames=0), "cpu", 123
    if qualifies:
        assert train.tune(*args) == .3
        assert calls == [1, 1, .3, .3]
        for path, original in zip(paths, before):
            old = torch.load(io.BytesIO(original), weights_only=True)
            new = torch.load(path, weights_only=True)
            assert new["temperature"] == .3
            torch.testing.assert_close(old["model"], new["model"], rtol=0, atol=0)
    else:
        with pytest.raises(RuntimeError, match="No shared"):
            train.tune(*args)
        assert before == [path.read_bytes() for path in paths]


def test_sample_panel_excludes_reset_padding():
    class Batch:
        n = 2
        i = 0

        def reset(self, rng, mask=None, *, seeds=None):
            return np.zeros((2, 4, 84, 84), np.uint8)

        def step(self, actions):
            self.i += 1
            done = np.array([True, self.i == 2])
            return self.reset(None), None, done, np.array([self.i == 2, self.i == 2])

    args = np.arange(2), train.model(True), "cpu", 123, .1
    wins, count = train.sample_panel(Batch(), *args)
    assert wins.tolist() == [False, True] and count == 3
    assert train.sample_panel(Batch(), *args, fail_fast=True) == (None, 2)


@pytest.mark.parametrize("options, repeats", [([], 40), (["--repeats", "3"], 3)])
def test_tuning_cli_passes_all_paths_without_training(monkeypatch, tmp_path, options, repeats):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    calls = []
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n))
    monkeypatch.setattr(train, "tune", lambda paths, env, device, seed: calls.append((paths, env.n, seed)))
    monkeypatch.setattr(sys, "argv", ["train.py", "--tune", str(a), str(b), "--seed", "31", *options])
    train.main()
    assert calls == [([a, b], repeats * 31, 31)]


@pytest.mark.parametrize("override", [False, True])
def test_sample_cli_respects_saved_temperature_and_override(monkeypatch, tmp_path, override):
    path = tmp_path / "model.pt"
    net = train.model(True)
    net.temperature = .01
    train.save_policy(net, path)
    calls = []

    def panel(env, starts, net, device, seed, temperature):
        calls.append(temperature)
        return np.ones(env.n, bool), env.n

    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "balanced_seeds", lambda env, seed: np.arange(env.n))
    monkeypatch.setattr(train, "sample_panel", panel)
    args = ["train.py", "--eval", "--sample", "--policy", str(path)]
    monkeypatch.setattr(sys, "argv", args + (["--temperature", "1"] if override else []))
    train.main()
    assert calls == [1 if override else .01]
    assert train.load_policy(path, "cpu").temperature == .01


def test_greedy_check_visits_every_delay_and_respects_budget(monkeypatch):
    visits = []

    class Lanes:
        def __init__(self, stack, rom, n):
            self.n = n
            self.frames = 0

        def reset(self, rng, mask=None, *, seeds):
            self.delays = seeds % 31
            return np.zeros((self.n, 4, 84, 84), np.uint8)

        def step(self, actions):
            visits.extend(self.delays)
            done = np.ones(self.n, bool)
            return None, None, done, done

    monkeypatch.setattr(train, "Level", Lanes)
    args = SimpleNamespace(rom=None, seed=41)
    net = train.model(adaptive=True)
    with torch.no_grad():
        net[-1].bias[3] = 100
    check = train.GreedyCheck(None, args, net, torch.device("cpu"))
    assert check.passes(31)
    assert sorted(visits) == list(range(31))
    assert check.steps == 31
    assert not check.passes(61)
    assert check.steps <= 61
    failed = check.seeds[-1]
    check.failed = failed
    visits.clear()
    assert check.passes(check.steps + 31)
    assert visits[0] == failed % 31
    assert sorted(visits) == list(range(31))


@pytest.mark.parametrize("limit, lose", [(74, False), (73, False), (74, True)])
def test_close_actions_are_checked_individually_from_reset(monkeypatch, limit, lose):
    probes = []

    class Lanes:
        def __init__(self, stack, rom, n):
            self.n = n

        def reset(self, rng, mask=None, *, seeds):
            self.delays = seeds % 31
            self.moves = []
            self.pixels = np.zeros((self.n, 4, 84, 84), np.uint8)
            self.pixels[:, 0, 0, 0] = self.delays
            return self.pixels

        def step(self, actions):
            self.moves.append(actions.copy())
            done = np.full(self.n, len(self.moves) == 2)
            win = done.copy()
            if done.all() and np.all(self.delays == 7):
                probes.extend(np.stack(self.moves, 1)[:2].tolist())
                win[2:] = False  # padding cannot veto a real clear
                win[0] = not lose
            return self.pixels, None, done, win

    def policy(net, pixels):
        logits = torch.zeros(len(pixels), 7)
        logits[:, 4] = 1
        logits[:, 6] = torch.where(pixels[:, 0, 0, 0] == 7, .923, .915)
        return SimpleNamespace(logits=logits), None

    monkeypatch.setattr(train, "Level", Lanes)
    monkeypatch.setattr(train, "policy", policy)
    check = train.GreedyCheck(None, SimpleNamespace(seed=42, rom=None), None, torch.device("cpu"))
    assert check.passes(limit) == (limit == 74 and not lose)
    assert check.steps == (74 if limit == 74 else 68)
    assert check.fragile == (limit < 74 or lose)
    assert probes == ([[6, 4], [4, 6]] if limit == 74 else [])


@pytest.mark.parametrize("second_gap,limit,passed,cost", [
    (.07, 86, True, 74),  # Both gaps small, but their sum exceeds the threshold.
    (.055, 86, False, 86),
    (.055, 85, False, 80),
])
def test_pair_is_found_on_the_alternative_path(monkeypatch, second_gap, limit, passed, cost):
    seen = []

    class Lanes:
        def __init__(self, stack, rom, n):
            self.n = n

        def reset(self, rng, mask=None, *, seeds):
            self.delays = seeds % 31
            self.obs = np.zeros((self.n, 4, 84, 84), np.uint8)
            self.obs[:, 0, 0, 0] = self.delays
            self.first = None
            return self.obs

        def step(self, actions):
            done = np.full(self.n, self.first is not None)
            win = done.copy()
            if self.first is None:
                self.first = actions.copy()
                self.obs[:, 0, 0, 1] = actions
            else:
                seen.extend(zip(self.first[self.delays == 7], actions[self.delays == 7]))
                win &= ~((self.first == 6) & (actions == 6))
            return self.obs, None, done, win

    def policy(net, pixels):
        delay, first = pixels[:, 0, 0, :2].T
        logits = torch.zeros(len(pixels), 7)
        logits[:, 4] = 1
        logits[(delay == 7) & (first == 0), 6] = .98
        logits[first == 6, 6] = 1 - second_gap
        return SimpleNamespace(logits=logits), None

    monkeypatch.setattr(train, "Level", Lanes)
    monkeypatch.setattr(train, "policy", policy)
    check = train.GreedyCheck(None, SimpleNamespace(seed=42, rom=None), None, torch.device("cpu"))
    assert check.passes(limit) == passed
    assert check.steps == cost
    assert check.paired == check.fragile == (not passed)
    assert (6, 4) in seen and ((6, 6) in seen) == (cost == 86)


@pytest.mark.parametrize("passed", [False, True])
def test_adaptive_schedule_stops_after_pass_or_budget_limit(monkeypatch, passed, capsys):
    phases = []

    class Check:
        fragile = False
        steps = calls = 0
        groups = []

        def __init__(self, *args):
            pass

        def passes(self, budget):
            self.calls += 1
            self.steps = budget
            return passed

    def phase(args, env, net, device, start, duration, *params, stop=None):
        phases.append(env.n)
        if env.n == 16:
            assert not stop(8192, 7) and stop(10240, 8)
            return 10240
        if env.n == 32:
            assert not stop(start + 4096, 15)
            # Late improvements above the slow-start threshold keep refining.
            assert not stop(start + 64 * 4096, 20)
            assert not stop(start + 65 * 4096, 33)
            assert not stop(start + 66 * 4096, 16)
            assert stop(start + 67 * 4096, 60)
            return start + 67 * 4096
        pytest.fail("Unexpected third PPO phase")

    monkeypatch.setattr(train, "GreedyCheck", Check)
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "train", phase)
    train.adapt(SimpleNamespace(steps=399360, rom=None), None, train.model(adaptive=True), torch.device("cpu"))
    assert phases == [16, 32]
    assert "total=399360 " in capsys.readouterr().out


@pytest.mark.parametrize("restart_passes", [True, False])
@pytest.mark.parametrize("cost", [500, 2048])
def test_repeated_failures_restart_refinement_once(monkeypatch, capsys, restart_passes, cost):
    phases = []
    net = train.model(adaptive=True)
    cap = 335872

    class Check:
        fragile = False
        groups = []
        steps = calls = 0

        def passes(self, budget):
            assert self.steps <= budget <= cap
            self.steps = min(self.steps + cost, budget)
            self.calls += 1
            return restart_passes and self.calls > 12

    check = Check()

    def phase(args, env, model, device, start, duration, lr, clip, entropy, stop):
        assert model is net and all(p.requires_grad for p in net.parameters())
        assert net.temperature == 1
        phases.append(env.n)
        if len(phases) == 1:
            assert duration == 212992
            assert not stop(190464, 7) and stop(192512, 8)
            return 192512
        if len(phases) == 2:
            for i in range(1, 13):
                assert stop(start + i * 4096, 60) == (i == 12)
            return start + 12 * 4096
        assert phases == [16, 32, 16]
        assert duration == cap - start - 12 * cost
        assert (lr, clip, entropy) == (5e-5, .15, -.12)
        assert not stop(start + 4096, 31)
        assert not stop(start + 6144, 32)
        assert check.calls == 12
        for step in range(start + 8192, start + duration + 1, 2048):
            if stop(step, 32):
                assert step + check.steps <= cap
                assert restart_passes or step + check.steps + 2048 > cap
                return step
        pytest.fail("No stopping condition")

    monkeypatch.setattr(train, "GreedyCheck", lambda *args: check)
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "train", phase)
    train.adapt(SimpleNamespace(steps=cap, rom=None), None, net, torch.device("cpu"))
    assert phases == [16, 32, 16]
    assert f"adaptive passed={restart_passes}" in capsys.readouterr().out


@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("short", [False, True])
def test_recovery_keeps_weights_and_charges_checks(monkeypatch, capsys, collapse, short):
    net = train.model(adaptive=True)
    phases = []
    opening = 163_840
    trigger = opening + (12 * 4096 + 49_152 if collapse else 33 * 4096)
    costs = 6_000 if collapse else 0
    cap = trigger + costs + 16_385 if short else 699_999

    class Check:
        fragile = False
        groups = []
        calls = steps = 0

        def passes(self, budget):
            self.calls += 1
            self.steps += 500
            assert self.steps <= budget
            return phases[-1] == "finish"

    check = Check()

    def phase(args, env, model, device, start, duration, lr, clip, entropy, stop):
        assert model is net and model.temperature == 1
        assert start + duration + check.steps <= cap
        if not start:
            return opening
        if env.n == 32:
            phases.append("refine")
            if collapse:
                for i in range(1, 13):
                    assert stop(start + i * 4096, 60) == (i == 12)
                return start + 12 * 4096
            assert not stop(start + 4096, 8)
            for i in range(2, 34):
                assert stop(start + i * 4096, 0) == (i == 33)
            return trigger
        assert env.n == 16
        if entropy == -.12:
            phases.append("retry")
            with torch.no_grad():
                model[-1].bias.fill_(3)
            assert not stop(trigger - 2048, 0)
            assert not stop(trigger, 16)
            assert stop(trigger, 15)
            return trigger
        if entropy > 0:
            phases.append("explore")
            assert model[-1].bias.eq(0).all()
            assert start == trigger and duration == (16_384 if short else 65_536)
            assert not stop(start + 2048, 15)
            assert stop(start + 4096, 16)
            return start + (duration if short else 4096)
        phases.append("finish")
        assert duration == cap - start - costs
        assert not stop(start + 2048, 48)
        assert not stop(start + 4096, 47)
        assert stop(start + 8192, 48)
        return start + 8192

    monkeypatch.setattr(train, "GreedyCheck", lambda *args: check)
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "train", phase)
    args = SimpleNamespace(steps=cap if short else 2_000_000, rom=None)
    train.adapt(args, None, net, torch.device("cpu"))
    assert phases == ["refine"] + ["retry"] * collapse + ["explore"] + ["finish"] * (not short)
    total = trigger + costs + (16_384 if short else 12_288 + 500)
    output = capsys.readouterr().out
    assert f"total={total} " in output and f"passed={not short}" in output


@pytest.mark.parametrize("fragile,paired", [(False, False), (True, False), (True, True)])
def test_stagnation_and_failed_alternatives_take_different_paths(monkeypatch, fragile, paired, capsys):
    net = train.model(adaptive=True)
    phases = []
    cap = 699_999

    class Check:
        groups = []
        steps = calls = 0
        fragile = False

        def passes(self, budget):
            self.steps += 500
            assert self.steps <= budget
            self.calls += 1
            self.fragile = self.calls == 1 and fragile
            self.paired = paired
            return self.calls > 1

    check = Check()

    def phase(args, env, model, device, start, duration, lr, clip, entropy, stop):
        assert model is net and start + duration + check.steps <= cap
        phases.append(lr)
        if not start:
            return 163_840
        if env.n == 32:
            assert stop(start + 4096, 60) == fragile
            if fragile:
                return start + 4096
            with torch.no_grad():
                model[-1].bias.fill_(3)
            # A full recovery of the clear count resets patience.
            for i in range(2, 9):
                assert not stop(start + i * 4096, 10)
            assert not stop(start + 9 * 4096, 24)
            for i in range(10, 18):
                assert stop(start + i * 4096, 23) == (i == 17)
            return start + 17 * 4096
        assert env.n == 16
        if fragile:
            assert (lr, clip, entropy) == (2e-5, .15, -.15)
            assert not stop(start + 4096, 16)
            assert not stop(start + 8192, 15)
            assert stop(start + 16_384, 16)
            return start + 16_384
        if entropy > 0:
            # A collapse restores the parameters from the best window in place.
            assert model[-1].bias.eq(0).all()
            assert stop(start + 4096, 16)
        else:
            assert stop(start + 4096, 48)
        return start + 4096

    monkeypatch.setattr(train, "GreedyCheck", lambda *args: check)
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "train", phase)
    train.adapt(SimpleNamespace(steps=cap, rom=None), None, net, torch.device("cpu"))
    assert phases == [4e-4, 2e-4] + ([2e-5] if fragile else [4e-4, 2e-4])
    assert "passed=True" in capsys.readouterr().out and check.steps == 1000


def test_stabilization_keeps_last_greedy_success_on_budget_exhaustion(monkeypatch, capsys):
    class Check:
        groups = []
        calls = steps = 0
        fragile = False

        def passes(self, budget):
            self.calls += 1
            self.fragile = self.calls <= 2
            self.steps = self.steps + 500 if self.fragile else budget
            return False

    def phase(args, env, model, device, start, duration, lr, clip, entropy, stop):
        if not start:
            return 163_840
        if env.n == 32:
            assert stop(start + 4096, 60)
            return start + 4096
        with torch.no_grad():
            model[-1].bias.fill_(1)
            assert not stop(start + 8192, 60)
            model[-1].bias.fill_(2)
            assert stop(start + 16_384, 60)
        return start + 16_384

    monkeypatch.setattr(train, "GreedyCheck", lambda *args: Check())
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "train", phase)
    net = train.model(adaptive=True)
    train.adapt(SimpleNamespace(steps=699_999, rom=None), None, net, torch.device("cpu"))
    assert net[-1].bias.eq(1).all()
    output = capsys.readouterr().out
    assert "passed=False" in output and "total=699999" in output


@pytest.mark.parametrize("initial_peak,first_updates", [(7, 32), (32, 48)])
@pytest.mark.parametrize("post_peak,patience", [(15, 64), (32, 24)])
def test_repeated_recovery_before_first_check(monkeypatch, capsys, initial_peak, first_updates,
                                              post_peak, patience):
    class Check:
        groups = []
        steps = calls = 0
        fragile = False

        def passes(self, budget):
            self.steps += 500
            self.calls += 1
            return True

    check = Check()
    bursts = []
    net = train.model(adaptive=True)

    def phase(args, env, model, device, start, duration, lr, clip, entropy, stop):
        assert model is net and start + duration + check.steps <= args.steps
        if not start:
            return 131_072
        if env.n == 32:
            for i in range(1, first_updates + 1):
                wins = initial_peak if i == 1 else 7
                assert stop(start + 4096 * i, wins) == (i == first_updates)
            return start + 4096 * first_updates
        if entropy > 0:
            bursts.append(start)
            assert stop(start + 8192, 16)
            return start + 8192
        if len(bursts) == 1:
            if post_peak >= 32:
                start += 2048
                assert not stop(start, post_peak)
            for i in range(1, patience + 1):
                assert stop(start + 2048 * i, 15) == (i == patience)
            return start + 2048 * patience
        finish = start + (4096 if start % 4096 == 0 else 2048)
        assert stop(finish, 48)
        return finish

    monkeypatch.setattr(train, "GreedyCheck", lambda *args: check)
    monkeypatch.setattr(train, "Level", lambda stack, rom, n: SimpleNamespace(n=n, frames=0))
    monkeypatch.setattr(train, "train", phase)
    train.adapt(SimpleNamespace(steps=699_999, rom=None), None, net, torch.device("cpu"))
    assert len(bursts) == 2 and check.calls == 1
    assert capsys.readouterr().out.count("recover steps=") == 2


def test_adaptive_cli_stores_fixed_temperature_without_search(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", "--adaptive", "--seed", "60"])
    monkeypatch.setattr(train, "Level", lambda *args: None)
    monkeypatch.setattr(train, "evaluate", lambda *args: None)
    monkeypatch.setattr(train, "tune", lambda *args: pytest.fail("Unexpected tuning"))
    original = {}

    def record(args, stack, net, device):
        assert net.temperature == 1
        assert args.steps == 699_999
        original.update({k: v.cpu().clone() for k, v in net.state_dict().items()})

    monkeypatch.setattr(train, "adapt", record)
    train.main()
    restored = train.load_policy(tmp_path / "runs/level1-1-adaptive-v6-60.pt", "cpu")
    assert restored.temperature == .01
    torch.testing.assert_close(dict(restored.state_dict()), original, rtol=0, atol=0)


def test_adaptive_check_uses_all_real_reset_delays():
    args = SimpleNamespace(rom=require_rom(), seed=47)
    with ExitStack() as stack:
        check = train.GreedyCheck(stack, args, train.model(adaptive=True), torch.device("cpu"))
        check.rng.shuffle(check.seeds)
        delays = []
        for env, _, _ in check.groups:
            i = len(delays)
            env.reset(check.rng, seeds=check.seeds[i:i + env.n])
            delays.extend(env.delays)
        assert sorted(delays) == list(range(31))
        env = train.Level(stack, args.rom, 62)
        seeds = train.balanced_seeds(env, 7521)
        env.reset(check.rng, seeds=seeds)
        assert len(set(seeds)) == 62
        assert env.delays.tolist() == list(range(31)) * 2


@pytest.mark.parametrize("lose_pair", [False, True])
def test_certificate_bounds_disjoint_paths_and_ignores_padding(monkeypatch, lose_pair):
    class TwoMoves:
        n = 31

        def reset(self, rng, *, seeds):
            self.delays = seeds
            self.first = None
            self.obs = np.stack((seeds, np.zeros(self.n)), 1)
            return self.obs

        def step(self, actions):
            done = np.full(self.n, self.first is not None)
            win = done.copy()
            if self.first is None:
                self.first = actions.copy()
                self.obs[:, 1] = actions + 1
            elif lose_pair:
                win &= ~((actions == 1) & (self.first == 1))
            return self.obs, None, done, win

    def fake_policy(net, pixels):
        # Only one delay branches. A second non-greedy action is possible
        # only on the alternative path. Its probability is 0.1 * 0.2.
        delay, move = pixels.T
        other = (delay == 4) * ((move == 0) * .1 + (move == 2) * .2)
        return torch.distributions.Categorical(probs=torch.stack((1 - other, other), 1)), None

    monkeypatch.setattr(train, "policy", fake_policy)

    def verify(rounds):
        return train.certify(TwoMoves(), np.arange(31), None, "cpu", rounds)

    partial, n, steps, greedy = verify(2)
    assert (n, steps, greedy) == (32, 124, 31)
    assert partial[1, 4] == pytest.approx(.98)
    assert (partial[1].prod() ** 40) == pytest.approx(.98 ** 40)
    assert not partial[0].any()
    mass, n, steps, greedy = verify(3)
    assert (n, steps, greedy) == (33, 186, 31)
    assert mass[0, 4] == pytest.approx(.02 if lose_pair else 0)
    assert mass[1, 4] == pytest.approx(.98 if lose_pair else 1)
    assert np.allclose(mass.sum(0), 1)


@pytest.mark.parametrize("greedy,lower", [(31, .99), (31, .97), (30, .99)])
def test_verify_cli_requires_greedy_and_sampled_bound(monkeypatch, capsys, greedy, lower):
    monkeypatch.setattr(sys, "argv", ["train.py", "--eval", "--verify", "--policy", "example.pt"])
    monkeypatch.setattr(train, "load_policy", lambda *a: SimpleNamespace(adaptive=True, temperature=.01))
    monkeypatch.setattr(train, "Level", lambda *a: None)
    monkeypatch.setattr(train, "balanced_seeds", lambda *a: np.arange(31))
    mass = np.zeros((2, 31))
    mass[1] = lower ** (1 / 1240)
    monkeypatch.setattr(train, "certify", lambda *a: (mass, 31, 31, greedy))
    if greedy == 31 and lower >= .98:
        train.main()
        assert "verified=True" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit) as exc:
            train.main()
        assert exc.value.code == 1
        assert "verified=False" in capsys.readouterr().out
