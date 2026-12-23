"""Train a Level1-1 pixel policy with PPO, or evaluate a frozen checkpoint."""

import argparse
import heapq
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from env_supermariobrosnes_turbo_emu import EnvSuperMarioBrosNesTurboEmuVecEnv as Env


ADAPTIVE_CAP = 699_999


class Level:
    def __init__(self, stack, rom, n=1):
        self.env = Env(
            "SuperMarioBros-Nes-v0", state="Level1-1", rom_path=rom,
            use_restricted_actions="basic", frame_skip=4, frame_stack=4,
            obs_grayscale=True, obs_crop=(32, 0, 0, 0), obs_crop_mode="mask",
            maxpool_last_two=False, noop_reset_max=30, noop_reset_include_zero=True,
            num_envs=n, num_threads=min(n, 6), obs_copy="unsafe_view",
        )
        stack.callback(self.env.close)
        self.n, self.frames = n, 0
        self.lives, self.peak, self.t, self.last = np.zeros((4, n), dtype=np.int64)

    def reset(self, rng, mask=None, *, seeds=None):
        if mask is None:
            mask = np.ones(self.n, bool)
        if seeds is None:
            seeds = rng.integers(1, 2**32, self.n)
        obs, info = self.env.reset(seed=seeds.tolist(),
                                   options={"reset_mask": mask})
        self.delays = info["noop_reset_count"]
        self.frames += int(self.delays[mask].sum())
        self.lives[mask] = info["lives"][mask]
        self.peak[mask] = self.t[mask] = self.last[mask] = 0
        return obs

    def step(self, actions):
        obs, _, term, trunc, i = self.env.step(actions)
        self.frames += 4 * self.n
        died = i["lives"] < self.lives
        win = ~died & ((i["levelHi"] != 0) | (i["levelLo"] != 0))
        x = np.where(win, 0, 256 * i["xscrollHi"] + i["xscrollLo"])
        progress = np.maximum(0, x - self.peak)
        self.peak += progress
        np.copyto(self.last, self.t, where=progress > 0)
        self.t += 1
        done = win | died | term | trunc | (self.t - self.last >= 300) | (self.t >= 4500)
        return obs, progress - 25 * died - 0.001, done, win


def model(adaptive=False):
    # Feed-forward CNN with seven categorical logits and one value estimate.
    net = nn.Sequential(
        nn.Conv2d(4, 32, 8, 4), nn.ReLU(),
        nn.Conv2d(32, 32, 4, 2), nn.ReLU(),
        nn.Flatten(), nn.Linear(2592, 256), nn.ReLU(), nn.Linear(256, 8),
    )
    for layer in net:
        if hasattr(layer, "weight"):
            nn.init.orthogonal_(layer.weight, 1 if layer is net[-1] else np.sqrt(2))
            nn.init.zeros_(layer.bias)
    with torch.no_grad():
        net[-1].weight[:7].mul_(0.01)
    net.adaptive = adaptive
    net.temperature = 1.0
    return net


def policy(net, pixels, temperature=None):
    if temperature is None:
        temperature = getattr(net, "temperature", 1.0)
    x = pixels.float()
    out = net((x - 128) / 32 if getattr(net, "adaptive", False) else x / 64 - 2)
    logits = out[:, :7]
    if temperature != 1:
        logits = logits / temperature
    return Categorical(logits=logits, validate_args=False), out[:, 7]


def save_policy(net, path):
    state = net.state_dict()
    if getattr(net, "adaptive", False):
        state = dict(model=state, adaptive=True, temperature=net.temperature)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(state, tmp)
            tmp.close()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load_policy(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if "model" in state:
        adaptive, temperature = state["adaptive"], state.get("temperature", 1.0)
        state = state["model"]
    else:
        # Older adaptive checkpoints stored the inverse temperature as a log gain.
        gain = state.pop("log_gain", None)
        adaptive, temperature = gain is not None, 1.0 if gain is None else (-gain).exp().item()
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid checkpoint temperature")
    net = model(adaptive)
    net.load_state_dict(state)
    net.temperature = temperature
    return net.to(device).eval()


def advantages(rewards, discount, values, bootstrap, lam):
    adv = torch.empty_like(values)
    gae = 0
    for j in reversed(range(len(values))):
        gae = rewards[j] - values[j] + discount[j] * (bootstrap + lam * gae)
        adv[j], bootstrap = gae, values[j]
    return adv


def cuda_graph(fn, device):
    # Both functions read fixed-address buffers. CUDA replay draws fresh action noise.
    if device.type != "cuda":
        return fn
    graph = torch.cuda.CUDAGraph()
    warmup, result = 4, None

    def call():
        nonlocal warmup, result
        if warmup > 0:
            warmup -= 1
            return fn()
        if warmup == 0:
            with torch.cuda.graph(graph):
                result = fn()
            warmup -= 1
        graph.replay()
        return result

    return call


def train(args, env, net, device, start, duration, lr, clip, entropy,
          noise=0, epochs=5, failure_cost=0, stall_entropy=None, scale=60, gamma=0.975, *, stop=None):
    # Each stage keeps the network and starts fresh rollouts and Adam state.
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    faults = np.random.default_rng(args.seed + 182931 + start)
    n, t = env.n, 128
    cuda = device.type == "cuda"
    opt = torch.optim.Adam(net.parameters(), lr=lr, fused=cuda, capturable=cuda)
    screens = env.reset(rng)
    obs = torch.empty((t, n, 4, 84, 84), dtype=torch.uint8, device=device)
    actions = torch.empty((t, n), dtype=torch.long, device=device)
    logp, values = torch.empty((2, t, n), device=device)
    rewards, alive = np.empty((2, t, n), np.float32)
    wins = deque(maxlen=100)
    episodes = clears = 0
    budget = start + duration
    if not start:
        scale, gamma = 25, 0.94
    idx = torch.empty(256, dtype=torch.long, device=device)
    adv, returns = torch.empty_like(values), torch.empty(n * t, device=device)
    pixels = torch.empty_like(obs[0])
    stalled = torch.empty_like(values)

    def act():
        dist, value = policy(net, pixels)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def update():
        dist, value = policy(net, obs.flatten(0, 1)[idx])
        ratio = (dist.log_prob(actions.flatten()[idx]) - logp.flatten()[idx]).exp()
        a = adv.flatten()[idx]
        a = (a - a.mean()) / (a.std() + 1e-8)
        pg = -torch.minimum(a * ratio, a * ratio.clamp(1 - clip, 1 + clip)).mean()
        vf = (value - returns[idx]).square().mean()
        bonus = entropy
        if stall_entropy is not None:
            bonus += (stall_entropy - entropy) * stalled.flatten()[idx]
        loss = pg + 0.5 * vf - (bonus * dist.entropy()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()

    act, update = cuda_graph(act, device), cuda_graph(update, device)
    for steps in range(start + n * t, budget + 1, n * t):
        with torch.no_grad():
            for j in range(t):
                pixels.copy_(torch.from_numpy(screens))
                obs[j].copy_(pixels)
                actions[j], logp[j], values[j] = act()
                # PPO scores the sampled command. Only the emulator sees the fault.
                command = actions[j].cpu().numpy()
                screens, r, done, win = env.step(perturb(command, noise, faults) if noise else command)
                rewards[j], alive[j] = (r - failure_cost * (done & ~win)) / scale, ~done
                if done.any():
                    wins.extend(win[done].tolist())
                    episodes += int(done.sum())
                    clears += int(win.sum())
                    screens = env.reset(rng, done)
            _, bootstrap = policy(net, torch.as_tensor(screens, device=device))
            if stall_entropy is not None:
                stalled.copy_(torch.as_tensor(rewards <= 0, device=device))
            discount = gamma * torch.as_tensor(alive, device=device)
            adv.copy_(advantages(torch.as_tensor(rewards, device=device), discount,
                                 values, bootstrap, 0.98))
            returns.copy_((adv + values).flatten())

        for _ in range(epochs):
            for batch in torch.randperm(n * t, device=device).split(256):
                idx.copy_(batch)
                update()
        finished = stop is not None and stop(steps, sum(wins))
        if finished or steps == budget or (steps - start) % (n * t * 8) == 0:
            print(f"{steps=} frames={env.frames} {clears=}/{episodes} "
                  f"recent={sum(wins)}/{len(wins)}", flush=True)
        if finished:
            break
    if not getattr(net, "adaptive", False):
        save_policy(net, args.policy)
    return steps


class GreedyCheck:
    """Check every delay and close alternatives. Charge even padded steps."""

    def __init__(self, stack, args, net, device):
        self.steps = self.calls = 0
        self.failed = None
        self.fragile = self.paired = False
        self.rng = np.random.default_rng(args.seed + 73743)
        self.groups = []
        for n in (2, 6, 23):
            env = Level(stack, args.rom, n)
            pixels = torch.empty((n, 4, 84, 84), dtype=torch.uint8, device=device)

            def ranked(x=pixels):
                logits = policy(net, x)[0].logits
                best = logits.argmax(1, keepdim=True)
                scores = logits.gather(1, best)
                second, other = logits.scatter(1, best, -torch.inf).max(1, keepdim=True)
                return torch.cat((best, other, scores - second), 1)

            act = cuda_graph(ranked, device)
            self.groups.append((env, pixels, act))
        starts = {}
        while len(starts) < 31:
            seeds = self.rng.integers(1, 2**32, env.n)
            env.reset(self.rng, seeds=seeds)
            starts.update(zip(env.delays, seeds))
        self.seeds = np.array(list(starts.values()))

    @torch.no_grad()
    def passes(self, budget):
        # Evaluate small groups first so weak candidates fail cheaply.
        self.calls += 1
        self.fragile = self.paired = False
        self.rng.shuffle(self.seeds)
        # Recheck the last failed delay first, keeping all 31 in the panel.
        if self.failed is not None:
            i = np.flatnonzero(self.seeds == self.failed)[0]
            self.seeds[[0, i]] = self.seeds[[i, 0]]
        # First require a greedy clear on every delay. Collect close alternatives.
        probes, pairs = [], []

        def play(group, starts, turns=None, follow=None):
            env, pixels, act = group
            obs = env.reset(self.rng, seeds=starts)
            active = np.arange(env.n) < (env.n if turns is None else len(turns))
            turn = 0
            first_gap = np.full(env.n, np.inf)
            while active.any():
                if self.steps + env.n > budget:
                    return False
                pixels.copy_(torch.from_numpy(obs))
                best, other, gap = act().cpu().numpy().T
                actions = best.astype(np.int64)
                if turns is None:
                    for lane in np.flatnonzero(active & (gap <= 0.08)):
                        probes.append((starts[lane], turn))
                else:
                    if follow is None:
                        # Two second choices may be safe individually but lose together.
                        for lane in np.flatnonzero(active & (first_gap + gap <= 0.08)):
                            pairs.append((starts[lane], turns[lane], turn))
                        swap = np.flatnonzero(turns == turn)
                        first_gap[swap] = gap[swap]
                    else:
                        swap = np.flatnonzero((turns == turn) | (follow == turn))
                    actions[swap] = other[swap]
                obs, _, done, win = env.step(actions)
                self.steps += env.n
                turn += 1
                if (active & done & ~win).any():
                    self.failed = starts[np.argmax(active & done & ~win)]
                    return False
                active &= ~done
                if active.any() and done.any():
                    obs = env.reset(self.rng, done)
            return True

        offset = 0
        for group in self.groups:
            n = group[0].n
            if not play(group, self.seeds[offset:offset + n]):
                return False
            offset += n
        # Each extra episode starts fresh. Try the runner-up once, then play greedily.
        if probes:
            print(f"probes={len(probes)} check_steps={self.steps}", flush=True)
            group = self.groups[1]
            n = group[0].n
            for cases in (probes, pairs):
                for i in range(0, len(cases), n):
                    seeds, *turns = np.array(cases[i:i + n]).T
                    if not play(group, np.resize(seeds, n), *turns):
                        self.fragile = True
                        self.paired = cases is pairs
                        return False
        return True


def adapt(args, stack, net, device):
    # Checks guide phase changes and weight selection. Only fresh rollouts enter PPO.
    cap = min(args.steps, ADAPTIVE_CAP)
    opening = Level(stack, args.rom, 16)
    start = train(args, opening, net, device, 0, min(cap, 212_992) // 2048 * 2048,
                  4e-4, 0.2, 0.003, stop=lambda _, wins: wins >= 8)
    duration = (cap - start) // 4096 * 4096
    if duration < 4096:
        print(f"adaptive passed=False steps={start} checks=0 check_steps=0 total={start} check_frames=0")
        return
    check = GreedyCheck(stack, args, net, device)
    passed = False
    dry = peak = 0
    best = None

    def stop(steps, wins):
        nonlocal passed, dry, peak, best
        # Keep network weights only. Recovery always starts fresh episodes.
        if wins > peak:
            peak, best = wins, deepcopy(net.state_dict())
        minimum, patience = (24, 8) if check.calls else (1, 32)
        dry = 0 if wins >= minimum else dry + 1
        if wins >= 48 and (wins >= 60 or (steps - start) % 8192 == 0):
            passed = check.passes(cap - steps)
        slow = not check.calls and (
            (steps - start >= 131_072 and peak < 8)
            or (steps - start >= 196_608 and wins < 16)
        )
        return (passed or check.fragile or slow or dry >= patience or check.calls >= 12
                or steps + check.steps + 4096 > cap)

    def next_env(previous, n):
        env = Level(stack, args.rom, n)
        env.frames = previous.frames
        return env

    current = next_env(opening, 32)
    steps = train(args, current, net, device, start, duration, 2e-4, 0.15, -0.085, stop=stop)

    def stop_final(steps, wins, threshold=48):
        nonlocal passed
        if wins >= threshold and (steps - start) % 4096 == 0:
            passed = check.passes(cap - steps)
        return passed or check.fragile or steps + check.steps + 2048 > cap

    remaining = cap - steps - check.steps
    if not passed and not check.fragile and remaining >= 16_384:
        current = next_env(current, 16)
        if check.calls >= 12:
            # Sharpen a policy that clears in training but fails greedy checks.
            print(f"restart {steps=} check_steps={check.steps}", flush=True)
            restart = steps

            def stop_retry(steps, wins):
                elapsed = steps - restart
                return (stop_final(steps, wins, 32) or elapsed >= 98_304
                        or (elapsed >= 49_152 and wins < 16))

            steps = train(args, current, net, device, steps, remaining, 5e-5, 0.15, -0.12, stop=stop_retry)
            remaining = cap - steps - check.steps

        if not passed and not check.fragile and remaining >= 16_384 and peak >= 8:
            print(f"restore {steps=} {peak=}", flush=True)
            net.load_state_dict(best)

        # Reopen exploration whenever refinement stalls again.
        while not passed and not check.fragile and remaining >= 16_384:
            print(f"recover {steps=} check_steps={check.steps}", flush=True)
            burst = min(65_536, remaining) // 2048 * 2048
            steps = train(args, current, net, device, steps, burst, 4e-4, 0.2, 0.01,
                          stop=lambda _, wins: wins >= 16)
            remaining = cap - steps - check.steps
            dry = peak = 0

            def stop_recovery(steps, wins):
                nonlocal dry, peak
                peak = max(peak, wins)
                dry = 0 if wins >= 16 else dry + 1
                return stop_final(steps, wins) or dry >= (24 if peak >= 32 else 64)

            if remaining >= 2048:
                steps = train(args, current, net, device, steps, remaining, 2e-4, 0.15, -0.085, stop=stop_recovery)
                remaining = cap - steps - check.steps

    # Preserve the greedy solution with smaller updates after a lost alternative.
    remaining = cap - steps - check.steps
    if check.fragile and remaining >= 2048:
        print(f"stabilize {steps=} check_steps={check.steps}", flush=True)
        current = next_env(current, 16)
        begin = steps
        fallback = deepcopy(net.state_dict())

        def stop_stable(steps, wins):
            nonlocal passed, fallback
            if wins >= 16 and (steps - begin) % 8192 == 0:
                passed = check.passes(cap - steps)
                if check.fragile:
                    fallback = deepcopy(net.state_dict())
            return passed or steps + check.steps + 2048 > cap

        steps = train(args, current, net, device, steps, remaining, 2e-5, 0.15, -0.15, stop=stop_stable)
        if not passed:
            # Keep the last greedy success if stabilization runs out of budget.
            net.load_state_dict(fallback)
            print("fallback=greedy", flush=True)
    print(f"adaptive {passed=} {steps=} checks={check.calls} check_steps={check.steps} "
          f"total={steps + check.steps} check_frames={sum(e.frames for e, _, _ in check.groups)}",
          flush=True)


def perturb(actions, probability, rng):
    # Each nonzero offset modulo seven maps to a different basic action.
    hit = rng.random(actions.shape) < probability
    return (actions + hit * rng.integers(1, 7, actions.shape)) % 7


def balanced_seeds(env, seed):
    """Choose equally many distinct reset seeds per delay, shared across evaluations."""
    rng = np.random.default_rng(seed)
    starts = [set() for _ in range(31)]
    while min(map(len, starts)) < env.n // 31:
        seeds = rng.integers(1, 2**32, env.n)
        env.reset(rng, seeds=seeds)
        for delay, value in zip(env.delays, seeds):
            starts[delay].add(int(value))
    return np.array([sorted(group)[:env.n // 31] for group in starts]).T.flatten()


@torch.inference_mode()
def sample_panel(env, starts, net, device, seed, temperature, fail_fast=False):
    """Score only the first episode per lane, with matched action draws."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    obs = env.reset(rng, seeds=starts)
    active = np.ones(env.n, bool)
    clears = np.zeros(env.n, bool)
    steps = 0
    while active.any():
        dist, _ = policy(net, torch.as_tensor(obs, device=device), temperature)
        obs, _, done, win = env.step(dist.sample().cpu().numpy())
        steps += int(active.sum())
        clears |= active & win
        active &= ~done
        if fail_fast and (~active & ~clears).any():
            return None, steps
        if active.any() and done.any():
            obs = env.reset(rng, done)
    return clears, steps


@torch.inference_mode()
def certify(env, starts, net, device, rounds=16):
    """Expand high-probability prefixes. Unseen trajectories contribute zero."""
    if env.n != 31 or rounds < 1:
        raise ValueError("Need one lane per delay and at least one round")
    rng = np.random.default_rng(42)
    queue = [(-1., i, b'') for i in range(31)]
    mass = np.zeros((2, 31))
    count = steps = 0
    for batch in range(rounds):
        cases = [heapq.heappop(queue) for _ in range(min(env.n, len(queue)))]
        if not cases:
            break
        indices = np.resize([d for _, d, _ in cases], env.n)
        obs = env.reset(rng, seeds=starts[indices])
        if not np.array_equal(env.delays, indices):
            raise ValueError("Unexpected reset delay")
        active = np.arange(env.n) < len(cases)
        length = max(len(p) for _, _, p in cases)
        forced = np.full((length, env.n), -1, np.int64)
        expected = {}
        for i, (neg_prob, _, prefix) in enumerate(cases):
            expected.setdefault(len(prefix), []).append((i, -neg_prob))
            forced[:len(prefix), i] = np.frombuffer(prefix, np.uint8)
        weight = active.astype(float)
        path = np.empty((4500, env.n), np.uint8)
        t = 0
        while active.any():
            dist, _ = policy(net, torch.as_tensor(obs, device=device))
            probs = dist.probs.cpu().numpy().astype(float)
            probs /= probs.sum(1, keepdims=True)
            fixed = forced[t] >= 0 if t < length else np.zeros(env.n, bool)
            actions = dist.logits.argmax(1).cpu().numpy()
            if t < length:
                actions[fixed] = forced[t, fixed]
            path[t] = actions
            # The first differing action partitions each prefix into disjoint subtrees.
            # Discount each step slightly to leave room for floating-point rounding.
            branch = (1 - 1e-12) * probs * weight[:, None]
            weight = branch[np.arange(env.n), actions]
            for i, prob in expected.get(t + 1, ()):
                if not np.isclose(weight[i], prob, rtol=1e-7, atol=1e-15):
                    raise ValueError("Replayed action probability changed")
            branch[np.arange(env.n), actions] = 0
            branch[fixed] = 0
            for i, a in zip(*np.where(branch >= 1e-9)):
                heapq.heappush(queue, (-branch[i, a], indices[i], path[:t, i].tobytes() + bytes([a])))
            obs, _, done, win = env.step(actions)
            steps += env.n
            t += 1
            ended = active & done
            np.add.at(mass, (win[ended].astype(int), indices[ended]), weight[ended])
            count += int(ended.sum())
            weight[done] = 0
            active &= ~done
            if active.any() and done.any():
                obs = env.reset(rng, done)
        if np.any(mass.sum(0) > 1):
            raise ValueError("Path probabilities exceed one")
        if batch == 0:
            greedy = int(np.count_nonzero(mass[1]))
        if mass[1].prod()**40 >= .98 or (1 - mass[0]).prod()**40 < .98:
            break
    return mass, count, steps, greedy


def tune(paths, env, device, seed):
    nets = [load_policy(path, device) for path in paths]
    if not all(net.adaptive for net in nets):
        raise ValueError("Temperature tuning requires adaptive policies")
    starts = balanced_seeds(env, seed)
    for t in (1., .3, .1, .03, .01, .003, .001, .0003, .0001, .00003, .00001):
        for path, net in zip(paths, nets):
            clears, steps = sample_panel(env, starts, net, device, seed, t, fail_fast=True)
            print(f"tune {path} temperature={t:g} passed={clears is not None} "
                  f"{steps=} frames={env.frames}", flush=True)
            if clears is None:
                break
        else:
            for path, net in zip(paths, nets):
                net.temperature = t
                save_policy(net, path)
            print(f"temperature={t:g} clears={env.n * len(nets)}/{env.n * len(nets)}")
            return t
    raise RuntimeError("No shared temperature passed. Checkpoints unchanged.")


@torch.inference_mode()
def evaluate(args, envs, net, device):
    rng = np.random.default_rng(args.seed)
    faults = np.random.default_rng(args.seed + 101)
    before = sum(e.frames for e in envs)
    wins = steps = errors = 0
    for _ in range(args.repeats):
        seen, screens = set(), []
        for e in envs:
            while True:
                obs = e.reset(rng)[0]
                if e.delays[0] not in seen:
                    break
            seen.add(e.delays[0])
            screens.append(obs)
        active = envs
        while active:
            dist, _ = policy(net, torch.as_tensor(np.stack(screens), device=device))
            actions = dist.sample() if args.sample else dist.logits.argmax(1)
            steps += len(active)
            commands = actions.cpu().numpy()
            if args.action_error:
                executed = perturb(commands, args.action_error, faults)
                errors += np.count_nonzero(executed != commands)
                commands = executed
            remaining, screens = [], []
            for e, a in zip(active, commands):
                frame, _, done, win = e.step(np.array([a]))
                wins += int(win[0])
                if not done:
                    remaining.append(e)
                    screens.append(frame[0])
            active = remaining
    frames = sum(e.frames for e in envs) - before
    detail = f" errors={errors}" if args.action_error else ""
    print(f"eval clears={wins}/{len(envs) * args.repeats} {steps=} {frames=}{detail}")
    return wins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--adaptive", action="store_true", help="Switch PPO phases based on clear rates")
    p.add_argument("--noisy", action="store_true", help="Use experimental error training and its checkpoint")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--verify", action="store_true", help="Check greedy play and bound sampled panel success")
    p.add_argument("--sample", action="store_true", help="Sample actions during evaluation")
    p.add_argument("--temperature", type=float, help="Override the saved sampling temperature")
    p.add_argument("--tune", nargs="+", type=Path, help="Save a shared temperature in adaptive checkpoints")
    p.add_argument("--action-error", type=float, default=0, help="Evaluation probability of a different random action")
    p.add_argument("--seed", type=int)
    p.add_argument("--steps", type=int, help="Cap total decisions, including any polish")
    p.add_argument("--repeats", type=int, help="Episodes per delay (40 for tuning, otherwise 1)")
    p.add_argument("--polish", type=int, default=0, help="Extra low-entropy PPO updates (4096 decisions each)")
    args = p.parse_args()
    if args.verify and (not args.eval or args.sample or args.tune or args.action_error
                        or args.repeats is not None or args.temperature is not None):
        p.error("--verify needs --eval and uses a fixed clean panel at the saved temperature")
    if args.tune and (args.eval or args.policy or args.noisy or args.adaptive or args.steps is not None
                      or args.sample or args.polish or args.temperature is not None or args.action_error):
        p.error("--tune accepts only --seed, --repeats and --rom")
    if args.repeats is None:
        args.repeats = 40 if args.tune else 1
    if args.seed is None:
        args.seed = 41 if args.adaptive else 17
    if args.adaptive and (args.noisy or args.polish):
        p.error("--adaptive cannot be combined with --noisy or --polish")
    if args.adaptive and args.policy is None:
        args.policy = Path(f"runs/level1-1-adaptive-v6-{args.seed}.pt")
    if args.policy is None:
        args.policy = Path("runs/level1-1-noisy.pt" if args.noisy else "runs/level1-1.pt")
    if args.noisy and args.polish:
        p.error("--polish is only for the clean schedule")
    if args.polish < 0 or (args.eval and args.polish):
        p.error("--polish requires a nonnegative training update count")
    if not 0 <= args.action_error <= 1:
        p.error("--action-error must be between 0 and 1")
    if not args.eval and not args.tune and (args.sample or args.repeats != 1 or args.action_error):
        p.error("--sample and --action-error require --eval, --repeats requires --eval or --tune")
    if args.temperature is not None and (not args.sample or not np.isfinite(args.temperature)
                                         or args.temperature <= 0):
        p.error("--temperature needs --eval --sample and a finite positive value")
    # Lanes, decisions, learning rate, PPO clip, entropy coefficient.
    phases = [
        (16, 122_880, 4e-4, 0.2, 0.003),
        (32, 98_304, 1.5e-4, 0.14, -0.1),
        (32, 53_248, 8e-5, 0.12, -3.0),
    ]
    if args.noisy:
        # Optional columns are error rate, epochs, failure cost, stall entropy, scale and gamma.
        phases[1:] = [
            (32, 32_768, 1.5e-4, 0.14, -0.1),
            (16, 147_456, 1.6e-4, 0.15, -0.04, 0.015),
            (16, 57_344, 1e-4, 0.12, -0.15, 0.016, 6, 100, None, 80, 0.985),
            (32, 36_864, 8e-5, 0.12, -2.0, 0.01, 10, 0, 0.025),
        ]
    if args.polish:
        phases.append((32, 4096 * args.polish, 2e-5, 0.1, -0.75))
    planned = sum(phase[1] for phase in phases)
    if args.steps is None:
        args.steps = ADAPTIVE_CAP if args.adaptive else planned
    if args.polish and args.steps < planned:
        p.error(f"--steps must be at least {planned} to fit the requested polish updates")
    if args.repeats < 1 or args.steps < 2048:
        p.error("Need positive repeats and at least 2048 training steps")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with ExitStack() as stack:
        if args.tune:
            env = Level(stack, args.rom, 31 * args.repeats)
            tune(args.tune, env, device, args.seed)
            return
        if args.eval:
            net = load_policy(args.policy, device)
            if args.verify:
                if not net.adaptive or net.temperature != .01:
                    p.error("--verify requires an adaptive checkpoint at T=0.01")
                env = Level(stack, args.rom, 31)
                mass, episodes, steps, greedy = certify(env, balanced_seeds(env, args.seed), net, device)
                lower, upper = mass[1].prod() ** 40, (1 - mass[0]).prod() ** 40
                verified = bool(greedy == 31 and lower >= .98)
                print(f"{verified=} {greedy=}/31 panel_lower={lower:.10f} panel_upper={upper:.10f} "
                      f"{episodes=} {steps=}")
                if not verified:
                    raise SystemExit(1)
                return
            net.temperature = (args.temperature or net.temperature) if args.sample else 1.0
            if args.sample:
                print(f"temperature={net.temperature:g}")
                if net.adaptive and not args.action_error and args.repeats <= 40:
                    env = Level(stack, args.rom, 31 * args.repeats)
                    starts = balanced_seeds(env, args.seed)
                    clears, steps = sample_panel(env, starts, net, device, args.seed, net.temperature)
                    print(f"eval clears={clears.sum()}/{env.n} zero={clears[::31].sum()}/{args.repeats} "
                          f"{steps=} frames={env.frames}")
                    return
        envs = [Level(stack, args.rom) for _ in range(31)]
        if args.eval:
            evaluate(args, envs, net, device)
            return
        net = (model(adaptive=True) if args.adaptive else model()).to(device)
        args.policy.parent.mkdir(parents=True, exist_ok=True)
        if args.adaptive:
            adapt(args, stack, net, device)
            net.temperature = 0.01
            save_policy(net, args.policy)
            evaluate(args, envs, net, device)
            return
        steps = frames = 0
        for n, duration, *params in phases:
            rollout = n * 128
            duration = min(duration, (args.steps - steps) // rollout * rollout)
            if not duration:
                break
            env = Level(stack, args.rom, n)
            env.frames = frames
            train(args, env, net, device, steps, duration, *params)
            steps += duration
            frames = env.frames
        evaluate(args, envs, net, device)


if __name__ == "__main__":
    main()
