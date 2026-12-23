"""Golden rollouts: a seeded rollout of each env class, compared with a stored copy in test/golden/.

They fail when the same settings produce different observations, rewards, logs or motion, so a
refactor that must not change behaviour (or a simulator upgrade) is checked end to end. They show
that something changed, not that the new behaviour is wrong or the old one right: the other tests
do that. After an intended change, rewrite the files on purpose and say why in the commit:

    python -m pytest source/CrazyPlayGround/test/test_golden.py --update-golden

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_golden.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import pathlib  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sim_helpers import AttTrackingEnvCfg, RateHoveringEnvCfg, make_env  # noqa: E402

pytestmark = pytest.mark.golden

GOLDEN_DIR = pathlib.Path(__file__).parent / "golden"
NUM_ENVS, STEPS, RESET_STEP = 8, 60, 30  # env 0 is reset by a timeout at RESET_STEP
ACTION_SCALE = 0.2  # small commands: the drones stay upright, so small PhysX differences stay small
# first observation: computed from the spawn state, no physics step yet
ATOL_EXACT = 1e-5
# everything after a physics step
ATOL_PHYSX, RTOL_PHYSX = 1e-3, 1e-3

ALL_KNOBS = dict(
    obs_input_hist=3,
    action_input_hist=2,
    action_latency_steps=2,
    action_rate_reward_scale=-0.1,
    add_noise=True,
    noise_corr=0.5,
    noise_bias_std=0.02,
    wind_force_range=(0.01, 0.03),
    thrust_scale_range=(0.9, 1.1),
    torque_scale_range=(0.9, 1.1),
    distance_reward_curriculum_ratio=0.5,
    total_steps=100,
)
CASES = [
    pytest.param(RateHoveringEnvCfg, {}, id="rate_hovering"),
    pytest.param(AttTrackingEnvCfg, {}, id="att_tracking"),
    pytest.param(RateHoveringEnvCfg, ALL_KNOBS, id="rate_hovering_all_knobs"),
]


def rollout(cfg_cls, knobs) -> dict[str, torch.Tensor]:
    """Seeded rollout of ``STEPS`` policy steps on ``NUM_ENVS`` envs, every result on the CPU."""
    torch.manual_seed(0)
    env = make_env(cfg_cls, num_envs=NUM_ENVS, seed=0, **knobs)
    try:
        # the actions come from their own generator, so they don't depend on how many draws the env makes
        gen = torch.Generator().manual_seed(0)
        actions = (2 * torch.rand(STEPS, NUM_ENVS, env.cfg.action_space, generator=gen) - 1) * ACTION_SCALE
        obs, _ = env.reset()
        env.episode_length_buf[:] = 0  # the full reset randomises it; only the forced reset below happens
        obs_seq, reward_seq, log = [obs["policy"]], [], {}
        for t in range(STEPS):
            if t == RESET_STEP:
                env.episode_length_buf[0] = env.max_episode_length - 1
            obs, reward, *_ = env.step(actions[t].to(env.device))
            obs_seq.append(obs["policy"])
            reward_seq.append(reward)
            if t == RESET_STEP:
                assert env.reset_buf.tolist() == [True] + [False] * (NUM_ENVS - 1)
                log = {k: v.detach().float().cpu() for k, v in env.extras["log"].items()}
        return {
            "obs": torch.stack(obs_seq).cpu(),         # (STEPS + 1, N, D)
            "reward": torch.stack(reward_seq).cpu(),   # (STEPS, N)
            "pos": (env._robot.data.root_pos_w.torch - env.scene.env_origins).cpu(),  # (N, 3) final, env frame, m
            "log": log,                                # extras["log"] after the forced reset
        }
    finally:
        env.close()


@pytest.mark.parametrize("cfg_cls, knobs", CASES)
def test_golden(cfg_cls, knobs, update_golden, request):
    path = GOLDEN_DIR / f"{request.node.callspec.id}.pt"
    result = rollout(cfg_cls, knobs)
    if update_golden:
        GOLDEN_DIR.mkdir(exist_ok=True)
        torch.save(result, path)
        pytest.skip(f"rewrote {path.name}")
    if not path.exists():
        pytest.fail(f"no {path.name}: record it with --update-golden on the reference code")
    golden = torch.load(path)

    torch.testing.assert_close(result["obs"][0], golden["obs"][0], atol=ATOL_EXACT, rtol=0.0)
    physx = dict(atol=ATOL_PHYSX, rtol=RTOL_PHYSX)
    for t in range(1, STEPS + 1):  # step by step, so a failure names the first step that differs
        torch.testing.assert_close(result["obs"][t], golden["obs"][t], **physx, msg=lambda m, t=t: f"obs, step {t}: {m}")
        torch.testing.assert_close(result["reward"][t - 1], golden["reward"][t - 1], **physx, msg=lambda m, t=t: f"reward, step {t}: {m}")
    torch.testing.assert_close(result["pos"], golden["pos"], **physx)
    assert result["log"].keys() == golden["log"].keys()
    for key in golden["log"]:
        torch.testing.assert_close(result["log"][key], golden["log"][key], **physx, msg=lambda m, k=key: f"log {k}: {m}")
