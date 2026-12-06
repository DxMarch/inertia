import gymnasium as gym

gym.register(
    id="f1tenth-v0",
    entry_point="inertia.racesim.base.f1tenth_gym.envs:F110Env",
)
