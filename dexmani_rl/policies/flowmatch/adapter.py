"""FlowMatch execution for RL training and evaluation."""

import torch

from ...envs.action_transform import joint_limits, joint_targets


def policy_dimensions(policy):
    """Flattened widths of the RL state, full-horizon noise and execution window."""
    joint_dim = policy.normalization_dims.get("joint_state")
    if type(joint_dim) is not int or joint_dim <= 0:
        raise ValueError("FlowMatch policy requires a positive joint_state dimension")
    return (policy.n_obs_steps * (policy.obs_encoder.out_dim + joint_dim),
            policy.horizon * policy.action_dim,
            policy.n_action_steps * policy.action_dim)


class FlowMatchAdapter:
    """Encode observations and execute FlowMatch windows within robot joint limits."""

    def __init__(self, policy, cfg, limits, decode_batch=64):
        self.policy = policy
        self.device = next(policy.parameters()).device
        inference_steps = cfg['eval']['inference_steps']
        if inference_steps is not None and (type(inference_steps) is not int or inference_steps <= 0):
            raise ValueError("inference_steps must be a positive integer")
        if type(decode_batch) is not int or decode_batch <= 0:
            raise ValueError("decode_batch must be a positive integer")
        self.inference_steps = inference_steps
        self.decode_batch = decode_batch
        self.normalizer = policy.normalizer['action']
        self.limits = joint_limits(limits, policy.action_dim, self.device)
        self.state_dim, self.noise_dim, self.action_dim = policy_dimensions(policy)

    @torch.no_grad()
    def encode(self, observation):
        context = self.policy.encode_observations(observation)
        frames = context.unflatten(1, (self.policy.n_obs_steps, -1))
        if frames.shape[2] < 2:
            raise ValueError("FlowMatch context must contain spatial tokens and a joint-state token")
        joint = observation["joint_state"]
        if "joint_state" in self.policy.normalizer.fields:
            joint = self.policy.normalizer["joint_state"].normalize(joint)
        if joint.shape[1:] != (self.policy.n_obs_steps, self.policy.normalization_dims["joint_state"]):
            raise ValueError("joint_state shape does not match the FlowMatch policy configuration")
        state = torch.cat((frames[:, :, :-1].mean(2), joint), dim=-1).flatten(1)
        return context, state

    @torch.no_grad()
    def decode(self, context, noise):
        expected = self.policy.horizon * self.policy.action_dim
        if noise.shape not in ((len(context), expected), (len(context), self.policy.horizon, self.policy.action_dim)):
            raise ValueError(f"Expected full-horizon FlowMatch noise with {expected} values per sample, got {tuple(noise.shape)}")
        chunks = []
        for context_batch, noise_batch in zip(context.split(self.decode_batch), noise.split(self.decode_batch)):
            initial_noise = noise_batch.reshape(-1, self.policy.horizon, self.policy.action_dim)
            prediction = self.policy.decode_condition(context_batch, initial_noise, self.inference_steps)
            chunks.append(prediction[:, :self.policy.n_action_steps])
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def decode_joint_targets(self, context, noise, residual=None):
        """Requested and limit-clamped joint positions in radians, both [B, K, D]."""
        window = self.decode(context, noise)
        if residual is not None:
            window = window + residual.reshape_as(window)
        return joint_targets(window, self.normalizer, self.limits)

    @torch.no_grad()
    def physical_execution_window(self, normalized):
        """Select future joint targets and measure clipping on the execution window."""
        start = self.policy.n_obs_steps - 1
        window = normalized[:, start:start + self.policy.n_action_steps]
        physical, clipped = joint_targets(window, self.normalizer, self.limits)
        return clipped, (physical != clipped).float().mean()

    def bounded_physical(self, window):
        return joint_targets(window, self.normalizer, self.limits)[1]

    @torch.no_grad()
    def predict(self, observation, *, noise=None, generator=None):
        """Sample BC joint targets in radians, shaped [batch, execution steps, joints]."""
        context = self.policy.encode_observations(observation)
        if noise is None:
            noise = torch.randn(len(context), self.noise_dim, device=context.device,
                                dtype=context.dtype, generator=generator)
        return self.bounded_physical(self.decode(context, noise))
