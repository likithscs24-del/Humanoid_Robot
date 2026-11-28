"""Start a run from a checkpoint whose network has fewer inputs.

Used to go from Robotis-OP3-Flat (actor 47 inputs) to Robotis-OP3-Skills (actor 50:
the same 47 plus a 3-value lift command appended at the end).

  * tensors with the same shape are copied
  * first-layer weights / normaliser stats with a larger input size get the old values in
    the first columns; new input columns start at weight 0 (so the policy initially
    behaves exactly like the old one), new normaliser entries at mean 0 / var 1
  * the optimiser state is not copied (Adam restarts); the iteration counter is
"""

from __future__ import annotations

import torch


def _pad(name: str, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
  if new.shape == old.shape:
    return old
  if (old.dim() == new.dim() and old.shape[:-1] == new.shape[:-1]
      and old.shape[-1] < new.shape[-1]):
    out = new.clone()
    if name.endswith(("_var", "_std")):
      out.fill_(1.0)
    else:  # weights, means
      out.zero_()
    out[..., : old.shape[-1]] = old
    return out
  raise ValueError(f"cannot map {name}: checkpoint {tuple(old.shape)} -> model {tuple(new.shape)}")


def warm_start(runner, path: str, device: str = "cpu") -> None:
  ck = torch.load(path, weights_only=False, map_location=device)
  report = []
  for key, model in (("actor_state_dict", runner.alg._raw_actor),
                     ("critic_state_dict", runner.alg._raw_critic)):
    state = model.state_dict()
    old = ck[key]
    for name, t_new in state.items():
      if name not in old:
        report.append(f"  {key[:-11]}.{name}: not in checkpoint, kept fresh")
        continue
      t = _pad(name, t_new, old[name].to(t_new.device))
      if t.shape != old[name].shape:
        report.append(f"  {key[:-11]}.{name}: {tuple(old[name].shape)} -> {tuple(t.shape)}")
      state[name] = t
    model.load_state_dict(state)
  runner.current_learning_iteration = int(ck.get("iter", 0))
  print(f"[INFO] Warm start from {path} (iteration {runner.current_learning_iteration})")
  for line in report:
    print(line)