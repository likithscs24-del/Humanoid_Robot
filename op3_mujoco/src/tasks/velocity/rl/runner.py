"""Runner that also exports policy.onnx next to every checkpoint (for deployment)."""

import os
from pathlib import Path

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_dir = str(Path(path).parent)
    filename = "policy.onnx"
    try:
      self.export_policy_to_onnx(policy_dir, filename)
      metadata = get_base_metadata(self.env.unwrapped, "local")
      attach_metadata_to_onnx(os.path.join(policy_dir, filename), metadata)
    except Exception as e:  # onnx export is optional; never lose a checkpoint over it
      print(f"[WARN] ONNX export failed: {e}")
