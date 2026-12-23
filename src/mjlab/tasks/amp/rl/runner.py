"""Export only the deployable velocity actor, with its control timing."""

import wandb
from rsl_rl.utils import WandbLogWriter

from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.rl.runner import MjlabOnPolicyRunner


class AmpOnPolicyRunner(MjlabOnPolicyRunner):
  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    """Resume on the local worker's device, including GPU-to-CPU transfers."""
    return super().load(path, load_cfg, strict, map_location or self.device)

  def _get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
    env = self.env.unwrapped
    metadata = get_base_metadata(env, run_name)
    metadata.update(control_frequency=1 / env.step_dt, simulation_dt=env.physics_dt)
    return metadata

  def save(self, path: str, infos=None) -> None:
    super().save(path, infos)
    policy_dir, filename, onnx_path = self._get_export_paths(path)
    try:
      self.export_policy_to_onnx(str(policy_dir), filename)
      is_wandb = isinstance(self.logger.writer, WandbLogWriter)
      run_name = (wandb.run.name if is_wandb and wandb.run else None) or "local"
      metadata = self._get_export_metadata(run_name)
      attach_metadata_to_onnx(str(onnx_path), metadata)
      if is_wandb and self.cfg["upload_model"]:
        wandb.save(str(onnx_path), base_path=str(policy_dir))
    except Exception as exc:
      print(f"[WARN] ONNX export failed (training continues): {exc}")
