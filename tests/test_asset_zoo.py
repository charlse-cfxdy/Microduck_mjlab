import mujoco
import pytest

from mjlab.asset_zoo.robots import get_microduck_robot_cfg
from mjlab.entity import Entity


@pytest.mark.parametrize("rollers", (False, True))
def test_microduck_compiles(rollers: bool) -> None:
  model = Entity(get_microduck_robot_cfg(rollers=rollers)).compile()
  assert isinstance(model, mujoco.MjModel)
  assert model.nu == 14
