"""Shared test fixtures and utilities."""

import os
from pathlib import Path

import mujoco
import pytest
import torch
import warp as wp

from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim.sim import MujocoCfg, Simulation, SimulationCfg


@pytest.fixture(scope="session", autouse=True)
def configure_test_environment():
  """Configure test environment settings automatically for all tests."""
  wp.config.log_level = wp.LOG_WARNING


def get_test_device() -> str:
  """Get device for testing, preferring CUDA if available.

  Can be overridden with FORCE_CPU=1 environment variable to test
  CPU-only behavior on GPU machines.
  """
  if os.environ.get("FORCE_CPU") == "1":
    return "cpu"
  return "cuda" if torch.cuda.is_available() else "cpu"


def load_fixture_xml(fixture_name: str) -> str:
  """Load XML content from fixture file.

  Args:
    fixture_name: Name of the fixture file (without .xml extension) or full path.

  Returns:
    XML content as string.
  """
  fixtures_path = Path(__file__).parent / "fixtures"
  if not fixture_name.endswith(".xml"):
    fixture_name = f"{fixture_name}.xml"
  fixture_file = fixtures_path / fixture_name
  return fixture_file.read_text()


def make_joint_test_env_cfg() -> ManagerBasedRlEnvCfg:
  """A small articulated scene for manager tests."""
  robot = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(
      load_fixture_xml("fixed_base_articulated")
    ),
    init_state=EntityCfg.InitialStateCfg(joint_vel={"joint1": 0.2}),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinMotorActuatorCfg(target_names_expr=("joint1",), effort_limit=1),
      ),
    ),
  )
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=4, entities={"robot": robot}),
    observations={
      "actor": ObservationGroupCfg(
        terms={
          "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
          "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        }
      )
    },
    actions={
      "joint_effort": mdp.JointEffortActionCfg(
        entity_name="robot", actuator_names=("joint1",)
      )
    },
    terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.05)),
    decimation=1,
    episode_length_s=1.0,
  )


def create_entity_with_actuator(xml_string: str, actuator_cfg):
  """Create entity with actuator from XML string.

  Args:
    xml_string: MuJoCo XML model string.
    actuator_cfg: Actuator configuration.

  Returns:
    Entity instance.
  """
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(xml_string),
    articulation=EntityArticulationInfoCfg(actuators=(actuator_cfg,)),
  )
  return Entity(cfg)


def create_entity_from_fixture(fixture_name: str, actuator_cfg=None):
  """Create entity from fixture file.

  Args:
    fixture_name: Name of the fixture file (without .xml extension).
    actuator_cfg: Optional actuator configuration.

  Returns:
    Entity instance.
  """
  xml_string = load_fixture_xml(fixture_name)
  if actuator_cfg is not None:
    return create_entity_with_actuator(xml_string, actuator_cfg)
  cfg = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_string(xml_string))
  return Entity(cfg)


def initialize_entity(entity: Entity, device: str, num_envs: int = 1):
  """Initialize entity with simulation.

  Args:
    entity: Entity to initialize.
    device: Device to use ("cpu" or "cuda").
    num_envs: Number of environments.

  Returns:
    Tuple of (entity, simulation).
  """
  model = entity.compile()
  sim_cfg = SimulationCfg()
  sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)
  return entity, sim


def make_scene_and_sim(
  device: str,
  xml: str | dict[str, str],
  sensors: tuple,
  num_envs: int = 1,
  sim_cfg: SimulationCfg | None = None,
) -> tuple[Scene, Simulation]:
  """Create a scene and simulation from inline XML with sensors wired up.

  ``xml`` may be a single XML string (registered as the ``robot`` entity) or a
  mapping of entity name to XML string for multi-entity scenes.
  """
  xml_by_entity = {"robot": xml} if isinstance(xml, str) else xml
  entities = {
    name: EntityCfg(spec_fn=lambda s=s: mujoco.MjSpec.from_string(s))
    for name, s in xml_by_entity.items()
  }
  scene_cfg = SceneCfg(
    num_envs=num_envs,
    env_spacing=5.0,
    entities=entities,
    sensors=sensors,
  )
  scene = Scene(scene_cfg, device)
  model = scene.compile()
  if sim_cfg is None:
    sim_cfg = SimulationCfg(njmax=20)
  sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  if scene.sensor_context is not None:
    sim.set_sensor_context(scene.sensor_context)
  return scene, sim


@pytest.fixture
def robot_with_floor_xml() -> str:
  """XML for a floating body above a ground plane."""
  return """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1" pos="0 0 0"/>
        <body name="base" pos="0 0 2">
          <freejoint name="free_joint"/>
          <geom name="base_geom" type="box" size="0.2 0.2 0.1" mass="5.0"/>
          <site name="base_site" pos="0 0 -0.1"/>
        </body>
      </worldbody>
    </mujoco>
  """
