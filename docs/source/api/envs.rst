mjlab.envs
==========

.. automodule:: mjlab.envs

.. rubric:: Classes

.. hlist::
  :columns: 3

  - :class:`ManagerBasedRlEnv`
  - :class:`ManagerBasedRlEnvCfg`
  - :data:`VecEnvObs`
  - :data:`VecEnvStepReturn`

ManagerBasedRlEnv
-----------------

.. autoclass:: ManagerBasedRlEnv
  :members:
  :show-inheritance:

.. autoclass:: ManagerBasedRlEnvCfg
  :members:
  :exclude-members: __init__
  :undoc-members:

VecEnvObs
---------

.. data:: VecEnvObs

   观测组名到张量或分项张量字典的映射。Microduck 中的 ``actor`` 和
   ``critic`` 分别提供策略和价值网络的输入。

   ``Dict[str, torch.Tensor | Dict[str, torch.Tensor]]``

VecEnvStepReturn
----------------

.. data:: VecEnvStepReturn

   环境每一步依次返回观测、奖励、终止标志、截断标志和附加信息。
   RSL-RL 包装器会合并两种结束标志，详见 :doc:`../training/rsl_rl`。

   ``tuple[VecEnvObs, torch.Tensor, torch.Tensor, torch.Tensor, dict]``
