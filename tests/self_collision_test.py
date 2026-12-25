#
# Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#

# Standard Library
import copy

# Third Party
import pytest
import torch

# CuRobo
from curobo.cuda_robot_model.cuda_robot_generator import CudaRobotGenerator
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.cuda_robot_model.types import SelfCollisionKinematicsConfig
from curobo.rollout.cost.self_collision_cost import SelfCollisionCost, SelfCollisionCostConfig
from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml


def test_sparse_collision_over_16384_pairs_matches_matrix():
    tensor_args = TensorDeviceType()
    count = 200
    threshold = torch.ones((count, count), **tensor_args.as_torch_dict())
    generator = CudaRobotGenerator.__new__(CudaRobotGenerator)
    locations, size, valid, checks_per_thread = generator._create_self_collision_thread_data(threshold)
    assert valid and size == count * (count - 1)
    matrix = torch.ones((count, count), dtype=torch.uint8, device=tensor_args.device)
    matrix.fill_diagonal_(0)
    config = SelfCollisionKinematicsConfig(
        offset=torch.zeros(count, **tensor_args.as_torch_dict()),
        thread_location=locations,
        thread_max=size,
        collision_matrix=matrix,
        experimental_kernel=True,
        checks_per_thread=checks_per_thread,
    )
    cost = SelfCollisionCost(SelfCollisionCostConfig(weight=1.0, tensor_args=tensor_args, self_collision_kin_config=config))
    spheres = torch.zeros((1, 1, count, 4), **tensor_args.as_torch_dict())
    spheres[0, 0, :, 0] = torch.arange(count, device=tensor_args.device) * 10
    spheres[0, 0, :, 3] = 0.1
    clear = spheres.clone().requires_grad_()
    spheres[0, 0, -1, 0] = 0.05
    spheres.requires_grad_()
    sparse = cost.forward(spheres).clone()
    config.experimental_kernel = False
    matrix = SelfCollisionCost(
        SelfCollisionCostConfig(weight=1.0, tensor_args=tensor_args, self_collision_kin_config=config)
    )
    matrix_result = matrix.forward(spheres)
    assert sparse.item() > 0
    torch.testing.assert_close(sparse, matrix_result)
    assert torch.count_nonzero(torch.autograd.grad(matrix_result.sum(), spheres)[0]).item() > 0

    # 200 spheres enter the large matrix fallback. A clear pose evaluated
    # with the same cost must not inherit the old penetration or gradient.
    clear_result = matrix.forward(clear)
    assert clear_result.item() == 0.0
    assert torch.count_nonzero(torch.autograd.grad(clear_result.sum(), clear)[0]).item() == 0

@pytest.mark.parametrize(
    "batch_size, horizon",
    [
        pytest.param(1, 1, id="1"),
        pytest.param(10, 1, id="10"),
        pytest.param(100000, 1, id="100k"),
        pytest.param(100, 70, id="horizon"),
    ],
)
def test_self_collision_experimental(batch_size, horizon):
    robot_file = "franka.yml"
    tensor_args = TensorDeviceType()

    robot_cfg = load_yaml(join_path(get_robot_configs_path(), robot_file))["robot_cfg"]
    robot_cfg["kinematics"]["debug"] = {"self_collision_experimental": False}
    robot_cfg = RobotConfig.from_dict(robot_cfg, tensor_args)
    kinematics = CudaRobotModel(robot_cfg.kinematics)
    self_collision_data = kinematics.get_self_collision_config()
    self_collision_config = SelfCollisionCostConfig(
        **{"weight": 1.0, "classify": True, "self_collision_kin_config": self_collision_data},
        tensor_args=tensor_args
    )
    cost_fn = SelfCollisionCost(self_collision_config)
    cost_fn.self_collision_kin_config.experimental_kernel = True

    b = batch_size
    h = horizon

    q = (
        torch.rand(
            (b * h, kinematics.get_dof()), device=tensor_args.device, dtype=tensor_args.dtype
        )
        * 10
    )
    kin_state = kinematics.get_state(q)

    in_spheres = kin_state.link_spheres_tensor
    in_spheres = in_spheres.view(b, h, -1, 4).contiguous()

    for _ in range(1):
        out = cost_fn.forward(in_spheres)
    k = out.clone()
    cost_fn.self_collision_kin_config.experimental_kernel = False
    cost_fn._out_distance[:] = 0.0
    for _ in range(1):
        out = cost_fn.forward(in_spheres)

    assert torch.norm(k - out).item() < 1e-8


def test_self_collision_franka():
    tensor_args = TensorDeviceType()

    robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
    robot_cfg["kinematics"]["debug"] = {"self_collision_experimental": False}

    robot_cfg = RobotConfig.from_dict(robot_cfg, tensor_args)
    robot_cfg.kinematics.self_collision_config.experimental_kernel = True
    kinematics = CudaRobotModel(robot_cfg.kinematics)
    self_collision_data = kinematics.get_self_collision_config()
    self_collision_config = SelfCollisionCostConfig(
        **{"weight": 5000.0, "classify": False, "self_collision_kin_config": self_collision_data},
        tensor_args=tensor_args
    )
    cost_fn = SelfCollisionCost(self_collision_config)
    cost_fn.self_collision_kin_config.experimental_kernel = True

    b = 10
    h = 1

    q = torch.rand(
        (b * h, kinematics.get_dof()), device=tensor_args.device, dtype=tensor_args.dtype
    )

    test_q = tensor_args.to_device([2.7735, -1.6737, 0.4998, -2.9865, 0.3386, 0.8413, 0.4371])
    q[:] = test_q
    kin_state = kinematics.get_state(q)

    in_spheres = kin_state.link_spheres_tensor
    in_spheres = in_spheres.view(b, h, -1, 4).contiguous()

    out = cost_fn.forward(in_spheres)
    assert out.sum().item() > 0.0
    cost_fn.self_collision_kin_config.experimental_kernel = False
    cost_fn._out_distance[:] = 0.0
    out = cost_fn.forward(in_spheres)
    assert out.sum().item() > 0.0


def test_self_collision_10k_spheres_franka():
    tensor_args = TensorDeviceType()

    robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
    robot_cfg["kinematics"]["debug"] = {"self_collision_experimental": False}

    robot_cfg = RobotConfig.from_dict(robot_cfg, tensor_args)
    robot_cfg.kinematics.self_collision_config.experimental_kernel = True
    kinematics = CudaRobotModel(robot_cfg.kinematics)
    self_collision_data = kinematics.get_self_collision_config()
    self_collision_config = SelfCollisionCostConfig(
        **{"weight": 1.0, "classify": False, "self_collision_kin_config": self_collision_data},
        tensor_args=tensor_args
    )
    cost_fn = SelfCollisionCost(self_collision_config)
    cost_fn.self_collision_kin_config.experimental_kernel = True

    b = 10
    h = 1

    q = torch.rand(
        (b * h, kinematics.get_dof()), device=tensor_args.device, dtype=tensor_args.dtype
    )

    test_q = tensor_args.to_device([2.7735, -1.6737, 0.4998, -2.9865, 0.3386, 0.8413, 0.4371])
    q[0, :] = test_q
    kin_state = kinematics.get_state(q)

    in_spheres = kin_state.link_spheres_tensor
    in_spheres = in_spheres.view(b, h, -1, 4).contiguous()

    out = cost_fn.forward(in_spheres)
    assert out.sum().item() > 0.0

    # create a franka robot with 10k spheres:
    tensor_args = TensorDeviceType()

    robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
    robot_cfg["kinematics"]["debug"] = {"self_collision_experimental": False}

    sphere_cfg = load_yaml(
        join_path(get_robot_configs_path(), robot_cfg["kinematics"]["collision_spheres"])
    )["collision_spheres"]
    n_times = 10
    for k in sphere_cfg.keys():
        sphere_cfg[k] = [copy.deepcopy(x) for x in sphere_cfg[k] for _ in range(n_times)]

    robot_cfg["kinematics"]["collision_spheres"] = sphere_cfg
    robot_cfg = RobotConfig.from_dict(robot_cfg, tensor_args)
    robot_cfg.kinematics.self_collision_config.experimental_kernel = False

    kinematics = CudaRobotModel(robot_cfg.kinematics)
    self_collision_data = kinematics.get_self_collision_config()
    self_collision_config = SelfCollisionCostConfig(
        **{"weight": 1.0, "classify": False, "self_collision_kin_config": self_collision_data},
        tensor_args=tensor_args
    )
    cost_fn = SelfCollisionCost(self_collision_config)
    cost_fn.self_collision_kin_config.experimental_kernel = False

    kin_state = kinematics.get_state(q)

    in_spheres = kin_state.link_spheres_tensor
    in_spheres = in_spheres.view(b, h, -1, 4).contiguous()

    out_10k = cost_fn.forward(in_spheres)
    assert out_10k.sum().item() > 0.0
    assert torch.linalg.norm(out - out_10k) < 1e-3
