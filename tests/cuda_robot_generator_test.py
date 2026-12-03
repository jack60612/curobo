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
from copy import deepcopy
from dataclasses import replace

# Third Party
import torch

# CuRobo
from curobo.cuda_robot_model.cuda_robot_generator import (
    CudaRobotGenerator,
    CudaRobotGeneratorConfig,
)
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml


def test_cuda_robot_generator_config():
    robot_file = "franka.yml"
    robot_params = load_yaml(join_path(get_robot_configs_path(), robot_file))["robot_cfg"][
        "kinematics"
    ]
    config = CudaRobotGeneratorConfig(**robot_params)
    assert config.ee_link == robot_params["ee_link"]


def test_cuda_robot_generator():
    robot_file = "franka.yml"
    robot_params = load_yaml(join_path(get_robot_configs_path(), robot_file))["robot_cfg"][
        "kinematics"
    ]
    config = CudaRobotGeneratorConfig(**robot_params)
    robot_generator = CudaRobotGenerator(config)
    assert robot_generator.kinematics_config.n_dof == 7


def test_cuda_robot_config():
    robot_file = "franka.yml"
    config = CudaRobotModelConfig.from_robot_yaml_file(robot_file)
    assert config.kinematics_config.n_dof == 7


def test_cuda_robot_generator_config_cspace():
    robot_file = "franka.yml"
    robot_params = load_yaml(join_path(get_robot_configs_path(), robot_file))["robot_cfg"][
        "kinematics"
    ]
    config = CudaRobotGeneratorConfig(**robot_params)
    assert len(config.cspace.max_jerk) == len(config.cspace.joint_names)
    robot_generator = CudaRobotGenerator(config)

    assert len(robot_generator.cspace.max_jerk) == 7


def test_joint_limits_are_scaled_once_and_survive_config_updates():
    robot_params = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"][
        "kinematics"
    ]
    first = deepcopy(robot_params)
    first["cspace"].update(
        velocity_scale=[0.5] * 9,
        acceleration_scale=[0.4] * 9,
        jerk_scale=[0.3] * 9,
    )
    generator = CudaRobotGenerator(CudaRobotGeneratorConfig(**first))
    limits = generator.get_joint_limits()
    velocity = torch.tensor(
        [2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610],
        device=limits.velocity.device,
    )
    torch.testing.assert_close(limits.velocity[1], velocity * 0.5)
    torch.testing.assert_close(limits.velocity[0], -velocity * 0.5)
    torch.testing.assert_close(limits.acceleration[1], torch.full_like(velocity, 15.0 * 0.4))
    torch.testing.assert_close(limits.jerk[1], torch.full_like(velocity, 500.0 * 0.3))
    torch.testing.assert_close(generator.kinematics_config.joint_limits.velocity, limits.velocity)

    # Reconstructing a tensor config must not apply its cspace scales to already
    # scaled limits; this also covers dataclass-based config updates.
    reconstructed = replace(generator.kinematics_config)
    torch.testing.assert_close(reconstructed.joint_limits.velocity[1], velocity * 0.5)
    torch.testing.assert_close(reconstructed.joint_limits.acceleration[1], torch.full_like(velocity, 6.0))
    torch.testing.assert_close(reconstructed.joint_limits.jerk[1], torch.full_like(velocity, 150.0))

    second = deepcopy(robot_params)
    second["cspace"].update(
        velocity_scale=[0.8] * 9,
        acceleration_scale=[0.7] * 9,
        jerk_scale=[0.6] * 9,
    )
    updated = CudaRobotModelConfig.from_data_dict(second)
    model = CudaRobotModel(CudaRobotModelConfig.from_data_dict(first))
    model.update_kinematics_config(updated.kinematics_config)
    limits = model.get_joint_limits()
    torch.testing.assert_close(limits.velocity[1], velocity * 0.8)
    torch.testing.assert_close(limits.acceleration[1], torch.full_like(velocity, 15.0 * 0.7))
    torch.testing.assert_close(limits.jerk[1], torch.full_like(velocity, 500.0 * 0.6))
