import torch
import torch.nn as nn
import torch.nn.functional as F
from escnn import gspaces
from escnn import nn as enn
from hive.HiveLogic import NUM_CHANNELS, BOARD_SIZE, ACTION_SIZE


class EquivariantResBlock(nn.Module):
    def __init__(self, gspace, field_type, kernel_size=3):
        super().__init__()
        self.conv1 = enn.R2Conv(field_type, field_type, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn1 = enn.InnerBatchNorm(field_type)
        self.relu1 = enn.ReLU(field_type)
        self.conv2 = enn.R2Conv(field_type, field_type, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn2 = enn.InnerBatchNorm(field_type)
        self.relu2 = enn.ReLU(field_type)

    def forward(self, x):
        residual = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = enn.GeometricTensor(out.tensor + residual.tensor, out.type)
        out = self.relu2(out)
        return out


class HiveNNet(nn.Module):
    def __init__(self, game, args):
        super().__init__()
        self.board_channels, self.board_size = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.args = args
        num_channels = args.num_channels
        num_res_blocks = args.num_res_blocks

        self.gspace = gspaces.rot2dOnR2(N=6)
        self.input_type = enn.FieldType(self.gspace, NUM_CHANNELS * [self.gspace.trivial_repr])
        self.feature_type = enn.FieldType(self.gspace, num_channels * [self.gspace.regular_repr])

        self.lift = enn.R2Conv(self.input_type, self.feature_type, kernel_size=3, padding=1)
        self.lift_bn = enn.InnerBatchNorm(self.feature_type)
        self.lift_relu = enn.ReLU(self.feature_type)

        self.res_blocks = nn.ModuleList([
            EquivariantResBlock(self.gspace, self.feature_type, kernel_size=3)
            for _ in range(num_res_blocks)
        ])

        # Policy head
        self.policy_conv_type = enn.FieldType(self.gspace, 2 * [self.gspace.regular_repr])
        self.policy_conv = enn.R2Conv(self.feature_type, self.policy_conv_type, kernel_size=1)
        self.policy_bn = enn.InnerBatchNorm(self.policy_conv_type)
        self.policy_relu = enn.ReLU(self.policy_conv_type)
        self.policy_pool = enn.GroupPooling(self.policy_conv_type)
        policy_pool_channels = len(self.policy_pool.out_type)
        self.policy_fc = nn.Linear(policy_pool_channels * BOARD_SIZE * BOARD_SIZE, self.action_size)

        # Value head
        self.value_conv_type = enn.FieldType(self.gspace, 1 * [self.gspace.regular_repr])
        self.value_conv = enn.R2Conv(self.feature_type, self.value_conv_type, kernel_size=1)
        self.value_bn = enn.InnerBatchNorm(self.value_conv_type)
        self.value_relu = enn.ReLU(self.value_conv_type)
        self.value_pool = enn.GroupPooling(self.value_conv_type)
        value_pool_channels = len(self.value_pool.out_type)
        self.value_fc1 = nn.Linear(value_pool_channels, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = enn.GeometricTensor(x, self.input_type)
        x = self.lift_relu(self.lift_bn(self.lift(x)))
        for block in self.res_blocks:
            x = block(x)

        # Policy head
        pi = self.policy_relu(self.policy_bn(self.policy_conv(x)))
        pi = self.policy_pool(pi)
        pi = pi.tensor
        pi = pi.view(pi.size(0), -1)
        pi = self.policy_fc(pi)
        pi = F.log_softmax(pi, dim=1)

        # Value head
        v = self.value_relu(self.value_bn(self.value_conv(x)))
        v = self.value_pool(v)
        v = v.tensor
        v = v.mean(dim=[2, 3])
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))

        return pi, v
