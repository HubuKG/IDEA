import os
import sys

sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.dirname(os.getcwd())))

import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy


class MLPReWeighting(nn.Module):
    def __init__(
        self,
        num_modalities,
        num_branches,
        hidden_dim=300,
        hidden_dim_rw=256,
        num_layers=2,
        temperature=1,
    ):
        super(MLPReWeighting, self).__init__()
        self.temperature = temperature
        mlp_input_dim = 300 * num_modalities
        self.mlp = MLP(
            input_dim=mlp_input_dim,
            hidden_dim=hidden_dim_rw,
            output_dim=num_branches,
            num_layers=num_layers,
            activation=nn.ReLU(),
            dropout=0.5,
        )

    def temperature_scaled_softmax(self, logits):
        logits = logits / self.temperature
        return torch.softmax(logits, dim=1)

    def forward(self, inputs):
        if inputs[0].dim() == 3:  # [B, L, D]
            x = [item.mean(dim=1) for item in inputs]
            x = torch.cat(x, dim=1)
        else:  # [B, D]
            x = torch.cat(inputs, dim=1)
        x = self.mlp(x)
        return self.temperature_scaled_softmax(x)


class PIDreplacement(nn.Module):

    def __init__(self, fusion_model):
        super(PIDreplacement, self).__init__()
        self.fusion_model = fusion_model

    def forward(self, inputs):
        return self._forward_with_replacement(inputs, replace_index=None)

    def forward_with_replacement(self, inputs, replace_index):
        return self._forward_with_replacement(inputs, replace_index)

    def _forward_with_replacement(self, inputs, replace_index=None):
        if replace_index is not None:
            random_vector = torch.randn_like(inputs[replace_index])
            inputs = inputs[:replace_index] + [random_vector] + inputs[replace_index + 1 :]
        return self.fusion_model(inputs)

    def forward_multiple(self, inputs):
        outputs = [self.forward(inputs)]
        for i in range(len(inputs)):
            outputs.append(self.forward_with_replacement(inputs, replace_index=i))
        return outputs


class PID(nn.Module):
    def __init__(
        self,
        args,
        num_modalities=3,
        fusion_model=None,
        hidden_dim=300,
        hidden_dim_rw=256,
        num_layer_rw=2,
        temperature_rw=1,
    ):
        super(PID, self).__init__()
        num_branches = num_modalities + 1 + 1  # uniqueness + synergy + redundancy
        self.num_modalities = num_modalities
        self.reweight = MLPReWeighting(
            num_modalities,
            num_branches,
            hidden_dim=hidden_dim,
            hidden_dim_rw=hidden_dim_rw,
            num_layers=num_layer_rw,
            temperature=temperature_rw,
        )
        self.args = args,
        self.interaction_experts = nn.ModuleList(
            [PIDreplacement(deepcopy(MultiModalFusion(modal_num=3))) for _ in range(num_branches)]
        )

    def uniqueness_loss_single(self, anchor, pos, neg):
        triplet_loss = nn.TripletMarginLoss(margin=1.0, p=2, eps=1e-7)
        return triplet_loss(anchor, pos, neg)

    def synergy_loss(self, anchor, negatives):
        total_syn_loss = 0
        anchor_normalized = F.normalize(anchor, p=2, dim=1)
        for negative in negatives:
            negative_normalized = F.normalize(negative, p=2, dim=1)
            cosine_sim = torch.sum(anchor_normalized * negative_normalized, dim=1)
            total_syn_loss += torch.mean(cosine_sim)
        return total_syn_loss / len(negatives)

    def redundancy_loss(self, anchor, positives):
        total_red_loss = 0
        anchor_normalized = F.normalize(anchor, p=2, dim=1)
        for positive in positives:
            positive_normalized = F.normalize(positive, p=2, dim=1)
            cosine_sim = torch.sum(anchor_normalized * positive_normalized, dim=1)
            total_red_loss += torch.mean(1 - cosine_sim)
        return total_red_loss / len(positives)

    def forward(self, inputs):
        expert_outputs = [expert.forward_multiple(inputs) for expert in self.interaction_experts]

        uniqueness_losses = []
        for i in range(self.num_modalities):
            outputs = expert_outputs[i]
            anchor = outputs[0]
            neg = outputs[i + 1]
            positives = outputs[1 : i + 1] + outputs[i + 2 :]
            uniqueness_loss = 0
            for pos in positives:
                uniqueness_loss += self.uniqueness_loss_single(anchor, pos, neg)
            uniqueness_losses.append(uniqueness_loss / len(positives))

        synergy_output = expert_outputs[-2]
        synergy_anchor = synergy_output[0]
        synergy_negatives = torch.stack(synergy_output[1:])
        synergy_loss = self.synergy_loss(synergy_anchor, synergy_negatives)

        redundancy_output = expert_outputs[-1]
        redundancy_anchor = redundancy_output[0]
        redundancy_positives = torch.stack(redundancy_output[1:])
        redundancy_loss = self.redundancy_loss(redundancy_anchor, redundancy_positives)

        interaction_losses = uniqueness_losses + [synergy_loss] + [redundancy_loss]

        all_logits = torch.stack([output[0] for output in expert_outputs], dim=1)

        interaction_weights = self.reweight(inputs)
        weighted_logits = (all_logits * interaction_weights.unsqueeze(2)).sum(dim=1)

        return weighted_logits, interaction_losses

class MLP(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers,
        activation=nn.ReLU(),
        dropout=0.5,
    ):
        super(MLP, self).__init__()
        layers = []
        self.drop = nn.Dropout(dropout)
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            layers.append(self.drop)
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(activation)
                layers.append(self.drop)
            layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class MultiModalFusion(nn.Module):
    def __init__(self, modal_num, with_weight=1):
        super().__init__()
        self.modal_num = modal_num
        self.requires_grad = True if with_weight > 0 else False
        self.weight = nn.Parameter(
            torch.ones((self.modal_num, 1)), requires_grad=self.requires_grad
        )

    def forward(self, embs):
        assert len(embs) == self.modal_num
        weight_norm = F.softmax(self.weight, dim=0)
        embs = [
            weight_norm[idx] * F.normalize(embs[idx])
            for idx in range(self.modal_num)
            if embs[idx] is not None
        ]
        joint_emb = torch.cat(embs, dim=1)
        return joint_emb

