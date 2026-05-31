import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

MODULE_NAMES = ["goal", "risk", "exploration", "uncertainty"]


class ModularPolicy(nn.Module):
    """
    Discrete tabular policy built from four named module heads plus a router.

    Architecture:
        state_id -> Embedding -> emb
        emb -> router -> softmax weights over modules (shape [batch, 4])
        emb -> each module head -> action logits (shape [batch, n_actions])
        final_logits = sum_m(router_weight_m * module_logits_m)
        action ~ Categorical(logits=final_logits)
    """

    def __init__(self, n_states: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.n_states = n_states
        self.n_actions = n_actions

        self.embedding = nn.Embedding(n_states, hidden_dim)

        self.module_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, n_actions) for name in MODULE_NAMES}
        )

        self.router = nn.Linear(hidden_dim, len(MODULE_NAMES))

    def forward(self, state_ids: torch.Tensor):
        """
        Args:
            state_ids: LongTensor [batch]
        Returns:
            final_logits:   [batch, n_actions]
            router_weights: [batch, n_modules]   (softmax, sums to 1)
            module_logits:  dict name -> [batch, n_actions]
        """
        emb = self.embedding(state_ids)                            # [B, H]
        router_weights = F.softmax(self.router(emb), dim=-1)      # [B, M]

        module_logits = {name: self.module_heads[name](emb) for name in MODULE_NAMES}

        stacked = torch.stack(
            [module_logits[n] for n in MODULE_NAMES], dim=1
        )  # [B, M, A]
        final_logits = (router_weights.unsqueeze(-1) * stacked).sum(dim=1)  # [B, A]

        return final_logits, router_weights, module_logits

    @torch.no_grad()
    def act(self, state_id: int) -> int:
        """Greedy/sample action for evaluation (no gradient tracking)."""
        s = torch.tensor([state_id], dtype=torch.long)
        final_logits, _, _ = self.forward(s)
        return Categorical(logits=final_logits[0]).sample().item()


class ModularPolicyPPO(ModularPolicy):
    """
    Extends ModularPolicy with a scalar value head for PPO (actor-critic).

    forward() returns:
        final_logits:   [batch, n_actions]
        router_weights: [batch, n_modules]
        module_logits:  dict name -> [batch, n_actions]
        value:          [batch]  scalar V(s) estimate
    """

    def __init__(self, n_states: int, n_actions: int, hidden_dim: int = 64):
        super().__init__(n_states, n_actions, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state_ids: torch.Tensor):
        emb = self.embedding(state_ids)                            # [B, H]
        router_weights = F.softmax(self.router(emb), dim=-1)      # [B, M]

        module_logits = {name: self.module_heads[name](emb) for name in MODULE_NAMES}

        stacked = torch.stack(
            [module_logits[n] for n in MODULE_NAMES], dim=1
        )  # [B, M, A]
        final_logits = (router_weights.unsqueeze(-1) * stacked).sum(dim=1)  # [B, A]
        value = self.value_head(emb).squeeze(-1)                   # [B]

        return final_logits, router_weights, module_logits, value

    @torch.no_grad()
    def act(self, state_id: int) -> int:
        s = torch.tensor([state_id], dtype=torch.long)
        final_logits, _, _, _ = self.forward(s)
        return Categorical(logits=final_logits[0]).sample().item()
