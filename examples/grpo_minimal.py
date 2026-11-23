"""A runnable, educational GRPO implementation with a tiny 2-token language model.

Run: python grpo_minimal.py
Dependencies: torch
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# The model generates exactly two digit tokens: tens and ones, e.g. 08 or 13.
VOCAB_SIZE = 10
BOS = 10
RESPONSE_LENGTH = 2


class TinyPolicy(nn.Module):
    """Toy autoregressive LM: logits for next token given a, b, and previous token."""

    def __init__(self, hidden=64):
        super().__init__()
        self.number_embedding = nn.Embedding(10, hidden)
        self.prev_embedding = nn.Embedding(11, hidden)  # digits 0-9 plus BOS=10
        self.position_embedding = nn.Embedding(RESPONSE_LENGTH, hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden * 4, 128),
            nn.Tanh(),
            nn.Linear(128, VOCAB_SIZE),
        )

    def forward(self, a, b, prev_token, position):
        pos = torch.full_like(a, position)
        x = torch.cat(
            [
                self.number_embedding(a),
                self.number_embedding(b),
                self.prev_embedding(prev_token),
                self.position_embedding(pos),
            ],
            dim=-1,
        )
        return self.net(x)  # [batch, 10]


@torch.no_grad()
def rollout(model, a, b, group_size):
    """Generate G completions per prompt AND store OLD token logprobs.

    Crucial: these logprobs remain frozen while the policy takes K optimizer steps.
    """
    bsz = a.shape[0]
    aa = a.repeat_interleave(group_size)
    bb = b.repeat_interleave(group_size)
    prev = torch.full_like(aa, BOS)
    tokens, log_probs = [], []

    for t in range(RESPONSE_LENGTH):
        logits = model(aa, bb, prev, t)
        dist = torch.distributions.Categorical(logits=logits)
        sampled_token = dist.sample()
        tokens.append(sampled_token)
        log_probs.append(dist.log_prob(sampled_token))
        prev = sampled_token

    responses = torch.stack(tokens, dim=1).reshape(bsz, group_size, RESPONSE_LENGTH)
    old_lp = torch.stack(log_probs, dim=1).reshape(bsz, group_size, RESPONSE_LENGTH)
    return responses, old_lp


def get_token_log_probs(model, a, b, responses):
    """Teacher-forcing scores for the SAME previously sampled responses.

    Unlike rollout(), this function MUST preserve gradients for the current model.
    """
    bsz, group_size, length = responses.shape
    assert length == RESPONSE_LENGTH
    aa = a.repeat_interleave(group_size)
    bb = b.repeat_interleave(group_size)
    prev = torch.full_like(aa, BOS)
    log_probs = []

    for t in range(length):
        logits = model(aa, bb, prev, t)
        selected_token = responses[:, :, t].reshape(-1)
        lp = F.log_softmax(logits, dim=-1).gather(
            dim=1, index=selected_token.unsqueeze(1)
        ).squeeze(1)
        log_probs.append(lp)
        prev = selected_token

    return torch.stack(log_probs, dim=1).reshape(bsz, group_size, length)


def reward_fn(a, b, responses):
    """Reward correctness of the two-digit sum, with partial credit per digit."""
    s = a[:, None] + b[:, None]  # [B, 1], broadcasts to G
    tens_correct = (responses[:, :, 0] == (s // 10)).float()
    ones_correct = (responses[:, :, 1] == (s % 10)).float()
    exact = tens_correct * ones_correct
    rewards = 0.2 * tens_correct + 0.2 * ones_correct + 0.6 * exact
    return rewards, exact


def group_advantages(rewards):
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return ((rewards - mean) / (std + 1e-4)).detach()  # [B, G]


def grpo_loss(new_lp, old_lp, advantage, ref_lp=None, eps=0.2, beta=0.0):
    """Original token-level clipping objective, with optional sampled KL."""
    ratio = torch.exp(new_lp - old_lp)  # [B,G,2]
    adv = advantage.unsqueeze(-1)  # one reward/advantage shared by two tokens
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - eps, 1 + eps) * adv
    objective = torch.minimum(unclipped, clipped)

    if beta > 0:
        assert ref_lp is not None
        log_r = ref_lp - new_lp
        kl = torch.exp(log_r) - log_r - 1.0
    else:
        kl = torch.zeros_like(objective)

    loss = (-objective + beta * kl).mean()  # fixed-length 2-token responses
    outside_fraction = ((ratio < 1 - eps) | (ratio > 1 + eps)).float().mean()
    return loss, ratio.detach(), outside_fraction.item()


@torch.no_grad()
def greedy_accuracy(model):
    a = torch.arange(10).repeat_interleave(10)
    b = torch.arange(10).repeat(10)
    prev = torch.full_like(a, BOS)
    ts = []
    for t in range(RESPONSE_LENGTH):
        prev = model(a, b, prev, t).argmax(dim=-1)
        ts.append(prev)
    prediction = ts[0] * 10 + ts[1]
    return (prediction == a + b).float().mean().item()


def train():
    torch.manual_seed(7)
    torch.set_num_threads(1)

    policy = TinyPolicy()
    reference_policy = copy.deepcopy(policy).eval()
    for p in reference_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)

    batch_size = 24       # B: number of prompts (addition problems)
    group_size = 8        # G: responses sampled for EACH prompt
    iterations = 4       # K: optimizer steps per *one* rollout batch
    rollout_rounds = 120
    beta = 0.01          # Set to 0 to disable reference KL penalty

    print(f"Initial greedy exact accuracy: {greedy_accuracy(policy):.1%}")
    for step in range(rollout_rounds):
        a = torch.randint(0, 10, (batch_size,))
        b = torch.randint(0, 10, (batch_size,))

        # 1. Sample once: the current model becomes the OLD policy for this batch.
        responses, old_lp = rollout(policy, a, b, group_size)
        rewards, exact = reward_fn(a, b, responses)
        advantage = group_advantages(rewards)

        # 2. Reference model never changes. Its logprobs may be cached once.
        with torch.no_grad():
            ref_lp = get_token_log_probs(reference_policy, a, b, responses)

        # 3. Multiple optimization steps on the SAME sampled responses.
        #    Do NOT resample or recompute old_lp inside this loop!
        for k in range(iterations):
            new_lp = get_token_log_probs(policy, a, b, responses)
            loss, ratio, outside = grpo_loss(
                new_lp, old_lp, advantage, ref_lp, eps=0.2, beta=beta
            )

            if step == 0:
                print(
                    f"rollout 1, optimizer step {k+1}: "
                    f"ratio min={ratio.min().item():.4f}, "
                    f"max={ratio.max().item():.4f}, "
                    f"outside clip={outside:.1%}"
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (step + 1) % 20 == 0:
            print(
                f"rollout={step+1:3d}, "
                f"sample exact={exact.mean().item():.1%}, "
                f"greedy exact={greedy_accuracy(policy):.1%}, "
                f"last loss={loss.item():.3f}"
            )


if __name__ == "__main__":
    train()
