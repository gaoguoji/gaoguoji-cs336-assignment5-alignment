from typing import Callable, Literal

import torch 
import transformers 
from transformers import PreTrainedTokenizerBase 


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
    ) -> dict[str, torch.Tensor]: 
    token_ids = [] 
    prompt_lens = [] 
    token_lens = []
    for prompt, output in zip(prompt_strs, output_strs):
        promt_id = tokenizer.encode(prompt) 
        output_id = tokenizer.encode(output) 
        token_ids.append(promt_id + output_id) 
        prompt_lens.append(len(promt_id)) 
        token_lens.append(len(promt_id + output_id))

    max_len = max(token_lens)
    token_ids_pad = tokenizer.pad([{"input_ids": sample} for sample in token_ids], padding=True, return_tensors='pt') 
    input_ids = token_ids_pad['input_ids'][:, :-1] # 注意这里要用input_ids作第一层key
    labels = token_ids_pad['input_ids'][:, 1:]

    prompt_mask = torch.arange(0, max_len)[None, :] >= torch.Tensor(prompt_lens)[:, None] 
    pad_mask = torch.arange(0, max_len)[None, :] < torch.Tensor(token_lens)[:, None]
    response_mask = (prompt_mask & pad_mask)[:, 1:] 

    return {"input_ids": input_ids, 'labels': labels, 'response_mask': response_mask} 

def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    """Get per-token conditional log-probabilities (given the previous tokens)
    from a causal language model, and optionally the entropy of the model's
    next-token distribution.

    Args:
        model: PreTrainedModel
            HuggingFace model used for scoring (placed on the correct device
            and in inference mode if gradients should not be computed).
        input_ids: torch.Tensor
            shape (batch_size, sequence_length), concatenated prompt + response
            tokens as produced by your tokenization method.
        labels: torch.Tensor
            shape (batch_size, sequence_length), labels as produced by your
            tokenization method.
        return_token_entropy: bool
            If True, also return per-token entropy.

    Returns:
        dict[str, torch.Tensor].
            "log_probs"
                shape (batch_size, sequence_length), conditional
                log-probabilities log p_(theta)(x_t | x_(<t)).
            "token_entropy"
                optional, shape (batch_size, sequence_length), per-token
                entropy for each position (present only if
                return_token_entropy=True).
    """ 
    model_outputs = model(input_ids).logits  # (b, s, d) 
    model_outputs_norm = model_outputs - torch.max(model_outputs, dim=-1, keepdim=True)[0] 
    outputs_log_probs = model_outputs_norm -torch.log(torch.sum(torch.exp(model_outputs_norm), dim=-1, keepdim=True)) 
    log_probs = torch.gather(outputs_log_probs, dim = -1, index=labels.unsqueeze(-1)).squeeze(-1)  # 注意dim参数 以及index tensor和inputs维度数及非收集维度对齐
    if return_token_entropy:
        outputs_probs = torch.exp(outputs_log_probs) 
        token_entropy = - torch.sum(outputs_log_probs * outputs_probs, dim=-1)
        return {"log_probs": log_probs, "token_entropy": token_entropy}
    return {"log_probs": log_probs}



def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]], #注意Callable的意思
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute rewards for a list of rollout responses, along with metadata for
    the reward components.

    Args:
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            raw_rewards
                shape (rollout_batch_size,). Unnormalized rewards for each
                rollout response.
            metadata
                Reward statistics to log. At minimum, include the mean total
                and format rewards over the rollout batch.
    """
    raw_rewards = [] 
    format_rewards = []
    for respionse, gt in zip(rollout_responses, repeated_ground_truths): 
        rewards_dict = reward_fn(respionse, gt)
        raw_rewards.append(rewards_dict['reward'])
        format_rewards.append(rewards_dict['format_reward'])
    raw_rewards = torch.Tensor(raw_rewards) 
    format_rewads = torch.Tensor(format_rewards)
    mean_rewards = {'mean_total_rewards': raw_rewards.mean().data, 'mean_format_rewards':format_rewads.mean().data} 
    return raw_rewards,  mean_rewards

def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    ) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute advantages by applying the requested baseline and normalization
    within each group.

    Args:
        raw_rewards: torch.Tensor
            shape (rollout_batch_size,). Unnormalized rewards for each rollout
            response, where rollout_batch_size = n_prompts_per_rollout_batch *
            group_size.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            For this problem, support mean, which subtracts the per-group mean
            reward. Later, none will mean no baseline subtraction.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            For this problem, support std, which divides by the per-group
            standard deviation. Later, none will mean no normalization and
            mean will mean divide by the per-group mean reward.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            advantages
                shape (rollout_batch_size,). Group-normalized rewards for each
                rollout response.
            metadata
                your choice of other statistics to log (e.g. mean, std, max/min
                of rewards).
    """ 
    raw_rewards = raw_rewards.view(-1, group_size) 
    if baseline == 'mean':
        rewards_with_baseline = raw_rewards - raw_rewards.mean(dim=-1, keepdim=True) 
    else :
        rewards_with_baseline = raw_rewards 
    if advantage_normalizer == 'std':
        rewards_with_norm = rewards_with_baseline / (torch.std(raw_rewards, dim=-1, keepdim=True) + advantage_eps )
    elif advantage_normalizer == 'mean':
        rewards_with_norm = rewards_with_baseline / (torch.mean(raw_rewards, dim=-1, keepdim=True) + advantage_eps )
    else:
        rewards_with_norm = rewards_with_baseline 

    advantages = rewards_with_norm.flatten() 
    metadata = {'mean': advantages.mean().data, 'std': advantages.std().data, 'max': advantages.max().data, 'min': advantages.min().data} 
    return advantages, metadata
    
def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy-gradient loss at every token, where
    raw_rewards_or_advantages is either the raw reward or an
    already-normalized advantage.

    Args:
        raw_rewards_or_advantages: torch.Tensor
            Shape (batch_size,) or (batch_size, 1), scalar reward/advantage for
            each rollout response.
        policy_log_probs: torch.Tensor
            Shape (batch_size, sequence_length), logprobs for each token.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style
            token-level reweighting and clipping; "gspo": do GSPO-style
            sequence-level reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        response_mask: torch.Tensor | None = None
            Optional shape (batch_size, sequence_length) mask over response
            tokens. Required for GSPO implementations that average the
            sequence-level log-ratio over response tokens only.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            per_token_policy_gradient_loss
                Shape (batch_size, sequence_length), the per-token
                policy-gradient loss (to be aggregated across the batch and
                sequence dimensions in the training loop).
            metadata
                Statistics from the underlying loss call, such as
                clip-fraction components.
    """ 
    if raw_rewards_or_advantages.dim() != 2:
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(dim = -1)
    if importance_reweighting_method == 'none':
        per_token_policy_gradient_loss =  raw_rewards_or_advantages * policy_log_probs # 注意当on-policy时，直接按照期望写出的loss没有参数，这时用策略梯度定理展开，
        return -per_token_policy_gradient_loss, {}
    importance = policy_log_probs - old_log_probs
    if importance_reweighting_method == 'noclip':
        per_token_policy_gradient_loss = torch.exp(importance) * raw_rewards_or_advantages 
        return -per_token_policy_gradient_loss, {}
    if importance_reweighting_method == 'grpo':
        token_importance = torch.exp(importance) 
        importance_top_clip = torch.where(token_importance > (1 + cliprange), 1 + cliprange, token_importance) 
        importance_clip = torch.where(importance_top_clip < (1 - cliprange), 1 - cliprange, importance_top_clip) 
        per_token_policy_gradient_loss = torch.minimum(token_importance * raw_rewards_or_advantages, importance_clip * raw_rewards_or_advantages)
        return -per_token_policy_gradient_loss, {}
    if importance_reweighting_method == 'gspo':
        response_length = torch.maximum(torch.sum(response_mask, dim=-1, keepdim=True), torch.ones_like(response_mask)) 
        token_importance = torch.exp(torch.sum(importance * response_mask, dim = 1, keepdim=True) / response_length) 
        per_token_policy_gradient_loss = torch.minimum(token_importance * raw_rewards_or_advantages, torch.clamp(token_importance, min=1-cliprange, max=1+cliprange) * raw_rewards_or_advantages)
        return -per_token_policy_gradient_loss, {}

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Aggregate the per-token policy-gradient loss according to the response
    mask and loss-normalization strategy.

    Args:
        per_token_policy_gradient_loss: torch.Tensor
            Shape (batch_size, sequence_length), the per-token policy-gradient
            loss (to be aggregated across the batch and sequence dimensions in
            the training loop).
        mask
            torch.Tensor of shape (batch_size, sequence_length) denoting which
            positions should be included in the loss.
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant.
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        loss: torch.Tensor
            A scalar containing the average loss. Make sure you can later call
            backward on this loss.
    """ 
    sequence_length = torch.sum(mask, dim=-1)
    sequence_length = torch.where(sequence_length < 1, 1, sequence_length)
    loss_per_sequence = torch.sum(per_token_policy_gradient_loss * mask, dim=-1)
    if  loss_normalization == "sequence":
         loss = torch.mean(loss_per_sequence / sequence_length) 
         return loss 
    if  loss_normalization == "constant":
        loss = torch.sum(loss_per_sequence) / normalization_constant 
        return loss

    # raise NotImplementedError

def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Execute forward-and-backward passes, with gradient_accumulation_steps
    microbatches.

    Args:
        model: PreTrainedModel
            HuggingFace model to train.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.
        optimizer: Optimizer
            Optimizer for the model.
        gradient_accumulation_steps: int
            Number of microbatches per optimizer step.
        max_grad_norm: float | None
            If not None, clip the gradient norm to this value before calling
            optimizer.step().
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        repeated_prompts: list[str]
            The prompts for the examples. The length of this list is
            rollout_batch_size, because the prompt for each example is repeated
            group_size times.
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            If mean, subtract the per-group mean reward; if none, do nothing.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            If std, divide by the per-group standard deviation; if none, do
            nothing; if mean, divide by the per-group mean reward.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style token-level
            reweighting and clipping; "gspo": do GSPO-style sequence-level
            reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant (fixed
            for all of training).
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            loss
                scalar tensor. The batch loss, adjusted for gradient
                accumulation. We return this so we can log it.
            metadata
                Dict with metadata from the underlying loss call, gradient norm
                before clipping, and any other statistics you might want to log.
    """ 
    tokenizer_response = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer) 
    device = next(model.parameters()).device
    input_ids, labels, response_mask = tokenizer_response['input_ids'].to(device), tokenizer_response['labels'].to(device), tokenizer_response['response_mask'].to(device) 

    rewards = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)[0].to(device)
    advantages, metadata = compute_group_normalized_rewards(rewards, group_size, baseline, advantage_eps, advantage_normalizer) 

    batch_size = len(repeated_prompts)
    micro_batch_size = batch_size // gradient_accumulation_steps 

    optimizer.zero_grad() 
    total_loss = 0
    for micro_start in range(0, batch_size, micro_batch_size):
        micro_end = micro_start + micro_batch_size 
        micro_input_ids, micro_labels, micro_response_mask = input_ids[micro_start : micro_end], labels[micro_start : micro_end], response_mask[micro_start : micro_end]
        micro_response_log_probs =  get_response_log_probs(model, micro_input_ids, micro_labels, True)
        micro_log_probs, micro_token_entropy = micro_response_log_probs['log_probs'], micro_response_log_probs['token_entropy'] 
        micro_advantages = advantages[micro_start : micro_end] 
        if old_log_probs != None:
            micro_old_log_probs = old_log_probs[micro_start : micro_end]
        else:
            micro_old_log_probs = None 
        if baseline == 'none':
            baseline_mask = (micro_advantages != 0)
            micro_advantages = micro_advantages[baseline_mask]
            micro_log_probs = micro_log_probs[baseline_mask] 
            micro_response_mask = micro_response_mask[baseline_mask] 
            if micro_old_log_probs != None:
                micro_old_log_probs = micro_old_log_probs[baseline_mask]
        per_token_policy_gradient_loss, loss_meta = compute_policy_gradient_loss(micro_advantages, micro_log_probs, importance_reweighting_method, micro_old_log_probs, cliprange, micro_response_mask) 
        micro_agg_loss =  aggregate_loss_across_microbatch(per_token_policy_gradient_loss, micro_response_mask, loss_normalization, normalization_constant) 
        if loss_normalization == 'sequence':
            micro_agg_loss = micro_agg_loss / gradient_accumulation_steps  

        micro_agg_loss.backward()
        total_loss += micro_agg_loss.data 

    grad_norm = None
    if max_grad_norm != None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm) 
    optimizer.step() 
    optimizer.zero_grad()

    return total_loss, {'grad_norm': grad_norm}
        