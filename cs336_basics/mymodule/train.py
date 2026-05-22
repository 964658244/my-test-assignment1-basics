import torch
import torch.nn as nn
from einops import rearrange
import math


def cross_entropy(inputs, targets):
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.
    1/(batch_size * seq_len) * ∑∑[log(∑(exp(o(v)))) - o(x)]

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    # subtract the largest element in total batch for numerical stability
    sub_inputs = inputs - inputs.max(dim=-1, keepdim=True).values

    # get target item prob in inputs from targets
    target_inputs = torch.tensor([sub_inputs[seq_index][targets[seq_index]] for seq_index in range(len(sub_inputs))])

    # o(v)
    o_v = torch.exp(sub_inputs).sum(dim=-1)

    # total loss for all items in batch
    total_loss = torch.log(o_v) - target_inputs

    # average loss for each item in batch
    avg_loss = total_loss.mean()

    return avg_loss


class AdamW(torch.optim.Optimizer):
    """
    """
    def __init__(self, params, lr: float, weight_decay: float, betas, eps: float):
        """Initialize the AdamW optimizer.

        Args:
            alpha (float): Learning rate.
            beta1 (float): Exponential decay rate for the first moment estimates.
            beta2 (float): Exponential decay rate for the second moment estimates.
            eps (float): A small constant for numerical stability.
            weight_decay (float): Weight decay coefficient.
            params: Iterable of parameters to optimize or dicts defining parameter groups.
        """
        defaults = dict(alpha=lr, beta1=betas[0], beta2=betas[1], eps=eps, weight_decay=weight_decay)
        super(AdamW, self).__init__(params, defaults)

    def step(self, closure=None):
        """
        """
        if closure is not None:
            closure()

        if self.defaults['alpha'] is None:
            raise ValueError("Learning rate must be specified for AdamW optimizer.")

        for group in self.param_groups:
            lr = group['alpha']
            beta1 = group['beta1']
            beta2 = group['beta2']
            eps = group['eps']
            weight_decay = group['weight_decay']
            for param in group['params']:
                if param.grad is None:
                    continue
                
                grad = param.grad.data

                state = self.state[param]

                # if state is not initialized, initial it
                if len(state) == 0:
                    # retore step num
                    state["step"] = 0
                    
                    # restore sigma m
                    state["sigma_m"] = torch.zeros_like(param.data)

                    # restore sigma v
                    state["sigma_v"] = torch.zeros_like(param.data)


                state["step"] += 1
                step = state['step']

                sigma_m = state["sigma_m"]
                sigma_v = state["sigma_v"]
        
                sigma_m.mul_(beta1).add_(1 - beta1, grad)
                sigma_v.mul_(beta2).add_(1 - beta2, grad.pow(2))

                # 偏差校正
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                m_hat = sigma_m / bias_correction1
                v_hat = sigma_v / bias_correction2

                # 关键修复：AdamW的权重衰减处理
                # 1. 计算更新量 = m_hat / (sqrt(v_hat) + eps) + weight_decay * param
                # 2. 直接应用到参数上
                update = m_hat / (v_hat.sqrt() + eps) + weight_decay * param.data
                param.data = param.data - lr * update

    def zero_grad(self):
        """Set the gradients of all optimized parameters to zero.
        """
        for group in self.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    param.grad.detach_()
                    param.grad.zero_()


def lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    """
    (Warm-up) If t<Tw, then alpha_t = t / Tw * alpha_max
    (Cosine annealing) If Tw <= t <= Tc, then alpha_t = alpha_min + 1/2 * (1 + cos((t - Tw) / (Tc - Tw))) * (alpha_max - alpha_min)
    (Post-annealing) If t>Tc, then alpha_t = alpha_min.
    """
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    elif (it <= cosine_cycle_iters) and (it >= warmup_iters):
        return min_learning_rate + 1/2 * (1 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi)) * (max_learning_rate - min_learning_rate)
    elif it > cosine_cycle_iters:
        return min_learning_rate


def gradient_clipping(parameters, max_l2_norm):
    """
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return

    l2_norm = 0.0
    for g in grads:
        l2_norm += math.pow(g, 2)
    l2_norm = l2_norm.sqrt(l2_norm)

    if l2_norm < max_l2_norm:
        return grads
    else:
        return grads * max_l2_norm / (l2_norm + 1e-6)

    
def save_checkpoint(model, optimizer, iteration, out):
    """
    Save the current checkpoint of the model.
    """
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, out)


def load_checkpoint(src, model, optimizer):
    """
    Load a checkpoint and restore the model and optimizer states.
    """
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    iteration = checkpoint['iteration']
    return iteration


def get_batch(dataset, batch_size, context_length, device):
    """
    get_batch should return a tuple of two tensors. The first tuple item is x, the second tuple item is y. 
    Args:
        dataset: A 1D tensor containing the dataset from which to sample.
        batch_size: The number of sequences in each batch.
        context_length: The length of each sequence in the batch.
        device: The device on which to place the output tensors.
    Returns:
        A tuple of two tensors (x, y).
    """
    dataset = torch.tensor(dataset, dtype=torch.long)
    # randomly sample batch_size starting indices from the dataset
    start_indices = torch.randint(0, len(dataset) - context_length, (batch_size,))

    # create x and y tensors
    x = torch.zeros((batch_size, context_length), dtype=torch.long)
    y = torch.zeros((batch_size, context_length), dtype=torch.long)

    for i in range(batch_size):
        start_index = start_indices[i]
        x[i] = dataset[start_index : start_index + context_length]
        y[i] = dataset[start_index + 1 : start_index + context_length + 1]

    return x.to(device), y.to(device)
    

