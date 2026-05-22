import torch
import torch.nn as nn
from einops import rearrange


class Linear(nn.Module):
    def __init__(self, d_in: int, d_out: int, device = None, dtype = None):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        
    def forward(self, weights: torch.Tensor, in_features: torch.Tensor) -> torch.Tensor:
        """
        Applies a linear transformation to the incoming data: y = xA^T + b

        Args:
            weights (torch.Tensor): The weight matrix of shape (d_out, d_in).
            in_features (torch.Tensor): The input features of shape (..., d_in).

        Returns:
            torch.Tensor: The transformed output of shape (..., d_out).
        """
        # # Perform the linear transformation
        transformed_weights = rearrange(weights, '... a b -> ... b a')
        out_features = torch.matmul(in_features, transformed_weights)
        return out_features


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, device = None, dtype = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
    def forward(self, weights: torch.Tensor, token_ids: torch.Tensor):
        """
        Args: 
            weights:
            token_ids:
        
        Returns:
            embeddings:
        """
        # embeddings = torch.full(token_ids.size()+(self.d_model,), 0, dtype=weights.dtype, device=weights.device)
        # for i in range(token_ids.size()[0]):
        #     for j in range(token_ids.size()[1]):
        #         embeddings[i][j] = weights[token_ids[i][j]]

        # return embeddings
        return weights[token_ids]

            
class Swiglu(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def _sigmoid(self, x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        return 1 / (1 + torch.exp(-beta * x))

    def _swish(self, x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        return x * self._sigmoid(x, beta)

    def forward(self,w1_weight: torch.Tensor, w2_weight: torch.Tensor, w3_weight: torch.Tensor, in_features: torch.Tensor) -> torch.Tensor:

        # print(w1_weight.shape, w2_weight.shape, w3_weight.shape, in_features.shape)
        return self.w2(w2_weight, self._swish(self.w1(w1_weight, in_features), 1) * self.w3(w3_weight, in_features))

        # w1 = torch.matmul(in_features, w1_weight.T)
        # w2 = torch.matmul(in_features, w2_weight)

        # return torch.matmul(self._swish(w1, 1) * w2, w3_weight)

        # return self.w2(self._swish(self.w1(w1_weight, in_features), 1) * self.w3(w3_weight, in_features), w2_weight)


class RMSNorm(nn.Module):
    """RMSNorm normalization layer.
    RMSNorm(a_i) = a_i / RMS(a) * g_i
    RMS(a) = sqrt(1 / d_model ∑ a_i^2 + eps)
    """
    def __init__(self, d_model: int, weights: torch.Tensor ,eps: float = 1e-5, device = None, dtype = None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weights = weights
        self.device = device
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(1 / self.d_model * torch.sum(torch.pow(x, 2), -1, keepdim=True) + self.eps)
        rmsn = x / rms * self.weights
        return rmsn


class SingletonDecorator:
    """
    implement singleton decorator
    """
    def __init__(self, cls):
        self.cls = cls
        self.instance = None

    def __call__(self, *args, **kwargs):
        if self.instance == None:
            self.instance = self.cls(*args, **kwargs)
        return self.instance


@SingletonDecorator
class RoPE(nn.Module):
    """
    Args:
        theta: float Θ value for the RoPE
        d_k: int dimension of query and key vectors
        max_seq_len: int Maximum sequence length that will be inputted
        device: torch.device | None = None Device to store the buffer on
    """
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        # pre-compute the cos and sin
        pos_i = torch.arange(max_seq_len, device=device).float()
        freq_d = 1 / (torch.pow(theta, torch.arange(0, d_k, 2, device=device).float() / d_k))
        freqs = torch.einsum('i,j->ji', freq_d, pos_i)
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)

        # restored sin and cos to the buffer
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # 1. [cos(m * theta), -sin(m * theta)]
        #    [sin(m * theta), cos(m * theta)]
        # 2. g(xm, xn, m-n) = RE[(W_q*x_m) * (W_k*x_n)^* * e^i(m-n)theta]
        # we will use 1, cause m-n in 2 will not be implemented

        x_even = x[..., ::2]
        x_odd = x[..., 1::2]

        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]

        out1 = cos * x_even - sin * x_odd
        out2 = sin * x_even + cos * x_odd

        return torch.stack([out1, out2], dim=-1).flatten(-2)


def softmax(in_features, dim):
    """
    Args:
        in_features:
        dim:    the dimension that we want to do softmax
    Returns:
        out_features:   features that replaced by softmax in dim
    """
    # 1. get max values in dim
    max_values = in_features.max(dim=dim, keepdim=True)[0]

    # 2. substract the max values in dim
    shifted_features = in_features - max_values

    # 3. sum exp
    exp_shifted_features = torch.exp(shifted_features)
    sum_exp_shifted_features = exp_shifted_features.sum(dim=dim, keepdim=True)

    return exp_shifted_features / sum_exp_shifted_features


def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None):
    """
    Args:
        Q: Float[Tensor, " ... queries d_k"]
        K: Float[Tensor, " ... keys d_k"]
        V: Float[Tensor, " ... values d_v"]
        mask: Bool[Tensor, " ... queries keys"]
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, rearrange(K, '... keys d_k -> ... d_k keys')) / torch.sqrt(torch.tensor(d_k, dtype=Q.dtype))

    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))

    attn_scores = softmax(scores, dim=-1)

    out_features = torch.matmul(attn_scores, V)

    return out_features


class multihead_self_attention(nn.Module):
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.x_q = Linear(d_model, d_model)
        self.x_k = Linear(d_model, d_model)
        self.x_v = Linear(d_model, d_model)
        self.x_o = Linear(d_model, d_model)

    def forward(self, q_proj_weight: torch.Tensor, k_proj_weight: torch.Tensor, v_proj_weight: torch.Tensor,
                o_proj_weight: torch.Tensor, in_features: torch.Tensor) -> torch.Tensor:
        Q = self.x_q(q_proj_weight, in_features)
        K = self.x_k(k_proj_weight, in_features)
        V = self.x_v(v_proj_weight, in_features)

        K_i = rearrange(K, '... seq_len (num_heads d_k) -> ... num_heads seq_len d_k', num_heads=self.num_heads, d_k=self.d_k)
        V_i = rearrange(V, '... seq_len (num_heads d_k) -> ... num_heads seq_len d_k', num_heads=self.num_heads, d_k=self.d_k)
        Q_i = rearrange(Q, '... seq_len (num_heads d_k) -> ... num_heads seq_len d_k', num_heads=self.num_heads, d_k=self.d_k)

        # causal mask
        seq_len = Q_i.size(-2)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=Q_i.device))
        causal_mask = rearrange(causal_mask, 'q k -> 1 1 q k')

        multihead_attn_i = scaled_dot_product_attention(Q_i, K_i, V_i, causal_mask)
        multihead_attn = rearrange(multihead_attn_i, '... num_heads seq_len d_k -> ... seq_len (num_heads d_k)', num_heads=self.num_heads, d_k=self.d_k)
        out = self.x_o(o_proj_weight, multihead_attn)

        return out


class causal_multihead_self_attention_with_rope(nn.Module):
    """
    1. causal need be implemented by mask
    2. RoPE need be implemented in each head's Q,K
    3. MultiHeadSelfAttention(x) = WoMultiHead(Q,K,V), where MultiHead(Q,K,V) = concat_head(head1, ..., headh) for headi = Attention(Qi,Ki,Vi)
    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens
    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
    """
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None, device=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.x_q = Linear(d_model, d_model)
        self.x_k = Linear(d_model, d_model)
        self.x_v = Linear(d_model, d_model)
        self.x_o = Linear(d_model, d_model)
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.d_k = d_model // num_heads
        self.rope = RoPE(theta, self.d_k, max_seq_len, device=device)

    def forward(self, q_proj_weight: torch.Tensor, k_proj_weight: torch.Tensor, v_proj_weight: torch.Tensor,
                o_proj_weight: torch.Tensor, in_features: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        #
        Q = self.x_q(q_proj_weight, in_features)
        K = self.x_k(k_proj_weight, in_features)
        V = self.x_v(v_proj_weight, in_features)

        K_i = rearrange(K, '... seq_len (num_heads d_k) -> ... num_heads seq_len d_k', num_heads=self.num_heads, d_k=self.d_k)
        V_i = rearrange(V, '... seq_len (num_heads d_k) -> ... num_heads seq_len d_k', num_heads=self.num_heads, d_k=self.d_k)
        Q_i = rearrange(Q, '... seq_len (num_heads d_k) -> ... num_heads seq_len d_k', num_heads=self.num_heads, d_k=self.d_k)

        # apply RoPE
        Q_i = self.rope(Q_i, token_positions)
        K_i = self.rope(K_i, token_positions)

        # causal mask
        seq_len = Q_i.size(-2)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=Q_i.device))
        causal_mask = rearrange(causal_mask, 'q k -> 1 1 q k')

        multihead_attn_i = scaled_dot_product_attention(Q_i, K_i, V_i, causal_mask)
        multihead_attn = rearrange(multihead_attn_i, '... num_heads seq_len d_k -> ... seq_len (num_heads d_k)', num_heads=self.num_heads, d_k=self.d_k)
        out = self.x_o(o_proj_weight, multihead_attn)

        return out


class TransformerBlock(nn.Module):
    """
    A Transformer block contains two 'sub-layers', one for the multihead self attention, and another for the feed-forward network.
    In each sublayer, we first perform RMSNorm, then the main operation (MHA/FF), finally adding in the residual connection.
    1. the first sub-layer:
        y = x + MultiHeadSelfAttention(RMSNorm(x))
    2. the second sub-layer:
        z = y + FFN(RMSNorm(y))
        
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    def __init__(self, d_model, num_heads, d_ff, weights, max_seq_len=None, theta=None, device=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.weights = weights

        self.rmsn1 = RMSNorm(d_model, weights['ln1.weight'])
        self.attn = causal_multihead_self_attention_with_rope(d_model, num_heads, max_seq_len, theta, device=device)

        self.rmsn2 = RMSNorm(d_model, weights['ln2.weight'])
        # Swiglu ffn constructed by three linear connection
        self.swiglu = Swiglu(d_model, d_ff)

    def forward(self, in_features, token_positions=None):
        # Implement the forward pass of the TransformerBlock here
        *b, seq_len, d_model = in_features.shape
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=in_features.device)
            for _ in range(len(b)):
                token_positions = token_positions.unsqueeze(0)
        x = in_features
        x = x + self.attn(self.weights['attn.q_proj.weight'], self.weights['attn.k_proj.weight'], self.weights['attn.v_proj.weight'],
                self.weights['attn.output_proj.weight'], self.rmsn1(in_features), token_positions)

        # # for ablation, we will not implement rmsn
        # x = x + self.attn(self.weights['attn.q_proj.weight'], self.weights['attn.k_proj.weight'], self.weights['attn.v_proj.weight'],
        #         self.weights['attn.output_proj.weight'], in_features, token_positions)

        # # for ablation, we will apply post-norm
        # x = self.rmsn1(x)
        
        # x = self.rmsn2(x)
        x = x + self.swiglu(self.weights['ffn.w1.weight'], self.weights['ffn.w2.weight'], self.weights['ffn.w3.weight'], self.rmsn2(x))

        # # for ablation, we will not implement rmsn
        # x = x + self.swiglu(self.weights['ffn.w1.weight'], self.weights['ffn.w2.weight'], self.weights['ffn.w3.weight'], x)

        # # for ablation, we will apply post-norm
        # x = self.rmsn2(x)

        return x


class TransformerLM(nn.Module):
    """
    Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    def __init__(self,  vocab_size: int,
                        context_length: int,
                        d_model: int,
                        num_layers: int,
                        num_heads: int,
                        d_ff: int,
                        rope_theta: float,
                        weights,
                        device=None,
                        ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.weights = weights
        self.device = device

        self.embedding = Embedding(vocab_size=vocab_size, d_model=d_model)
        # self.transformerBlocks = nn.ModuleList([
        #     TransformerBlock(d_model, num_heads, d_ff, weights, context_length, rope_theta) for i in range(num_layers)
        #     ])
        self.transformerBlocks = nn.ModuleList()
        for i in range(num_layers):
            layer_weights = {
                'attn.q_proj.weight': weights[f'layers.{i}.attn.q_proj.weight'],
                'attn.k_proj.weight': weights[f'layers.{i}.attn.k_proj.weight'],
                'attn.v_proj.weight': weights[f'layers.{i}.attn.v_proj.weight'],
                'attn.output_proj.weight': weights[f'layers.{i}.attn.output_proj.weight'],
                'ln1.weight': weights[f'layers.{i}.ln1.weight'],
                'ffn.w1.weight': weights[f'layers.{i}.ffn.w1.weight'],
                'ffn.w2.weight': weights[f'layers.{i}.ffn.w2.weight'],
                'ffn.w3.weight': weights[f'layers.{i}.ffn.w3.weight'],
                'ln2.weight': weights[f'layers.{i}.ln2.weight'],
            }
            self.transformerBlocks.append(
                TransformerBlock(d_model, num_heads, d_ff, layer_weights, context_length, rope_theta, device)
            )
        self.ln_final = RMSNorm(d_model, weights['ln_final.weight'])
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, in_indices):
        x = self.embedding(self.weights['token_embeddings.weight'], in_indices)

        for transformerBlock in self.transformerBlocks:
            x = transformerBlock(x)

        # for ablation, we will not implement final rmsn
        x = self.ln_final(x)

        x = self.lm_head(self.weights['lm_head.weight'], x)

        # out = softmax(x, -1)

        return x





