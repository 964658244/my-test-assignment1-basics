"""
文本生成脚本：使用训练好的 Transformer 模型生成文本

作业要求（Deliverables）：
1. ✓ 根据用户提供的 prompt 生成补全，直到遇到 <EOS> token
2. ✓ 允许用户控制最大生成 token 数量
3. ✓ 支持 temperature scaling
4. ✓ 支持 Top-p (nucleus) sampling

核心概念 - 自回归生成：
- 训练时：输入文本 → 模型预测下一个token的概率分布 → 计算loss
- 生成时：输入提示文本 → 模型预测下一个token → 将预测的token加入输入 → 重复
"""

import torch
import torch.nn as nn
import numpy as np
import os
from tokenizers import Tokenizer
from collections import OrderedDict

from cs336_basics.mymodule.transformer import *


# ============================================================================
# 第一部分：工具函数（相对简单，建议先实现这些）
# ============================================================================

def load_tokenizer(tokenizer_path: str) -> Tokenizer:
    """
    加载训练时保存的tokenizer

    思考题：为什么必须使用训练时的tokenizer，而不能重新训练一个新的？

    提示：想想 vocab_size 和 token→ID 的映射关系
    """
    # TODO: 一行代码，使用 Tokenizer.from_file()
    return Tokenizer.from_file(tokenizer_path)


def encode_prompt(text: str, tokenizer: Tokenizer) -> list[int]:
    """
    将文本编码为token ID列表

    输出：一个整数列表，例如 [42, 103, 5, 89, ...]

    思考题：为什么这里返回 list[int] 而不是 tensor？
    提示：tensor 的创建放在哪里更合适？
    """
    # TODO: 使用 tokenizer.encode() 方法，返回 .ids
    return tokenizer.encode(text).ids
    


def decode_tokens(token_ids: list[int], tokenizer: Tokenizer) -> str:
    """
    将token ID列表解码为文本

    用于将生成的token序列转回可读文本
    """
    # TODO: 使用 tokenizer.decode() 方法
    return tokenizer.decode(token_ids)


# ============================================================================
# 第二部分：采样函数（核心！需要仔细理解）
# ============================================================================

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = None,
) -> int:
    """
    从模型输出的logits中采样下一个token

    参数说明：
        logits: 形状为 (vocab_size,) 的tensor，每个词的"得分"
        temperature: 控制随机性的参数
        top_p: nucleus sampling 的阈值 (0, 1]

    ─────────────────────────────────────────────────────────────
    知识点1: Temperature Scaling
    ─────────────────────────────────────────────────────────────

    数学公式：prob = softmax(logits / temperature)

    - temperature → 0:  分布变得极端，几乎总是选最高概率的token（贪婪解码）
    - temperature = 1:  标准softmax，不改变分布
    - temperature > 1:  分布变平滑，生成更多样化

    思考：为什么除以 temperature 会产生这个效果？
    提示：softmax 是指数函数，想想 e^(x/T) 当 T 变大变小时会发生什么

    ─────────────────────────────────────────────────────────────
    知识点2: Top-p (Nucleus) Sampling
    ─────────────────────────────────────────────────────────────

    核心思想：不从所有token中采样，只从"累积概率达到p的最小token集合"中采样

    举例（假设 p=0.9）：
        token   概率    累积概率
        "the"   0.40    0.40
        "a"     0.30    0.70
        "one"   0.15    0.85
        "some"  0.08    0.93  ← 达到0.9，在这里截断
        "that"  0.05    0.98
        ...     ...

    只保留前4个token，重新归一化后采样

    为什么这样做？
    - 避免采样到概率极低的token（可能是模型错误）
    - 比top-k更灵活：自动适应分布的"陡峭程度"

    ─────────────────────────────────────────────────────────────
    实现步骤提示
    ─────────────────────────────────────────────────────────────

    1. 处理 temperature=0 的特殊情况（贪婪解码）

    2. 应用 temperature scaling：
       scaled_logits = logits / temperature

    3. 计算 softmax 得到概率分布 probs

    4. 如果指定了 top_p：
       a) 将 probs 按降序排序
       b) 计算累积和 cumsum
       c) 找到累积和首次超过 p 的位置
       d) 将该位置之后的概率设为 0
       e) 重新归一化（使概率和为1）

    5. 从最终的概率分布中采样一个token

    有用的PyTorch函数：
    - torch.softmax(logits, dim=-1)
    - torch.sort(probs, descending=True)
    - torch.cumsum(sorted_probs, dim=-1)
    - torch.multinomial(probs, num_samples=1)
    """
    # TODO: 按照上面的步骤实现
    if temperature == 0:
        return torch.argmax(logits).item()
    
    scaled_logits = logits / temperature

    # probs = torch.softmax(scaled_logits, dim=-1)
    probs = softmax(scaled_logits, dim=-1)

    # get accumulated top p probs
    if top_p is not None:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # find the cutoff index where cumulative_probs exceeds top_p
        for item in range(len(cumulative_probs)):
            if cumulative_probs[item] > top_p:
                cutoff_index = item
                break
        
        # set probabilities beyond the cutoff index to 0
        sorted_probs[cutoff_index + 1:] = 0.0

        # re-normalize the probabilities
        sorted_probs = sorted_probs / torch.sum(sorted_probs)

        # sampling from the top-p filtered distribution
        sampled_token_index = torch.multinomial(sorted_probs, num_samples=1)

        sampled_token = sorted_indices[sampled_token_index].item()

        return sampled_token


# ============================================================================
# 第三部分：模型加载（需要理解训练时保存的格式）
# ============================================================================

def load_model(
    checkpoint_path: str,
    model_config: dict,
    device: torch.device
) -> TransformerLM:
    """
    从检查点加载模型

    需要回顾 training_loop.py 中是如何保存模型的：

        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss.item(),
        }, checkpoint_path)

    所以检查点是一个字典，'model_state_dict' 包含所有权重

    ─────────────────────────────────────────────────────────────
    关键问题：如何创建模型实例？
    ─────────────────────────────────────────────────────────────

    回顾 TransformerLM.__init__ 的参数：
        vocab_size, context_length, d_model, num_layers,
        num_heads, d_ff, rope_theta, weights

    问题：weights 参数应该传什么？

    选项A：传一个空字典 {}
    选项B：传 model_state_dict

    思考：模型内部如何使用 weights？创建后还需要做什么？

    提示：回顾 training_loop.py 第186-189行的逻辑
    """
    # TODO:
    # 1. 加载检查点：checkpoint = torch.load(...)
    # 2. 获取 state_dict
    # 3. 创建模型实例（weights参数怎么处理？）
    # 4. 将模型移到目标设备
    # 5. 调用 model.eval()
    checkpoint = torch.load(checkpoint_path, map_location=device)

    expected_keys = [
    f'layers.{i}.{suffix}'
    for i in range(model_config["num_layers"])
    for suffix in [
        'attn.q_proj.weight',
        'attn.k_proj.weight',
        'attn.v_proj.weight',
        'attn.output_proj.weight',
        'ln1.weight',
        'ffn.w1.weight',
        'ffn.w2.weight',
        'ffn.w3.weight',
        'ln2.weight'
        ]
    ]

    safe_key_dict = {k: k.replace('.', '_') for k in expected_keys}

    model_state_dict = [(k, checkpoint[safe_key_dict[k]]) for k in expected_keys]
    model_state_dict.append(('token_embeddings.weight', checkpoint['token_embeddings_weight']))
    model_state_dict.append(('ln_final.weight', checkpoint['ln_final_weight']))
    model_state_dict.append(('lm_head.weight', checkpoint['lm_head_weight']))

    # print(model_state_dict)

    model_state_dict = OrderedDict(model_state_dict)

    # print(model_state_dict.keys())

    model = TransformerLM(
        vocab_size=model_config["vocab_size"],
        context_length=model_config["context_length"],
        d_model=model_config["d_model"],
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        d_ff=model_config["d_ff"],
        rope_theta=model_config["rope_theta"],
        weights=model_state_dict,
        device=device
    )
    model.eval()

    return model


# ============================================================================
# 第四部分：生成主循环
# ============================================================================

def generate_text(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    context_length: int = 128,
    temperature: float = 1.0,
    top_p: float = 0.9,
    eos_token_id: int = None,
    device: torch.device = torch.device("cpu")
) -> str:
    """
    核心生成函数 - 自回归生成的主循环

    参数：
        model: 训练好的语言模型
        tokenizer: 用于编码/解码
        prompt: 用户输入的提示文本
        max_new_tokens: 最多生成多少个新token
        context_length: 模型支持的最大序列长度
        temperature: 采样温度
        top_p: nucleus sampling 阈值
        eos_token_id: 结束符的token ID（生成到这个token就停止）
        device: 计算设备

    ─────────────────────────────────────────────────────────────
    自回归生成的流程图
    ─────────────────────────────────────────────────────────────

    输入: "Once upon a time"
         ↓
    [编码为 token IDs: [42, 103, 5, 89]]
         ↓
    [模型前向传播] → logits 形状: (1, 4, vocab_size)
         ↓
    [取最后一个位置的 logits: (1, vocab_size)]
         ↓
    [采样] → 新 token ID: 201 ("there")
         ↓
    [加入序列: [42, 103, 5, 89, 201]]
         ↓
    [检查是否达到停止条件]
         ↓
    [重复...]
         ↓
    [解码为文本输出]

    ─────────────────────────────────────────────────────────────
    需要处理的关键问题
    ─────────────────────────────────────────────────────────────

    1. 序列长度限制
       如果当前序列长度 >= context_length，怎么办？
       提示：保留最近的 context_length 个token

    2. 模型输入形状
       TransformerLM.forward 期望什么形状？
       答案：(batch_size, sequence_length)
       生成时 batch_size = ?

    3. 取哪个位置的输出
       模型输出形状 (batch, seq_len, vocab_size)
       我们需要哪个位置来预测下一个token？

    4. 停止条件
       - 生成了 eos_token（如果提供了）
       - 达到 max_new_tokens
    """
    # TODO: 实现生成循环
    #
    # 建议结构：
    #
    # 1. 编码 prompt
    #
    # 2. for i in range(max_new_tokens):
    #      a) 检查/处理序列长度
    #      b) 准备模型输入（tensor化，移到device）
    #      c) 前向传播
    #      d) 取最后一个位置的 logits
    #      e) 采样下一个 token
    #      f) 加入序列
    #      g) 检查是否是 eos_token，是则跳出
    #
    # 3. 解码并返回

    # 1. encode prompt
    encoded_prompt = encode_prompt(prompt, tokenizer)

    # 2. generation loop
    for i in range(max_new_tokens):
        # a) check/handle sequence length
        if len(encoded_prompt) >= context_length:
            encoded_prompt = encoded_prompt[-context_length:]

        # b) prepare model input
        input_ids = torch.tensor([encoded_prompt], device=device)

        # c) forward pass
        with torch.no_grad():
            logits = model(input_ids)

        # d) take the last position's logits
        last_logits = logits[0, -1, :]

        # e) sample next token
        next_token_id = sample_next_token(last_logits, temperature, top_p)

        # f) append to sequence
        encoded_prompt.append(next_token_id)

        # g) check for eos_token
        if eos_token_id is not None and next_token_id == eos_token_id:
            break

    # 3. decode and return
    generated_text = decode_tokens(encoded_prompt, tokenizer)
    return generated_text


# ============================================================================
# 第五部分：主函数
# ============================================================================

def main():
    """
    主函数：整合所有组件，完成一次文本生成

    你需要：
    1. 定义配置（与训练时一致！）
    2. 加载 tokenizer
    3. 加载模型
    4. 定义 prompt
    5. 调用 generate_text
    6. 打印结果
    """
    # ===== 配置 =====
    # 注意：这些参数必须与训练时一致！
    # 去看 training_loop.py 末尾的训练参数
    config = {
        "vocab_size": 10000,       # 会被 tokenizer 的实际值覆盖
        "context_length": 256,
        "d_model": 384,
        "num_layers": 4,
        "num_heads": 6,
        "d_ff": 1024,
        "rope_theta": 10000.0,
    }

    checkpoint_path = "./checkpoints_low_resource/final_model.pt"
    tokenizer_path = "./checkpoints_low_resource/tokenizer/tokenizer.json"

    # ===== 生成参数 =====
    prompt = "Once upon a time"
    prompt = "One sunny day, a woman called yingwang"
    max_new_tokens = 200
    temperature = 0.8
    top_p = 0.9

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TODO: 调用上面的函数完成生成

    model = load_model(checkpoint_path, config, device)

    tokenizer = load_tokenizer(tokenizer_path)

    eos_token_id = tokenizer.token_to_id("<|endoftext|>")

    generated_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        context_length=config["context_length"],
        temperature=temperature,
        top_p=top_p,
        eos_token_id=eos_token_id,
        device=device
    )

    print("Prompt:")
    print(prompt)
    print("Generated Text:")
    print(generated_text)


if __name__ == "__main__":
    main()


# ============================================================================
# 学习检查点 - 先回答这些问题再开始写代码
# ============================================================================
"""
问题1: 自回归生成
------------------
为什么生成时需要逐个token预测，而不是像训练时那样一次处理整个序列？
提示：想想训练时我们有什么，生成时我们有什么
答：训练时看似是一次处理整个训练，实际在每个样本训练时，目标也只是一个token。生成时每次也是根据已有的token以及之前生成的token新生成一个 token。


问题2: Temperature
------------------
假设 logits = [2.0, 1.0, 0.1]，计算：
- temperature = 1.0 时的概率分布
- temperature = 0.5 时的概率分布
- temperature = 2.0 时的概率分布

哪个分布更"尖锐"？哪个更"平滑"？
答：temperature = 2.0，temperature scaled softmax(i, t)= exp(i/t)/sigma(exp(i/t)) = exp(i/t) /  (e + e^1/2 + e^1/20)
temperature 2.0的分布更平滑，temperature 0.5的分布更尖锐。temperature越大，原本logits之间的差距就拉的越小。


问题3: Top-p vs Top-k
---------------------
top_k=10 和 top_p=0.9 的区别是什么？
什么情况下它们会选择相同数量的token？
什么情况下 top_p 会选择更多或更少的token？
答：top k = 10 是选择概率前10的token并随机选取一个，top p = 0.9 是选择概率大于0.9的所有token并随机选取一个
当概率大于0.9的数量等于10时，他们会选择相同数量的token；当概率大于p的数量多余或少于k时


问题4: 模型输出
---------------
模型输入形状 (1, 5, 256)，输出形状是什么？
为什么我们只需要最后一个位置的输出？
答：输出形状是（1，256）
因为只有最后一个位置的输出是新生成的目标token y


问题5: 序列长度
---------------
如果 context_length=128，当前已生成了130个token，怎么办？
截断时应该保留前128个还是后128个？为什么？
答：应该保留前128个，不知道为什么


问题6: EOS token
----------------
EOS token 是什么？为什么生成到它就要停止？
你的 tokenizer 有 EOS token 吗？如何获取它的 ID？

答：EOS token就是停止符号，表示这个就是回答的终点。
我的tokenizer有EOS token <|endoftext|>；可能要在一开始编入tokenizer时就记录？
"""
