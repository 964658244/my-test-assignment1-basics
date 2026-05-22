# 导入所需模块
from cs336_basics.mymodule.train import *
from cs336_basics.mymodule.transformer import *
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json
import time
import logging
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
import sys
import swanlab


def training_loop(
    data_path: str,
    val_data_path: str = None,
    vocab_size: int = 5000,
    special_tokens: list = ["<|endoftext|>"],
    context_length: int = 128,
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    d_ff: int = 512,
    rope_theta: float = 10000.0,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    num_epochs: int = 10,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    checkpoint_dir: str = "./checkpoints",
    log_interval: int = 100,
    eval_interval: int = 500,
    save_interval: int = 1000,
    resume_from: str = None,
    use_memmap: bool = True,
    force_preprocess: bool = False,

    subset_ratio=0.01,           # 新增：使用数据子集比例
    max_steps_per_epoch=5000,     # 新增：每个 epoch 最大步数
    val_max_batches=50,           # 新增：验证时最大 batch 数
    use_amp=True,                 # 新增：是否使用混合精度
):
    # ------------------------- 1. 设置日志和输出目录 -------------------------
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=logging.INFO,
        handlers=[
            logging.FileHandler(os.path.join(checkpoint_dir, "train.log")),
            logging.StreamHandler()
        ]
    )
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device(device)

    # ------------------------- 2. 准备 Tokenizer（HuggingFace 实现） -------------------------
    tokenizer_dir = os.path.join(checkpoint_dir, "tokenizer")
    os.makedirs(tokenizer_dir, exist_ok=True)

    if not os.path.exists(os.path.join(tokenizer_dir, "tokenizer.json")):
        logging.info("Training HuggingFace BPE tokenizer...")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            min_frequency=2,
            show_progress=True
        )
        files = [data_path]
        tokenizer.train(files, trainer)
        tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
        logging.info(f"Tokenizer trained and saved to {tokenizer_dir}")
    else:
        logging.info("Loading existing tokenizer...")
        tokenizer = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))

    vocab_size_actual = tokenizer.get_vocab_size()
    logging.info(f"Tokenizer loaded, vocab size: {vocab_size_actual}")

    def encode_text(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    # ------------------------- 3. 准备数据集 -------------------------
    class TextDataset(Dataset):
        def __init__(self, file_path, encode_func, context_length, force_preprocess=False):
            self.encode_func = encode_func
            self.context_length = context_length
            token_file = file_path + ".tokens.bin"
            if force_preprocess or not os.path.exists(token_file):
                self._preprocess(file_path, token_file, encode_func)
            self.tokens = np.memmap(token_file, dtype=np.uint16, mode='r')

        def _preprocess(self, file_path, token_file, encode_func):
            chunk_size = 102400 * 1024
            with open(token_file, 'wb') as f_out:
                with open(file_path, 'r', encoding='utf-8') as f_in:
                    while True:
                        text_chunk = f_in.read(chunk_size)
                        if not text_chunk:
                            break
                        token_ids = encode_func(text_chunk)
                        arr = np.array(token_ids, dtype=np.uint16)
                        arr.tofile(f_out)

        def __len__(self):
            return max(0, len(self.tokens) - self.context_length)

        def __getitem__(self, idx):
            x = self.tokens[idx : idx + self.context_length - 1]
            y = self.tokens[idx + 1 : idx + self.context_length]
            return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

    train_dataset = TextDataset(data_path, encode_text, context_length, force_preprocess=force_preprocess)

    # 创建数据集时应用 subset_ratio
    if subset_ratio < 1.0:
        total_len = len(train_dataset)
        subset_len = int(total_len * subset_ratio)
        indices = torch.randperm(total_len)[:subset_len]
        train_dataset = torch.utils.data.Subset(train_dataset, indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    if val_data_path:
        val_dataset = TextDataset(val_data_path, encode_text, context_length, force_preprocess=force_preprocess)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

        # 卡住验证集只取前 10 个 batch，避免过长时间等待（可根据需要调整）
        import itertools
        val_loader = list(itertools.islice(val_loader, 10))
    else:
        val_loader = None

    logging.info(f"Training samples: {len(train_dataset)}")

    # ------------------------- 4. 构建模型与参数注册（关键修改） -------------------------
    def init_weights(shape, std=0.02):
        return torch.randn(shape) * std

    weight_keys = {
        'token_embeddings.weight': (vocab_size_actual, d_model),
    }
    for layer_idx in range(num_layers):
        weight_keys[f'layers.{layer_idx}.attn.q_proj.weight'] = (d_model, d_model)
        weight_keys[f'layers.{layer_idx}.attn.k_proj.weight'] = (d_model, d_model)
        weight_keys[f'layers.{layer_idx}.attn.v_proj.weight'] = (d_model, d_model)
        weight_keys[f'layers.{layer_idx}.attn.output_proj.weight'] = (d_model, d_model)
        weight_keys[f'layers.{layer_idx}.ln1.weight'] = (d_model,)
        # 修正 FFN 权重形状
        weight_keys[f'layers.{layer_idx}.ffn.w1.weight'] = (d_ff, d_model)   # 原为 (d_model, d_ff)
        weight_keys[f'layers.{layer_idx}.ffn.w2.weight'] = (d_model, d_ff)   # 原为 (d_ff, d_model)
        weight_keys[f'layers.{layer_idx}.ffn.w3.weight'] = (d_ff, d_model)   # 原为 (d_model, d_ff)
        weight_keys[f'layers.{layer_idx}.ln2.weight'] = (d_model,)
    weight_keys['ln_final.weight'] = (d_model,)
    weight_keys['lm_head.weight'] = (vocab_size_actual, d_model)

    params = {}
    for key, shape in weight_keys.items():
        tensor = init_weights(shape)
        params[key] = nn.Parameter(tensor)  # 包装为 Parameter，但仍留在 CPU

    # 创建模型（先不移动到 device，留在 CPU）
    model = TransformerLM(
        vocab_size=vocab_size_actual,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta,
        weights=params          # 此时 model.weights 指向 params 中的张量（尚未注册）
    )

    # 注册参数到模型（使优化器能看到它们）
    for name, param in params.items():
        safe_name = name.replace('.', '_')
        model.register_parameter(safe_name, param)

    # 关键步骤：将 model.weights 字典中的张量替换为已注册的参数
    # 这样前向传播时 model.weights 访问的就是注册的参数，设备移动也会同步
    for name in list(model.weights.keys()):
        safe_name = name.replace('.', '_')
        registered_param = getattr(model, safe_name)  # 获取注册的参数
        model.weights[name] = registered_param        # 替换为同一份张量

    # 现在将整个模型（包括所有注册参数）移动到目标设备
    model = model.to(device)

    # 加载检查点（如果有）
    if resume_from:
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    # ------------------------- 5. 定义优化器和损失函数 -------------------------
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs * len(train_loader))

    start_epoch = 0
    global_step = 0
    if resume_from:
        checkpoint = torch.load(resume_from, map_location=device)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        global_step = checkpoint['global_step']
        logging.info(f"Resumed from checkpoint {resume_from}, epoch {start_epoch}, step {global_step}")

    # ------------------------- 6. 训练循环 -------------------------
    logging.info("Starting training...")
    model.train()
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        total_loss = 0.0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # 限制每个 epoch 的最大步数（可选）
            if batch_idx >= max_steps_per_epoch:
                break

            inputs, targets = inputs.to(device), targets.to(device)

            logits = model(inputs)  # 前向传播，此时 model.weights 中的张量已在正确设备
            loss = criterion(logits.view(-1, vocab_size_actual), targets.view(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            global_step += 1

            if global_step % log_interval == 0:
                avg_loss = total_loss / log_interval
                lr = optimizer.param_groups[0]['lr']
                logging.info(f"Epoch {epoch+1} | Step {global_step} | Loss: {avg_loss:.4f} | LR: {lr:.2e}")
                total_loss = 0.0
                swanlab.log({"total loss": avg_loss})

            if val_loader is not None and global_step % eval_interval == 0:
                print(f"[DEBUG] Step {global_step}: Starting validation...")
                sys.stdout.flush()

                model.eval()
                val_loss = 0.0
                num_val_batches = 0
                with torch.no_grad():
                    for val_inputs, val_targets in val_loader:
                        val_inputs, val_targets = val_inputs.to(device), val_targets.to(device)
                        val_logits = model(val_inputs)
                        val_loss += criterion(val_logits.view(-1, vocab_size_actual), val_targets.view(-1)).item()
                        num_val_batches += 1
                val_loss /= num_val_batches
                logging.info(f"Validation Loss at step {global_step}: {val_loss:.4f}")
                model.train()
                print(f"[DEBUG] Validation finished.")
                swanlab.log({"valid loss": val_loss})

            if global_step % save_interval == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f"step_{global_step}.pt")
                torch.save({
                    'epoch': epoch,
                    'global_step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                }, checkpoint_path)
                logging.info(f"Checkpoint saved to {checkpoint_path}")


        epoch_time = time.time() - epoch_start_time
        logging.info(f"Epoch {epoch+1} completed in {epoch_time:.2f}s")

    logging.info("Training finished.")
    final_path = os.path.join(checkpoint_dir, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    logging.info(f"Final model saved to {final_path}")

if __name__ == "__main__":
    # add swanlab
    run = swanlab.init(
        # 设置项目名
        project="my-assignment1-transformer",
        
        # 设置超参数
        config={
            "data_path": r"/media/lixinxing/新加卷/Documents/vs_code_documents/assignment1-basics-main/data/TinyStories/TinyStoriesV2-GPT4-train.txt",
            "val_data_path": r"/media/lixinxing/新加卷/Documents/vs_code_documents/assignment1-basics-main/data/TinyStories/TinyStoriesV2-GPT4-valid.txt",
            "vocab_size": 5000,
            "special_tokens": ["<|endoftext|>"],
            "context_length": 128,
            "d_model": 256,
            "num_layers": 3,
            "num_heads": 4,
            "d_ff": 640,
            "rope_theta": 10000.0,
            "batch_size": 96,
            "learning_rate": 3e-4,
            "weight_decay": 0.1,
            "num_epochs": 1,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "checkpoint_dir": "./checkpoints",
            "log_interval": 100,
            "eval_interval": 500,
            "save_interval": 1000,
            "resume_from": None,
            "use_memmap": True
        }
    )

    training_loop(
        run.config
    )

    swanlab.finish()

    # training_loop(
    #     data_path=r"/media/lixinxing/新加卷/Documents/vs_code_documents/assignment1-basics-main/data/TinyStories/TinyStoriesV2-GPT4-train.txt",
    #     val_data_path=r"/media/lixinxing/新加卷/Documents/vs_code_documents/assignment1-basics-main/data/TinyStories/TinyStoriesV2-GPT4-valid.txt",
    #     vocab_size=5000,
    #     special_tokens=["<|endoftext|>"],
    #     context_length=128,
    #     d_model=256,
    #     num_layers=3,
    #     num_heads=4,
    #     d_ff=512,
    #     rope_theta=10000.0,
    #     batch_size=96,
    #     learning_rate=3e-4,
    #     weight_decay=0.1,
    #     num_epochs=1,
    #     device="cuda" if torch.cuda.is_available() else "cpu",
    #     checkpoint_dir="./checkpoints",
    #     log_interval=100,
    #     eval_interval=500,
    #     save_interval=1000,
    #     resume_from=None,
    #     use_memmap=True
    # )