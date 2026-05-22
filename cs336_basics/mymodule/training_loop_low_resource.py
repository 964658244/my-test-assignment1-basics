from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.utils.data import DataLoader, Dataset, Subset

from cs336_basics.mymodule.transformer import TransformerLM

try:
    import swanlab
except ImportError:
    swanlab = None


class TextDataset(Dataset):
    def __init__(
        self,
        file_path: str,
        tokenizer: Tokenizer,
        context_length: int,
        token_cache_tag: str,
        force_preprocess: bool = False,
    ):
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.token_file = f"{file_path}.{token_cache_tag}.tokens.bin"

        if force_preprocess or not os.path.exists(self.token_file):
            self._preprocess()

        self.tokens = np.memmap(self.token_file, dtype=np.uint16, mode="r")

    def _preprocess(self) -> None:
        chunk_size = 100 * 1024 * 1024
        with open(self.token_file, "wb") as f_out:
            with open(self.file_path, "r", encoding="utf-8") as f_in:
                while True:
                    text_chunk = f_in.read(chunk_size)
                    if not text_chunk:
                        break
                    token_ids = self.tokenizer.encode(text_chunk, add_special_tokens=False).ids
                    np.asarray(token_ids, dtype=np.uint16).tofile(f_out)

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.context_length)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx : idx + self.context_length]
        y = self.tokens[idx + 1 : idx + 1 + self.context_length]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def setup_logger(checkpoint_dir: str) -> logging.Logger:
    os.makedirs(checkpoint_dir, exist_ok=True)
    logger = logging.getLogger("training_loop_low_resource")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(os.path.join(checkpoint_dir, "train.log"))
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def tokenizer_cache_tag(tokenizer_path: str) -> str:
    digest = hashlib.md5(Path(tokenizer_path).read_bytes()).hexdigest()
    return digest[:8]


def build_or_load_tokenizer(
    data_path: str,
    tokenizer_dir: str,
    vocab_size: int,
    special_tokens: list[str],
    logger: logging.Logger,
) -> tuple[Tokenizer, int, str]:
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer_path = os.path.join(tokenizer_dir, "tokenizer.json")

    if not os.path.exists(tokenizer_path):
        logger.info("Training HuggingFace BPE tokenizer...")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            min_frequency=2,
            show_progress=True,
        )
        tokenizer.train([data_path], trainer)
        tokenizer.save(tokenizer_path)
        logger.info("Tokenizer saved to %s", tokenizer_path)
    else:
        logger.info("Loading existing tokenizer from %s", tokenizer_path)

    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab_size_actual = tokenizer.get_vocab_size()
    cache_tag = tokenizer_cache_tag(tokenizer_path)
    return tokenizer, vocab_size_actual, cache_tag


def make_subset(dataset: Dataset, subset_ratio: float) -> Dataset:
    if subset_ratio >= 1.0:
        return dataset
    subset_len = max(1, int(len(dataset) * subset_ratio))
    return Subset(dataset, range(subset_len))


def build_model(
    vocab_size_actual: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    device: torch.device,
) -> TransformerLM:
    def init_parameter(shape: tuple[int, ...], std: float = 0.02) -> nn.Parameter:
        tensor = torch.empty(shape)
        nn.init.normal_(tensor, mean=0.0, std=std)
        return nn.Parameter(tensor)

    weight_shapes: dict[str, tuple[int, ...]] = {
        "token_embeddings.weight": (vocab_size_actual, d_model),
        "ln_final.weight": (d_model,),
        "lm_head.weight": (vocab_size_actual, d_model),
    }

    for layer_idx in range(num_layers):
        weight_shapes[f"layers.{layer_idx}.attn.q_proj.weight"] = (d_model, d_model)
        weight_shapes[f"layers.{layer_idx}.attn.k_proj.weight"] = (d_model, d_model)
        weight_shapes[f"layers.{layer_idx}.attn.v_proj.weight"] = (d_model, d_model)
        weight_shapes[f"layers.{layer_idx}.attn.output_proj.weight"] = (d_model, d_model)
        weight_shapes[f"layers.{layer_idx}.ln1.weight"] = (d_model,)
        weight_shapes[f"layers.{layer_idx}.ffn.w1.weight"] = (d_ff, d_model)
        weight_shapes[f"layers.{layer_idx}.ffn.w2.weight"] = (d_model, d_ff)
        weight_shapes[f"layers.{layer_idx}.ffn.w3.weight"] = (d_ff, d_model)
        weight_shapes[f"layers.{layer_idx}.ln2.weight"] = (d_model,)

    params = {name: init_parameter(shape) for name, shape in weight_shapes.items()}

    model = TransformerLM(
        vocab_size=vocab_size_actual,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta,
        weights=params,
    )

    for name, param in params.items():
        model.register_parameter(name.replace(".", "_"), param)

    model = model.to(device)
    sync_weight_references(model)
    return model


def sync_weight_references(model: TransformerLM) -> None:
    for name in list(model.weights.keys()):
        model.weights[name] = getattr(model, name.replace(".", "_"))

    for layer_idx, block in enumerate(model.transformerBlocks):
        layer_names = {
            "attn.q_proj.weight": f"layers.{layer_idx}.attn.q_proj.weight",
            "attn.k_proj.weight": f"layers.{layer_idx}.attn.k_proj.weight",
            "attn.v_proj.weight": f"layers.{layer_idx}.attn.v_proj.weight",
            "attn.output_proj.weight": f"layers.{layer_idx}.attn.output_proj.weight",
            "ln1.weight": f"layers.{layer_idx}.ln1.weight",
            "ffn.w1.weight": f"layers.{layer_idx}.ffn.w1.weight",
            "ffn.w2.weight": f"layers.{layer_idx}.ffn.w2.weight",
            "ffn.w3.weight": f"layers.{layer_idx}.ffn.w3.weight",
            "ln2.weight": f"layers.{layer_idx}.ln2.weight",
        }
        for short_name, full_name in layer_names.items():
            block.weights[short_name] = getattr(model, full_name.replace(".", "_"))
        block.rmsn1.weights = block.weights["ln1.weight"]
        block.rmsn2.weights = block.weights["ln2.weight"]

    model.ln_final.weights = getattr(model, "ln_final_weight")


def build_scheduler(
    optimizer: optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> optim.lr_scheduler.LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        if total_steps <= warmup_steps:
            return min_lr_ratio
        progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def evaluate(
    model: TransformerLM,
    val_loader: Optional[DataLoader],
    criterion: nn.Module,
    device: torch.device,
    vocab_size_actual: int,
    use_amp: bool,
    val_max_batches: Optional[int],
) -> Optional[float]:
    if val_loader is None:
        return None

    model.eval()
    total_val_loss = 0.0
    num_val_batches = 0
    amp_enabled = use_amp and device.type == "cuda"

    with torch.no_grad():
        for batch_idx, (val_inputs, val_targets) in enumerate(val_loader):
            if val_max_batches is not None and batch_idx >= val_max_batches:
                break
            val_inputs = val_inputs.to(device, non_blocking=True)
            val_targets = val_targets.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                val_logits = model(val_inputs)
                val_loss = criterion(
                    val_logits.reshape(-1, vocab_size_actual),
                    val_targets.reshape(-1),
                )
            total_val_loss += val_loss.item()
            num_val_batches += 1

    model.train()
    if num_val_batches == 0:
        return None
    return total_val_loss / num_val_batches


def save_checkpoint(
    checkpoint_path: str,
    model: TransformerLM,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LambdaLR,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    global_step: int,
    loss: float,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "loss": loss,
        },
        checkpoint_path,
    )


def training_loop(
    data_path: str,
    val_data_path: Optional[str] = None,
    vocab_size: int = 8000,
    special_tokens: Optional[list[str]] = None,
    context_length: int = 128,
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    d_ff: int = 768,
    rope_theta: float = 10000.0,
    batch_size: int = 64,   # 16
    grad_accum_steps: int = 4,
    learning_rate: float = 3e-4,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 200,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    num_epochs: int = 1,
    max_steps: Optional[int] = 5000, # 5000
    max_steps_per_epoch: Optional[int] = None,
    subset_ratio: float = 1.0,
    val_max_batches: Optional[int] = 20,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    checkpoint_dir: str = "./checkpoints_low_resource",
    log_interval: int = 50,
    eval_interval: int = 250,
    save_interval: int = 1000,
    resume_from: Optional[str] = None,
    force_preprocess: bool = False,
    use_amp: bool = True,
    num_workers: int = 2,
    seed: int = 42,
    enable_swanlab: bool = False,
):
    if special_tokens is None:
        special_tokens = ["<|endoftext|>"]

    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)
    if val_data_path is not None and not os.path.exists(val_data_path):
        raise FileNotFoundError(val_data_path)

    torch.manual_seed(seed)
    np.random.seed(seed)

    device_obj = torch.device(device)
    logger = setup_logger(checkpoint_dir)
    logger.info("Using device: %s", device_obj)

    config = {
        "data_path": data_path,
        "val_data_path": val_data_path,
        "vocab_size": vocab_size,
        "special_tokens": special_tokens,
        "context_length": context_length,
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "d_ff": d_ff,
        "rope_theta": rope_theta,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "learning_rate": learning_rate,
        "min_lr_ratio": min_lr_ratio,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "num_epochs": num_epochs,
        "max_steps": max_steps,
        "max_steps_per_epoch": max_steps_per_epoch,
        "subset_ratio": subset_ratio,
        "val_max_batches": val_max_batches,
        "device": str(device_obj),
        "checkpoint_dir": checkpoint_dir,
        "log_interval": log_interval,
        "eval_interval": eval_interval,
        "save_interval": save_interval,
        "resume_from": resume_from,
        "force_preprocess": force_preprocess,
        "use_amp": use_amp,
        "num_workers": num_workers,
        "seed": seed,
        "enable_swanlab": enable_swanlab,
    }
    with open(os.path.join(checkpoint_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    tokenizer_dir = os.path.join(checkpoint_dir, "tokenizer")
    tokenizer, vocab_size_actual, cache_tag = build_or_load_tokenizer(
        data_path=data_path,
        tokenizer_dir=tokenizer_dir,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        logger=logger,
    )
    logger.info("Tokenizer vocab size: %d", vocab_size_actual)

    train_dataset = TextDataset(
        file_path=data_path,
        tokenizer=tokenizer,
        context_length=context_length,
        token_cache_tag=cache_tag,
        force_preprocess=force_preprocess,
    )
    train_dataset = make_subset(train_dataset, subset_ratio)

    pin_memory = device_obj.type == "cuda"
    persistent_workers = num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=True,
    )

    val_loader = None
    if val_data_path is not None:
        val_dataset = TextDataset(
            file_path=val_data_path,
            tokenizer=tokenizer,
            context_length=context_length,
            token_cache_tag=cache_tag,
            force_preprocess=force_preprocess,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(0, num_workers // 2),
            pin_memory=pin_memory,
            persistent_workers=max(0, num_workers // 2) > 0,
            drop_last=False,
        )

    logger.info("Training samples: %d", len(train_dataset))
    if val_loader is not None:
        logger.info("Validation samples: %d", len(val_loader.dataset))

    micro_steps_per_epoch = len(train_loader)
    if max_steps_per_epoch is not None:
        micro_steps_per_epoch = min(micro_steps_per_epoch, max_steps_per_epoch)
    optimizer_steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / grad_accum_steps))
    total_optimizer_steps = max_steps if max_steps is not None else num_epochs * optimizer_steps_per_epoch
    target_tokens = total_optimizer_steps * batch_size * grad_accum_steps * context_length
    logger.info(
        "Planned optimizer steps: %d | Effective batch size: %d | Target tokens: %d",
        total_optimizer_steps,
        batch_size * grad_accum_steps,
        target_tokens,
    )

    model = build_model(
        vocab_size_actual=vocab_size_actual,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta,
        device=device_obj,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=weight_decay,
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_optimizer_steps,
        min_lr_ratio=min_lr_ratio,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device_obj.type == "cuda")

    start_epoch = 0
    global_step = 0
    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location=device_obj)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", 0)
        sync_weight_references(model)
        logger.info("Resumed from %s at epoch %d step %d", resume_from, start_epoch, global_step)

    swanlab_run = None
    if enable_swanlab:
        if swanlab is None:
            logger.warning("swanlab is not installed; disabling swanlab logging")
        else:
            swanlab_run = swanlab.init(project="my-assignment1-transformer", experiment_name="nope", config=config)

    logger.info("Starting training...")
    model.train()
    amp_enabled = use_amp and device_obj.type == "cuda"
    running_loss = 0.0
    running_micro_batches = 0
    accum_counter = 0
    last_log_time = time.time()
    last_loss_value = 0.0

    def finish_optimizer_step(epoch_idx: int, force: bool = False) -> bool:
        nonlocal accum_counter, global_step, running_loss, running_micro_batches, last_log_time, last_loss_value
        if accum_counter == 0:
            return False
        if accum_counter < grad_accum_steps and not force:
            return False

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        accum_counter = 0
        global_step += 1

        if global_step % log_interval == 0:
            avg_loss = running_loss / max(1, running_micro_batches)
            elapsed = time.time() - last_log_time
            tokens_per_second = (
                running_micro_batches * batch_size * context_length / max(elapsed, 1e-6)
            )
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(
                "Epoch %d | Step %d | Train loss %.4f | LR %.2e | Tokens/s %.0f",
                epoch_idx + 1,
                global_step,
                avg_loss,
                current_lr,
                tokens_per_second,
            )
            if swanlab_run is not None:
                swanlab.log({
                    "train/loss": avg_loss,
                    "train/lr": current_lr,
                    "train/tokens_per_second": tokens_per_second,
                    "train/step": global_step,
                })
            running_loss = 0.0
            running_micro_batches = 0
            last_log_time = time.time()

        if val_loader is not None and global_step % eval_interval == 0:
            val_loss = evaluate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device_obj,
                vocab_size_actual=vocab_size_actual,
                use_amp=use_amp,
                val_max_batches=val_max_batches,
            )
            if val_loss is not None:
                logger.info("Validation loss at step %d: %.4f", global_step, val_loss)
                if swanlab_run is not None:
                    swanlab.log({"valid/loss": val_loss, "valid/step": global_step})
            model.train()

        if global_step % save_interval == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"step_{global_step}.pt")
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch_idx,
                global_step=global_step,
                loss=last_loss_value,
            )
            logger.info("Checkpoint saved to %s", checkpoint_path)

        return True

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            if max_steps_per_epoch is not None and batch_idx >= max_steps_per_epoch:
                break
            if max_steps is not None and global_step >= max_steps:
                break

            inputs = inputs.to(device_obj, non_blocking=True)
            targets = targets.to(device_obj, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = model(inputs)
                micro_loss = criterion(
                    logits.reshape(-1, vocab_size_actual),
                    targets.reshape(-1),
                )
                loss = micro_loss / grad_accum_steps

            scaler.scale(loss).backward()
            accum_counter += 1
            running_loss += micro_loss.item()
            running_micro_batches += 1
            last_loss_value = micro_loss.item()

            finish_optimizer_step(epoch)

            if max_steps is not None and global_step >= max_steps:
                break

        if max_steps is None or global_step < max_steps:
            finish_optimizer_step(epoch, force=True)

        epoch_time = time.time() - epoch_start_time
        logger.info("Epoch %d completed in %.2fs", epoch + 1, epoch_time)

        if max_steps is not None and global_step >= max_steps:
            break

    logger.info("Training finished at step %d", global_step)
    final_path = os.path.join(checkpoint_dir, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    logger.info("Final model saved to %s", final_path)

    if swanlab_run is not None:
        swanlab.finish()

    return {
        "final_model_path": final_path,
        "global_step": global_step,
        "target_tokens": global_step * batch_size * grad_accum_steps * context_length,
    }


if __name__ == "__main__":
    config = {
        "data_path": "/media/新加卷/Documents/vs_code_documents/assignment1-basics-main/data/TinyStories/TinyStoriesV2-GPT4-train.txt",
        "val_data_path": "/media/新加卷/Documents/vs_code_documents/assignment1-basics-main/data/TinyStories/TinyStoriesV2-GPT4-valid.txt",
        # "vocab_size": 10000,
        "vocab_size": 8000,
        "special_tokens": ["<|endoftext|>"],
        # "context_length": 256,
        "context_length": 128,
        # "d_model": 384,
        "d_model": 256,
        "num_layers": 4,
        # "num_heads": 6,
        "num_heads": 4,
        # "d_ff": 1024,
        "d_ff": 768,
        "rope_theta": 10000.0,
        # "batch_size": 64,
        "batch_size": 16,
        # "grad_accum_steps": 2,
        "grad_accum_steps": 4,
        "learning_rate": 3e-4,
        "min_lr_ratio": 0.1,
        # "warmup_steps": 200,
        "warmup_steps": 100,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "num_epochs": 1,
        # "max_steps": 5000,
        "max_steps": 1000,
        "max_steps_per_epoch": None,
        "subset_ratio": 1.0,
        "val_max_batches": 20,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        # "checkpoint_dir": "./checkpoints_low_resource",
        "checkpoint_dir": "./checkpoints_ablation/nope",
        "log_interval": 50,
        # "eval_interval": 250,
        "eval_interval": 100,
        "save_interval": 1000,
        "resume_from": None,
        "force_preprocess": False,
        "use_amp": True,
        "num_workers": 2,
        "seed": 42,
        "enable_swanlab": True,
    }

    training_loop(**config)
