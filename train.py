import os
import argparse
from loguru import logger
from dit import Dit
from sampler import DDPM
from dataloader import get_dataloader
import yaml
import torch
import torch.nn as nn
import wandb
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
import torchvision.utils as vutils

def parse_args() -> argparse.Namespace:
    """
    Parse the command line arguments

    Returns:
        argparse.Namespace: the parsed arguments
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wandb_id",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--model_save_path",
        type=str,
        default="trained_models/diffusion_ddpm.pt",
    )
    parser.add_argument(
        "--load_from_ckpt",
        type=str,
    )

    return parser.parse_args()

def save_sample_grid(samples, opt_step, out_dir, nrow, run=None):
    """samples: (N, C, H, W) in [-1, 1] from the sampler."""
    os.makedirs(out_dir, exist_ok=True)
    imgs = ((samples.float().clamp(-1, 1) + 1) / 2).cpu()          # [-1, 1] → [0, 1]
    grid = vutils.make_grid(imgs, nrow=nrow, padding=2)              # (3, H', W')
    path = os.path.join(out_dir, f"samples_step{opt_step:07d}.png")
    vutils.save_image(grid, path)
    if run is not None:
        run.log({"samples": wandb.Image(grid.permute(1, 2, 0).numpy()), "opt_step": opt_step})
    return path


@torch.no_grad()
def generate_samples(x_T, generation_shape, device, total_steps, num_classes, samples_per_class, model, ddpm):
    c, h, w = generation_shape
    total_samples = samples_per_class * num_classes
    labels = torch.arange(num_classes, device=device).expand(samples_per_class, num_classes).flatten()
    model.eval()
    curr_sample = x_T

    for i in range(total_steps - 1, -1, -1):
        t = torch.tensor([i] * total_samples, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            e_theta = model(curr_sample, labels, t + 1)

        curr_sample = ddpm.sample_generate(curr_sample, e_theta, t)
    
    model.train()
    return curr_sample

@torch.no_grad()
def compute_val_loss(model, ddpm, val_dataloader, val_steps, loss_fn, device):
    model.eval()
    val_dataloader_iter = iter(val_dataloader)
    val_loss = 0.0
    for i in range(val_steps):
        try:
            xb, yb = next(val_dataloader_iter)
        except StopIteration:
            val_dataloader_iter = iter(val_dataloader)
            xb, yb = next(val_dataloader_iter)

        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        x_t, e_t, t = ddpm(xb, yb)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model(x_t, yb, t)
            loss = loss_fn(e_t, out)

        val_loss += loss.detach().item()/val_steps

    model.train()
    return val_loss

def main(args):
    config_file = "configs.yaml"
    _workspace = os.environ.get("BUILD_WORKSPACE_DIRECTORY", os.getcwd())

    with open(os.path.join(_workspace, config_file), 'r') as file:
        config = yaml.safe_load(file)

    logger.info(config)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    dit_model = Dit(config['num_emb'],
                    config['num_heads'],
                    config['head_size'],
                    config['num_dit_blocks'],
                    config['input_size'],
                    config['patch_size'],
                    config['num_classes']
    ).to(device)

    ema_model = AveragedModel(
        dit_model,
        multi_avg_fn=get_ema_multi_avg_fn(config['ema_decay']),
    )

    ddpm = DDPM(config['num_time_steps'], device)
    train_dataloader, val_dataloader = get_dataloader(config['dataset_dir'], config['batch_size'])

    mse_loss = nn.MSELoss()
    optimizer = torch.optim.AdamW(dit_model.parameters(), config['lr'], weight_decay=config['weight_decay'])

    ## to avoid gradients underflowing during backprop with fp16 training
    scaler = torch.amp.GradScaler("cuda")
    run = wandb.init(
        entity="models_deepanshi",
        project="diffusion_model",
        id=args.wandb_id,
        resume="allow",
        config={
            "learning_rate": config["lr"],
            "architecture": "DiT",
            "epochs": config["max_iter"],
            "batch_size": config["batch_size"],
        },
    )
    run.define_metric("opt_step")
    run.define_metric("*", step_metric="opt_step")

    num_iterations = config['max_iter']

    train_dataloader_iter = iter(train_dataloader)
    
    num_mini_batch = config['num_mini_batch']
    mini_batch_training_loss = 0.0
    best_val_loss = torch.inf
    total_samples = config['samples_per_class'] * config['num_classes']
    x_T = torch.randn((total_samples, c, h, w), device=device)

    for i in range(num_iterations):
        try:
            xb, yb = next(train_dataloader_iter)
        except StopIteration:            
            train_dataloader_iter = iter(train_dataloader)
            xb, yb = next(train_dataloader_iter)

        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        x_t, e_t, t = ddpm(xb, yb)
        

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = dit_model(x_t, yb, t)
            loss = mse_loss(e_t, out)/num_mini_batch
        
        scaler.scale(loss).backward()
        mini_batch_training_loss += loss.detach()
        opt_step =(i + 1) // num_mini_batch

        if (i + 1)%num_mini_batch == 0:
            scaler.step(optimizer)
            scaler.update()
            ema_model.update_parameters(dit_model)
            optimizer.zero_grad(set_to_none=True)

            run.log(
                {
                    "train_log": mini_batch_training_loss,
                    "opt_step": opt_step,
                }
            )
            mini_batch_training_loss = 0.0
        
        if i % config['val_loss_compute_step'] == 0:
            val_loss = compute_val_loss(dit_model, ddpm, val_dataloader, config['loss_iters'], mse_loss, device)
            run.log(
                {
                    "val_loss": val_loss,
                    "opt_step": opt_step,
                }
            )
            if val_loss < best_val_loss:
                checkpoint_dict = {
                    'ema_model_state_dict': ema_model.state_dict(),
                    'model_state_dict': dit_model.state_dict(),
                    'iter': i,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                }
                torch.save(checkpoint_dict, os.path.join(_workspace, args.model_save_path))

                best_val_loss = val_loss

                samples_gen = generate_samples(x_T, config['input_size'], device, config['num_time_steps'], config['num_classes'], config['samples_per_class'], ema_model, ddpm)
                save_sample_grid(samples_gen, opt_step, out_dir=os.path.join(_workspace, "samples"), nrow=config['num_classes'], run=run)


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments)