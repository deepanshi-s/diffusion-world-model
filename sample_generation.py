import os
import argparse
from loguru import logger
from dit import Dit
from sampler import DDPM, DDIM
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
def generate_samples(x_T, generation_shape, device, total_steps, num_classes, samples_per_class, model, sampler, sampler_stride=-1):
    c, h, w = generation_shape
    total_samples = samples_per_class * num_classes
    labels = torch.arange(num_classes, device=device).expand(samples_per_class, num_classes).flatten()
    model.eval()
    curr_sample = x_T

    for i in range(total_steps - 1, -1, sampler_stride):
        t = torch.tensor([i] * total_samples, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            e_theta = model(curr_sample, labels, t + 1)

        curr_sample = sampler.sample_generate(curr_sample, e_theta, t)
    
    model.train()
    return curr_sample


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

    model_load_path = os.path.join(_workspace, args.load_from_ckpt)
    checkpoint = torch.load(model_load_path)
    ema_model.load_state_dict(checkpoint['ema_model_state_dict'])

    ddpm = DDPM(config['num_time_steps'], device)
    ddim = DDIM(config['num_time_steps'], config['stride'], device, config['eta'])

    total_samples = config['samples_per_class'] * config['num_classes']
    c, h, w = config['input_size']
    x_T = torch.randn((total_samples, c, h, w), device=device)
    ddpm_sample_gen = generate_samples(x_T, config['input_size'], device, config['num_time_steps'], config['num_classes'], config['samples_per_class'], ema_model, ddpm)
    save_sample_grid(ddpm_sample_gen, 0, out_dir=os.path.join(_workspace, "samples/ddpm"), nrow=config['num_classes'])
    ddim_sample_gen = generate_samples(x_T, config['input_size'], device, config['num_time_steps'], config['num_classes'], config['samples_per_class'], ema_model, ddim, -1*config['stride'])
    save_sample_grid(ddim_sample_gen, 0, out_dir=os.path.join(_workspace, "samples/ddim"), nrow=config['num_classes'])

if __name__ == "__main__":
    arguments = parse_args()
    main(arguments)