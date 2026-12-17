import torch
import torch.nn as nn


class DDPM:
    def __init__(self,
        total_steps: int,
        device,
        s=0.008):
        self.total_steps = total_steps
        self.device = device
        
        step_range = torch.arange(0, self.total_steps + 1)/self.total_steps
        f_t = torch.cos(torch.pi*(step_range + s)/(2 * (1 + s)))**2
        f_0 = f_t[0]

        alpha_dash_t = f_t/f_0
        alpha_dash_t_shifted = alpha_dash_t.roll(-1)
        alpha_dash_t = alpha_dash_t[:-1]
        alpha_dash_t_shifted = alpha_dash_t_shifted[:-1]
        beta_t = torch.min(1 - alpha_dash_t_shifted/alpha_dash_t, torch.tensor(0.999))
        alpha_t = 1 - beta_t
        alpha_dash = torch.cumprod(alpha_t, 0)

        self.mean_coeff = torch.sqrt(alpha_dash).to(device)
        self.std_coeff = torch.sqrt(1 - alpha_dash).to(device)

    def __call__(self, x:torch.tensor, label:torch.tensor):
        """
        x: (b, c, h, w)
        label:(b,)
        """

        b, c, h, w = x.shape
        
        sampled_steps = torch.randint(1, self.total_steps + 1, size=(b,), device=self.device)
        e_t = torch.randn((b, c, h, w), device=self.device)

        mean_coeff = self.mean_coeff[sampled_steps - 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        std_coeff = self.std_coeff[sampled_steps - 1].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)


        x_t = std_coeff * e_t + mean_coeff * x

        return x_t, e_t, sampled_steps



