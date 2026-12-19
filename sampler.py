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

        mean_coeff = torch.sqrt(alpha_dash)
        std_coeff = torch.sqrt(1 - alpha_dash)

        num = 1 - alpha_t
        denm = std_coeff * torch.sqrt(alpha_t)

        self.model_op_coeff = (-1 * num/denm).to(device)
        self.model_ip_coeff = (1/torch.sqrt(alpha_t)).to(device)

        alpha_dash_prev = torch.cat([torch.ones(1), alpha_dash[:-1]]) 

        num = 1 - alpha_dash_prev
        denm = 1 - alpha_dash

        self.mean_coeff = mean_coeff.to(device)
        self.std_coeff = std_coeff.to(device)

        self.noise_coeff = torch.sqrt(beta_t * num/denm).to(device)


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


    def sample_generate(self, x_t, e_theta, sampled_steps):
        batch_size, channels, h, w = x_t.shape
        z = torch.randn((batch_size, channels, h, w), device=self.device)
        a = self.model_ip_coeff[sampled_steps].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        b = self.model_op_coeff[sampled_steps].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        c = self.noise_coeff[sampled_steps].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        x_t_1 = x_t * a  + e_theta * b + c * z

        return x_t_1


class DDIM:
    def __init__(self,
        total_steps: int,
        stride: int,
        device,
        eta,
        s=0.008,
    ):
        self.device = device
        self.total_steps = total_steps
        self.stride = stride
        self.eta = eta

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
        alpha_dash = torch.cat([alpha_dash, torch.ones(1)])
        
        self.alpha_dash = alpha_dash.to(device)
        self.alpha_dash_sqrt = torch.sqrt(alpha_dash).to(device)

        self.alpha_dash_sqrt_diff = torch.sqrt(1 - alpha_dash).to(device)          #sqrt(1 - alpha_dash)
        

    
    def sample_generate(self, x_t, e_theta, sampled_steps):

        batch_size, channels, h, w = x_t.shape
        z = torch.randn((batch_size, channels, h, w), device=self.device)

        next_sampled_steps = sampled_steps - self.stride

        s1 = self.alpha_dash_sqrt_diff[next_sampled_steps]/self.alpha_dash_sqrt_diff[sampled_steps]
        s2 = torch.sqrt(1 - self.alpha_dash[sampled_steps]/self.alpha_dash[next_sampled_steps]).to(self.device)
        sigma = s1 * s2 * self.eta         ## sigma or variance

        num = self.alpha_dash_sqrt[next_sampled_steps]
        denm = self.alpha_dash_sqrt[sampled_steps] 

        a = (num/denm).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) # coefficient of x_t

        # coefficient of e_theta
        b1 = self.alpha_dash_sqrt[next_sampled_steps] * self.alpha_dash_sqrt_diff[sampled_steps]/self.alpha_dash_sqrt[sampled_steps]
        b2 = torch.sqrt(self.alpha_dash_sqrt_diff[next_sampled_steps]**2  - sigma**2).to(self.device)
        b = (b1 - b2).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

        x_s = a * x_t - b * e_theta + sigma.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * z
        

        return x_s