"""End-to-end computational photography: train an image restoration network with physically accurate image simulation.

Usage:
    python 7_comp_photography.py [--config configs/7_comp_photography.yml]

Reference:
    [1] Xinge Yang, Chuong Nguyen, Wenbin Wang, Kaizhang Kang, Wolfgang Heidrich, Xiaoxing Li. "Efficient Depth- and Spatially-Varying Image Simulation for Defocus Deblur." ICCV Workshop 2025.
"""

import argparse
import logging
import os

import lpips
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src import Camera
from src.isp import NAFNet, NeuralISP
from src.trainer import PerceptualLoss, PhotographicDataset
from src.utils import batch_psnr, batch_ssim, setup_experiment

logger = logging.getLogger(__name__)


def config(config_path):
    """Load YAML config and bootstrap the experiment directory."""
    with open(config_path) as f:
        args = yaml.load(f, Loader=yaml.FullLoader)
    setup_experiment(args, script_path=__file__)
    return args


class Trainer:
    """Single-GPU trainer for end-to-end computational photography."""

    def __init__(self, args):
        self.args = args
        self.device = args["device"]

        self._init_camera(args["camera"])
        self._init_data(args["train_set"], args["eval_set"])
        self._init_model(args["network"], args["train"])

    def _init_camera(self, camera_args):
        """Initialize the camera (lens + sensor)."""
        self.camera = Camera(**camera_args, device=self.device)

    def _init_model(self, net_args, train_args):
        """Initialize the image restoration model and optimizer."""
        # Validate channel counts before model construction so a config mismatch fails loudly.
        expected_in, expected_out = Camera.output_channels(train_args["output_type"])
        if net_args["in_chan"] != expected_in or net_args["out_chan"] != expected_out:
            raise ValueError(
                f"network channel mismatch for output_type='{train_args['output_type']}': "
                f"expected in_chan={expected_in}, out_chan={expected_out}; "
                f"got in_chan={net_args['in_chan']}, out_chan={net_args['out_chan']}"
            )

        network = NAFNet(
            in_chan=net_args["in_chan"],
            out_chan=net_args["out_chan"],
            width=net_args["width"],
            middle_blk_num=net_args["middle_blk_num"],
            enc_blk_nums=net_args["enc_blk_nums"],
            dec_blk_nums=net_args["dec_blk_nums"],
        ).to(self.device)
        # Neural ISP: the network on packed raw data, finished to RGB by the camera's ISP
        self.model = NeuralISP(
            network, self.camera.sensor.raw_format, self.camera.isp, input_format=train_args["output_type"]
        )

        if net_args.get("ckpt_path"):
            # Checkpoints hold the network only
            state_dict = torch.load(net_args["ckpt_path"], map_location=self.device)
            self.model.network.load_state_dict(state_dict.get("model", state_dict))

        self.optimizer = optim.AdamW(self.model.parameters(), lr=float(train_args["lr"]))
        total_steps = train_args["epochs"] * len(self.train_loader)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-7
        )

        self.render_mode = train_args["render_mode"]
        self.output_type = train_args["output_type"]

        self.l1_loss = nn.L1Loss()
        self.lpips_loss = PerceptualLoss(device=self.device)
        self.lpips_metric = lpips.LPIPS(net="alex").to(self.device)

    def _init_data(self, train_set_config, eval_set_config):
        """Initialize data loaders."""
        if train_set_config["dataset"] == "./datasets/DIV2K_train_HR" and not os.path.exists(
            "./datasets/DIV2K_train_HR"
        ):
            logger.info("Downloading DIV2K dataset...")
            from src.trainer.dataset import download_div2k
            download_div2k("./datasets")
        elif train_set_config["dataset"] == "./datasets/BSDS300/images/train" and not os.path.exists(
            "./datasets/BSDS300/images/train"
        ):
            logger.info("Downloading BSDS300 dataset...")
            from src.trainer.dataset import download_bsd300
            download_bsd300("./datasets")

        train_dataset = PhotographicDataset(
            train_set_config["dataset"],
            img_res=train_set_config["res"],
            iso_range=train_set_config.get("iso_range", (100, 400)),
            lux=train_set_config.get("lux"),
            iso=train_set_config.get("iso"),
            exposure_time=train_set_config.get("exposure_time"),
            is_train=True,
        )
        val_dataset = PhotographicDataset(
            eval_set_config["dataset"],
            img_res=eval_set_config["res"],
            iso_range=eval_set_config.get("iso_range", (100, 400)),
            lux=eval_set_config.get("lux"),
            iso=eval_set_config.get("iso"),
            exposure_time=eval_set_config.get("exposure_time"),
            is_train=False,
        )

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=train_set_config["batch_size"],
            shuffle=True,
            num_workers=train_set_config["num_workers"],
            pin_memory=True,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=eval_set_config["batch_size"],
            shuffle=False,
            num_workers=eval_set_config["num_workers"],
            pin_memory=True,
        )

    def forward(self, inputs):
        """Run the model forward pass. Outputs are unclamped to preserve gradients."""
        return self.model(inputs)

    def compute_loss(self, outputs, targets):
        """Compute loss between (unclamped) model outputs and RGGB targets."""
        isp = self.model.isp  # the camera's ISP
        # Intentional ISP-domain augmentation: random gamma/CCM/AWB shared by outputs and targets per step.
        isp.sample_augmentation()
        # Clamp only for the gamma-bounded RGB path; raw_loss keeps gradients on saturating pixels.
        outputs_rgb = self.model.to_rgb(outputs.clamp(0, 1))
        targets_rgb = self.model.to_rgb(targets)
        # Restore the calibrated ISP for the metrics and saved images (scenes use camera.unprocess)
        isp.reset_augmentation()

        rgb_loss = self.l1_loss(outputs_rgb, targets_rgb) + 0.5 * self.lpips_loss(outputs_rgb, targets_rgb)
        raw_loss = self.l1_loss(outputs, targets)
        loss = rgb_loss + raw_loss
        return loss, {
            "rgb_loss": rgb_loss.item(),
            "raw_loss": raw_loss.item(),
            "total_loss": loss.item(),
        }

    def compute_metrics(self, outputs, targets):
        """Compute scalar PSNR / SSIM / LPIPS in sRGB space."""
        self.model.isp.reset_augmentation()
        outputs_rgb = self.model.to_rgb(outputs)
        targets_rgb = self.model.to_rgb(targets)
        # batch_psnr returns shape [B]; lpips returns shape (B, 1, 1, 1); reduce both to scalars.
        return {
            "psnr": batch_psnr(outputs_rgb, targets_rgb).mean().item(),
            "ssim": batch_ssim(outputs_rgb, targets_rgb),
            "lpips": self.lpips_metric(outputs_rgb * 2 - 1, targets_rgb * 2 - 1).mean().item(),
        }

    def _save_triplet(self, inputs, outputs, targets, path):
        """Save vertically stacked [input | output | target] in sRGB for visual inspection."""
        self.model.isp.reset_augmentation()
        inputs_rgb = self.model.to_rgb(inputs[:, :4, :, :])
        outputs_rgb = self.model.to_rgb(outputs[:, :4, :, :])
        targets_rgb = self.model.to_rgb(targets[:, :4, :, :])
        save_image(torch.cat([inputs_rgb, outputs_rgb, targets_rgb], dim=2), path)

    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        log_every = self.args["train"]["log_every_n_steps"]
        epochs = self.args["train"]["epochs"]

        for i, data_dict in enumerate(tqdm(self.train_loader)):
            inputs, targets = self.camera.render(
                data_dict, render_mode=self.render_mode, output_type=self.output_type
            )

            outputs = self.forward(inputs)
            loss, loss_dict = self.compute_loss(outputs, targets)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss_dict["total_loss"]

            if (i + 1) % log_every == 0:
                logger.info(
                    f"Epoch: {epoch + 1}/{epochs}, "
                    f"Batch: {i + 1}/{len(self.train_loader)}, "
                    f"Loss: {loss_dict['total_loss']:.4f}"
                )
                self._save_triplet(
                    inputs,
                    outputs.detach().clamp(0, 1),
                    targets,
                    f"{self.args['result_dir']}/train_epoch{epoch}_batch{i}.png",
                )

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self, epoch):
        """Run validation."""
        self.model.eval()
        val_psnr, val_ssim, val_lpips, val_samples = 0.0, 0.0, 0.0, 0

        for i, data_dict in enumerate(tqdm(self.val_loader, desc="Validating")):
            inputs, targets = self.camera.render(
                data_dict, render_mode=self.render_mode, output_type=self.output_type
            )

            outputs = self.forward(inputs).clamp(0, 1)
            metrics = self.compute_metrics(outputs, targets)

            bs = inputs.size(0)
            val_psnr += metrics["psnr"] * bs
            val_ssim += metrics["ssim"] * bs
            val_lpips += metrics["lpips"] * bs
            val_samples += bs

            if i == 0:
                self._save_triplet(
                    inputs, outputs, targets,
                    f"{self.args['result_dir']}/val_epoch{epoch}.png",
                )

        return {
            "val_psnr": val_psnr / val_samples,
            "val_ssim": val_ssim / val_samples,
            "val_lpips": val_lpips / val_samples,
        }

    def save_checkpoint(self, epoch):
        """Save full training state so a run can be resumed."""
        torch.save(
            {
                "model": self.model.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "epoch": epoch,
            },
            f"{self.args['result_dir']}/network_epoch{epoch}.pth",
        )

    def train(self):
        """Run the full training process."""
        epochs = self.args["train"]["epochs"]
        for epoch in range(epochs):
            train_loss = self.train_epoch(epoch)
            logger.info(f"Epoch {epoch + 1}/{epochs} - Loss: {train_loss:.4f}")

            if (epoch + 1) % self.args["train"]["eval_every_n_epochs"] == 0:
                self.save_checkpoint(epoch + 1)
                val_metrics = self.validate(epoch + 1)
                logger.info(
                    f"  Val PSNR: {val_metrics['val_psnr']:.2f} dB, "
                    f"SSIM: {val_metrics['val_ssim']:.4f}, "
                    f"LPIPS: {val_metrics['val_lpips']:.4f}"
                )
                logger.info("-" * 50)

        self.save_checkpoint(epochs)
        logger.info("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default="configs/7_comp_photography.yml",
        help="Path to YAML config file.",
    )
    cli_args = parser.parse_args()

    args = config(cli_args.config)
    trainer = Trainer(args)
    trainer.train()
