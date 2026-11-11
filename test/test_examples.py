"""Regression coverage for the example scripts."""

from pathlib import Path
import runpy
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
import yaml


def test_tasklens_training_and_validation(tmp_path, sample_singlet_lens):
    root = Path(__file__).resolve().parents[1]
    example = runpy.run_path(str(root / "4_tasklens_img_classi.py"))
    args = yaml.load((root / "configs/4_tasklens.yml").read_text(), Loader=yaml.FullLoader)
    images = tmp_path / "images" / "class0"
    images.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (32, 32), (80 + index * 20, 110, 140)).save(images / f"{index}.png")

    lens = sample_singlet_lens
    args.update(device=lens.device, result_dir=str(tmp_path))
    args["imagenet_train_dir"] = args["imagenet_val_dir"] = str(images.parent)
    args["train"].update(epochs=1, bs=2, img_res=(32, 32), psf_grid=2, psf_ks=15, spp=64)
    net = torch.nn.Sequential(
        torch.nn.BatchNorm2d(3),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(3, 2),
    ).to(lens.device)
    with torch.no_grad():
        net[-1].weight[0].fill_(0.05)
        net[-1].weight[1].fill_(-0.05)
        net[-1].bias.copy_(torch.tensor([1.0, 0.0], device=lens.device))
    net.requires_grad_(False)
    batch_sizes = []
    hook = net.register_forward_hook(lambda module, inputs, output: batch_sizes.append(output.shape[0]))
    try:
        example["train"](args, lens, net)
    finally:
        hook.remove()

    # One training field, four validation fields, including the final short batch.
    assert batch_sizes == [2, 1, 8, 4]
    assert args["val_acc"] == 1.0
    assert torch.equal(net[0].running_mean, torch.zeros_like(net[0].running_mean))
    assert (tmp_path / "epoch1.json").is_file()
    assert not (tmp_path / "epoch2.json").exists()


def test_exposure_noise_example(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    example = runpy.run_path(str(root / "9_exposure_noise.py"))

    # Auto exposure holds brightness, so dimmer scenes need more ISO and get noisier
    camera = example["Camera"](
        lens_file="./datasets/lenses/camera/rf50mm_f1.8.json",
        sensor_file="./datasets/sensors/canon_r6.json",
        device="cpu",
    )
    img = example["load_image"](res=64)
    results = [example["capture"](camera, img, lux=lux) for lux in (1000, 10, 1)]
    snr, iso = [r[1] for r in results], [r[3] for r in results]
    assert snr[0] > snr[1] > snr[2]
    assert iso[0] < iso[1] < iso[2]

    out = tmp_path / "exposure_noise.png"
    example["main"](str(out))
    assert out.is_file()


@pytest.mark.parametrize("script", ["7_comp_photography.py", "8_defocus_deblur.py"])
def test_training_loss_restores_isp(script, monkeypatch):
    """compute_loss augments the ISP for the RGB loss, then restores it for the next render."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    example = runpy.run_path(str(root / script))
    camera = example["Camera"](
        lens_file="./datasets/lenses/camera/rf50mm_f1.8.json",
        sensor_file="./datasets/sensors/canon_r6.json",
        device="cpu",
    )
    isp = camera.isp
    before = [isp.gamma.gamma_param.clone(), isp.ccm.ccm_matrix.clone(), isp.wb.white_balance.clone()]

    def l1(a, b):
        return (a - b).abs().mean()

    model = example["NeuralISP"](torch.nn.Identity(), camera.sensor.raw_format, camera.isp)
    trainer = SimpleNamespace(
        camera=camera,
        model=model,
        l1_loss=l1,
        lpips_loss=l1,
        loss_weights={"rgb_l1": 1.0, "rgb_perceptual": 0.5, "raw_l1": 1.0},
    )
    torch.manual_seed(0)
    outputs = torch.rand(1, 4, 16, 16, requires_grad=True)
    loss, _ = example["Trainer"].compute_loss(trainer, outputs, torch.rand(1, 4, 16, 16))
    loss.backward()
    assert outputs.grad is not None and outputs.grad.abs().sum() > 0
    after = [isp.gamma.gamma_param, isp.ccm.ccm_matrix, isp.wb.white_balance]
    assert all(torch.equal(b, a) for b, a in zip(before, after))
