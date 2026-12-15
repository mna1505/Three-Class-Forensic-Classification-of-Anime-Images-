import math
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import timm
from transformers import CvtForImageClassification, CvtConfig

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

class StandaloneSwinTiny(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=num_classes)
    def forward(self, x): return self.model(x)

class StandaloneConvNeXtTiny(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.model = timm.create_model("convnext_tiny", pretrained=False, num_classes=num_classes)
    def forward(self, x): return self.model(x)

class StandaloneMaxViTTiny(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.model = timm.create_model("maxvit_tiny_tf_224", pretrained=False, num_classes=num_classes)
    def forward(self, x): return self.model(x)

class StandaloneCvT21(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        config = CvtConfig.from_pretrained("microsoft/cvt-21")
        config.num_labels = num_classes
        self.model = CvtForImageClassification(config)
    def forward(self, x):
        return self.model(pixel_values=x).logits

def reshape_transform_swin(tensor):
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2)
    b, n, c = tensor.shape
    h = w = int(math.sqrt(n))
    return tensor.reshape(b, h, w, c).permute(0, 3, 1, 2)

def reshape_transform_cvt21(tensor):
    if tensor.ndim == 4:
        return tensor
    spatial_tokens = tensor[:, 1:, :]
    b, n, c = spatial_tokens.shape
    h = w = int(math.sqrt(n))
    return spatial_tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)

def load_image_for_cam(img_path):
    transform_norm = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    transform_vis = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
    ])
    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        vis_img = np.array(transform_vis(im_rgb), dtype=np.float32) / 255.0
        input_tensor = transform_norm(im_rgb).unsqueeze(0)
    return vis_img, input_tensor

def find_image_by_id(class_dir, target_id="225"):
    class_dir = Path(class_dir)
    all_imgs = sorted([
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    ])
    for p in all_imgs:
        if p.parent.name.lstrip("0") == target_id.lstrip("0"):
            return p
    pattern = re.compile(rf"(^|[^0-9])0*{re.escape(target_id.lstrip('0'))}([^0-9]|$)")
    for p in all_imgs:
        if pattern.search(p.stem):
            return p
    raise FileNotFoundError(f"Tidak ditemukan gambar ber-ID '{target_id}' di dalam: {class_dir}")

def get_matched_triplet(train_dir, target_id="225"):
    real_img = find_image_by_id(train_dir / "real", target_id)
    inp_img = find_image_by_id(train_dir / "inpainting", target_id)
    t2i_exact = train_dir / "text2image" / target_id / "0010_text2image_225_FLUX1_text.png"
    t2i_img = t2i_exact if t2i_exact.exists() else find_image_by_id(train_dir / "text2image", target_id)
    return [
        ("Real", 0, real_img),
        ("Inpainting", 1, inp_img),
        ("Text2Image", 2, t2i_img),
    ]

def load_weights(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    return model.to(device).eval()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    current_file = Path(__file__).resolve()
    root_dir = current_file.parent.parent if current_file.parent.name == "src" else current_file.parent
    models_dir = root_dir / "models"
    train_dir = root_dir / "dataset" / "splits" / "train"
    out_dir = root_dir / "results" / "figures_joiv"
    out_dir.mkdir(parents=True, exist_ok=True)

    convnext = load_weights(StandaloneConvNeXtTiny(), models_dir / "standalone_student_convnext_tiny.pth", device)
    swin = load_weights(StandaloneSwinTiny(), models_dir / "standalone_student_swin_tiny.pth", device)
    maxvit = load_weights(StandaloneMaxViTTiny(), models_dir / "standalone_student_maxvit_tiny.pth", device)
    cvt21 = load_weights(StandaloneCvT21(), models_dir / "standalone_student_cvt_21.pth", device)

    vis_methods = [
        GradCAM(model=convnext, target_layers=[convnext.model.stages[-1].blocks[-1]]),
        GradCAM(model=swin, target_layers=[swin.model.layers[-1].blocks[-1].norm1], reshape_transform=reshape_transform_swin),
        GradCAM(model=maxvit, target_layers=[maxvit.model.stages[-1].blocks[-1]]),
        GradCAM(model=cvt21, target_layers=[cvt21.model.cvt.encoder.stages[-1].layers[-1].layernorm_before], reshape_transform=reshape_transform_cvt21),
    ]

    samples = get_matched_triplet(train_dir, target_id="225")

    # 3 baris (Real, Inpainting, Text2Image) x 5 kolom (Input + 4 model Grad-CAM)
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 3.15))
    col_titles = [
        "Input",
        "ConvNeXt-Tiny\nGrad-CAM",
        "Swin-Tiny\nGrad-CAM",
        "MaxViT-Tiny\nGrad-CAM",
        "CvT-21\nGrad-CAM",
    ]

    for row_idx, (row_label, cls_idx, img_path) in enumerate(samples):
        vis_img, input_tensor = load_image_for_cam(img_path)
        input_tensor = input_tensor.to(device)

        ax0 = axes[row_idx, 0]
        ax0.imshow(vis_img, aspect="auto")
        ax0.set_ylabel(row_label, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])
        if row_idx == 0:
            ax0.set_title(col_titles[0], pad=6)

        for col_idx, cam in enumerate(vis_methods, start=1):
            grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(cls_idx)])[0]
            cam_overlay = show_cam_on_image(vis_img, grayscale_cam, use_rgb=True, image_weight=0.55)

            ax = axes[row_idx, col_idx]
            ax.imshow(cam_overlay, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], pad=6)

    plt.subplots_adjust(wspace=0.06, hspace=0.08)
    out_file = out_dir / "fig6_gradcam_3class.png"
    fig.savefig(out_file)
    plt.close(fig)
    print(f"[✓] Fig. 6 lengkap (3 kelas x 4 model Grad-CAM) tersimpan di: {out_file}")

if __name__ == "__main__":
    main()
