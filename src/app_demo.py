"""
Demo Gradio (Hướng A — TV4 Nguyễn Tấn Nghĩa): tải ảnh lá/bông lúa mì, xem ảnh gốc cạnh
ảnh SAM tách nền, nhận Top-3 bệnh kèm độ tin cậy.

Mặc định nạp mô hình vô địch do GĐ 9 chọn (`outputs/tables/09_stage9_report.json`).
Ảnh mẫu lấy từ tập test (mô hình chưa từng thấy khi huấn luyện).

Chạy:
    python -m src.app_demo                 # local, mở http://127.0.0.1:7860
    python -m src.app_demo --share         # Colab: tạo link public *.gradio.live
    python -m src.app_demo --weights outputs/models/07_yolo_tuned_sam.pt --variant sam
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import (
    CANONICAL_CLASSES,
    IMAGE_SIZE,
    METADATA_CSV,
    PROJECT_ROOT,
    RANDOM_SEED,
    STAGE9_REPORT_JSON,
    configure_utf8_stdio,
)
from .eval_a import pick_device, yolo_device

SYMPTOMS_VI = {
    "Aphid": "Rệp: đám côn trùng nhỏ xanh/đen bám lá và bông.",
    "Black Rust": "Rỉ sắt đen: ổ bào tử nâu đen dài trên thân, bẹ lá.",
    "Blast": "Đạo ôn: vết bạc trắng, bông bạc từng phần.",
    "Brown Rust": "Rỉ sắt nâu: ổ bào tử tròn nhỏ màu nâu cam rải rác trên lá.",
    "Common Root Rot": "Thối rễ: gốc thân, rễ thâm nâu, cây còi.",
    "Fusarium Head Blight": "Fusarium bông: hạt trên bông bạc màu, hồng cam.",
    "Healthy": "Khỏe mạnh: lá xanh đều, không vết bệnh.",
    "Leaf Blight": "Cháy lá: vết khô nâu loang từ chóp/mép lá.",
    "Mildew": "Phấn trắng: lớp nấm trắng như bột trên mặt lá.",
    "Mite": "Nhện hại: chấm vàng li ti, lá bạc màu.",
    "Septoria": "Đốm lá Septoria: vết nâu có chấm đen nhỏ (quả cành).",
    "Smut": "Than đen: bông biến thành khối bột đen.",
    "Stem Fly": "Ruồi đục thân: thân rỗng, dảnh héo.",
    "Tan Spot": "Đốm nâu vàng: vết hình mắt nâu có quầng vàng.",
    "Yellow Rust": "Rỉ sắt vàng: ổ bào tử vàng xếp thành sọc dọc gân lá.",
}


class Predictor:
    def __init__(self, weights: Path, variant: str, device: str, sam_model: str = "mobile_sam.pt") -> None:
        import torch

        self.weights = weights
        self.variant = variant
        self.device = device
        self.kind = "yolo" if weights.suffix == ".pt" else "torch"
        if self.kind == "yolo":
            from ultralytics import YOLO

            self.model = YOLO(str(weights))
        else:
            from .dl_models import build_transforms, load_dl_checkpoint

            self.model, _ = load_dl_checkpoint(weights, torch.device(device))
            _, self.tf = build_transforms()
        self.sam = None
        self.sam_model = sam_model

    def sam_cut(self, img224):
        import numpy as np
        from PIL import Image

        from .stage06_sam_background import POINT_PRESETS, _sam_mask

        if self.sam is None:
            from ultralytics import SAM

            self.sam = SAM(self.sam_model)
        arr = np.array(img224)
        mask = _sam_mask(self.sam, arr, POINT_PRESETS["center"], self.device)
        if mask is None or not (0.05 <= mask.mean() <= 0.97):
            return img224, False
        return Image.fromarray((arr * mask[..., None]).astype("uint8")), True

    def probs(self, img224):
        import torch

        if self.kind == "yolo":
            r = self.model.predict(source=img224, imgsz=224, device=yolo_device(self.device), verbose=False)[0]
            return r.probs.data.cpu().numpy()
        x = self.tf(img224).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()


def _default_weights() -> tuple[Path, str]:
    rep = json.loads(STAGE9_REPORT_JSON.read_text(encoding="utf-8"))
    ch = rep["champion"]
    w = Path(ch["weights"])
    return (w if w.is_absolute() else PROJECT_ROOT / w), ch["variant"]


def _example_images(n: int = 6) -> list[str]:
    import pandas as pd

    from .config import IMAGES_224_DIR
    from .dl_models import resolve_img_path

    df = pd.read_csv(METADATA_CSV)
    df = df[df["split"] == "test"].groupby("label_id").head(1).sample(n=n, random_state=RANDOM_SEED)
    return [str(resolve_img_path(p, IMAGES_224_DIR)) for p in df["resized_path"]]


def build_app(pred: Predictor):
    import gradio as gr
    from PIL import Image

    def infer(img: Image.Image, use_sam: bool):
        if img is None:
            return None, None, {}, ""
        img224 = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        sam_img, ok = pred.sam_cut(img224) if (use_sam or pred.variant == "sam") else (None, False)
        model_in = sam_img if (pred.variant == "sam" and ok) else img224
        p = pred.probs(model_in)
        top = p.argsort()[::-1][:3]
        conf = {CANONICAL_CLASSES[i]: float(p[i]) for i in top}
        best = CANONICAL_CLASSES[top[0]]
        note = f"**{best}** ({p[top[0]]:.1%}). {SYMPTOMS_VI.get(best, '')}"
        if (use_sam or pred.variant == "sam") and not ok:
            note += "\n\n_SAM không tách được nền rõ ràng, mô hình dùng ảnh gốc._"
        return img224, sam_img, conf, note

    with gr.Blocks(title="Nhận diện bệnh lúa mì") as demo:
        gr.Markdown(
            f"## Nhận diện và phân loại bệnh cây lúa mì\n"
            f"Mô hình: `{pred.weights.name}` · dữ liệu vào: {'ảnh tách nền SAM' if pred.variant == 'sam' else 'ảnh gốc'}"
        )
        with gr.Row():
            inp = gr.Image(type="pil", label="Ảnh đầu vào")
            with gr.Column():
                use_sam = gr.Checkbox(value=True, label="Hiển thị bước tách nền SAM")
                btn = gr.Button("Dự đoán", variant="primary")
        with gr.Row():
            out_orig = gr.Image(label="Ảnh gốc (224×224)")
            out_sam = gr.Image(label="Sau SAM tách nền")
            out_top = gr.Label(num_top_classes=3, label="Top-3")
        out_note = gr.Markdown()
        gr.Examples(examples=[[p] for p in _example_images()], inputs=[inp], label="Ảnh mẫu từ tập test")
        btn.click(infer, [inp, use_sam], [out_orig, out_sam, out_top, out_note])
    return demo


def main() -> int:
    configure_utf8_stdio()
    ap = argparse.ArgumentParser(description="Demo Gradio phân loại bệnh lúa mì.")
    ap.add_argument("--weights", default=None, help="Mặc định: mô hình vô địch của GĐ 9.")
    ap.add_argument("--variant", choices=["orig", "sam"], default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--share", action="store_true", help="Tạo link public (dùng trên Colab).")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    if a.weights:
        weights = Path(a.weights) if Path(a.weights).is_absolute() else PROJECT_ROOT / a.weights
        variant = a.variant or ("sam" if "_sam" in weights.stem else "orig")
    else:
        weights, variant = _default_weights()
        variant = a.variant or variant
    pred = Predictor(weights, variant, pick_device(a.device))
    build_app(pred).launch(share=a.share, server_port=a.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
