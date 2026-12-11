import argparse
from contextlib import nullcontext
import math
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import csv
from torch.utils.data import DataLoader
from torchvision import transforms, tv_tensors
from torchvision.transforms import InterpolationMode, v2
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from torchvision.models.detection._utils import retrieve_out_channels
from torchvision.models.detection.ssd import SSD, SSDClassificationHead
from image_calculator.coco_evaluation import evaluate_coco
from image_calculator.training_config import TrainingConfig
from tqdm.auto import tqdm

NUM_CLASSES = 16  # 背景(0) + 数字(10) + 記号(5: +, -, ×, ÷, =)
DIGIT_SEVEN_LABEL = 8
MAP_IOU_THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))
OUTPUT_BASE_DIR = os.path.join("outputs", "logs")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training.yaml"


def set_random_seed(seed):
    """学習のランダム性を再現可能にする。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="指定したseedでSSDを学習します。"
    )
    parser.add_argument(
        "--output-dir-name",
        required=True,
        help="outputs/logsの下に作成する学習結果ディレクトリ名",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="設定したseedsから1つ選択（省略時はすべて学習）",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="学習設定YAMLのパス（既定: configs/training.yaml）")
    args = parser.parse_args()

    directory_name = args.output_dir_name
    if (
        not directory_name
        or directory_name in {".", ".."}
        or "/" in directory_name
        or "\\" in directory_name
    ):
        parser.error("--output-dir-nameにはディレクトリ名だけを指定してください")
    try:
        config_yaml = args.config.read_bytes()
        config = TrainingConfig.from_yaml(config_yaml)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"{args.config}: {exc}")
    if args.seed is not None and args.seed not in config.seeds:
        parser.error(f"--seed は設定の seeds {config.seeds} から選んでください")
    return args, config, config_yaml


class RandomHorizontalShear:
    """画像と正解枠を一緒に左右へ傾ける。degrees=0またはp=0で無効化。"""

    def __init__(self, degrees, p):
        if not 0 <= degrees < 90:
            raise ValueError("degreesは0以上90未満にしてください")
        if not 0 <= p <= 1:
            raise ValueError("pは0以上1以下にしてください")
        self.degrees = degrees
        self.p = p
        self.affine = v2.RandomAffine(
            degrees=0,
            shear=(-degrees, degrees),
            interpolation=InterpolationMode.BILINEAR,
            fill=255,
        )

    def __call__(self, image, target):
        if self.degrees == 0 or self.p == 0 or torch.rand(()).item() >= self.p:
            return image, target

        width, height = image.size
        boxes = tv_tensors.BoundingBoxes(
            target["boxes"], format="XYXY", canvas_size=(height, width)
        )
        # 中心を基準にせん断すると、上下端は最大で高さ/2*tan(角度)だけ横移動する。
        # 先に左右へ余白を足し、画像と正解枠の切り落としを防ぐ。
        padding = math.ceil(height / 2 * math.tan(math.radians(self.degrees))) + 1
        image, boxes = v2.Pad([padding, 0], fill=255)(image, boxes)
        image, boxes = self.affine(image, boxes)
        target = {**target, "boxes": boxes.as_subclass(torch.Tensor)}
        return image, target


class CustomVOCDataset(torch.utils.data.Dataset):
    def __init__(self, root, image_set='train', transforms=None, label_map=None,
                 augmentation=None):
        self.root = root
        self.image_dir = os.path.join(root, "JPEGImages")
        self.annotation_dir = os.path.join(root, "Annotations")
        self.transforms = transforms
        self.augmentation = augmentation
        self.label_map = label_map or {
            '0': 1, '1': 2, '2': 3, '3': 4, '4': 5, '5': 6,
            '6': 7, '7': DIGIT_SEVEN_LABEL, '8': 9, '9': 10,
            '+': 11, '-': 12, '×': 13, '÷': 14, '=': 15
        }

        # image_set (train.txtなど) を読み込む
        split_file = os.path.join(root, "ImageSets", "Main", f"{image_set}.txt")
        with open(split_file) as f:
            self.image_ids = [line.strip() for line in f.readlines()]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img_path = os.path.join(self.image_dir, f"{image_id}.jpg")
        xml_path = os.path.join(self.annotation_dir, f"{image_id}.xml")

        img = Image.open(img_path).convert("RGB")

        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall("object"):
            name = obj.find("name").text
            label = self.label_map[name]
            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64)
        }

        if self.augmentation:
            img, target = self.augmentation(img, target)

        if self.transforms:
            img = self.transforms(img)

        return img, target ,image_id

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def amp_autocast():
    """CUDAではfloat16の自動混合精度を有効にする。"""
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def evaluate_map(model, data_loader):
    """COCOevalでIoU 0.50:0.95のクラス平均mAPを計算する。"""
    model.eval()
    records = []
    image_index = 0

    with torch.inference_mode():
        for images, targets, _ in tqdm(data_loader, desc="Validation mAP", leave=False):
            with amp_autocast():
                predictions = model([image.to(device) for image in images])

            for prediction, target in zip(predictions, targets):
                records.append({
                    "image_index": image_index,
                    "pred_boxes": prediction["boxes"].detach().cpu(),
                    "pred_labels": prediction["labels"].detach().cpu(),
                    "pred_scores": prediction["scores"].detach().cpu(),
                    "gt_boxes": target["boxes"].cpu(),
                    "gt_labels": target["labels"].cpu(),
                })
                image_index += 1

    result = evaluate_coco(records, range(1, NUM_CLASSES), MAP_IOU_THRESHOLDS)
    return result["map"] if result["map"] is not None else 0.0


def evaluate_loss(model, data_loader):
    """検証データの平均lossを、重みを更新せずに計算する。"""
    was_training = model.training

    # Torchvisionの物体検出モデルはtrainモードのときだけlossを返す。
    # BatchNormの移動平均は検証データで更新しないよう、個別にevalへ戻す。
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()

    running_loss = 0.0
    num_batches = 0

    try:
        with torch.no_grad():
            for images, targets, _ in tqdm(
                data_loader, desc="Validation loss", leave=False
            ):
                images = [image.to(device) for image in images]
                targets = [
                    {key: value.to(device) for key, value in target.items()}
                    for target in targets
                ]

                with amp_autocast():
                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())
                running_loss += loss.item()
                num_batches += 1
    finally:
        model.train(was_training)

    return running_loss / max(num_batches, 1)

def collate_detection_batch(batch):
    return tuple(zip(*batch))


def create_loaders(seed, config):
    transform = transforms.ToTensor()

    train_dataset = CustomVOCDataset(
        root="data/processed/train",
        image_set="train",
        transforms=transform,
        augmentation=RandomHorizontalShear(config.train_shear_degrees, config.train_shear_probability),
    )
    # val/ImageSets/Main 内の分割ファイル名は train.txt
    val_dataset = CustomVOCDataset(
        root="data/processed/val",
        image_set="train",
        transforms=transform,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_detection_batch,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=config.num_workers,
        collate_fn=collate_detection_batch,
    )
    return train_loader, val_loader


class DigitWeightedSSD(SSD):
    def compute_loss(self, targets, head_outputs, anchors, matched_idxs):
        losses = super().compute_loss(targets, head_outputs, anchors, matched_idxs)
        if self.extra_weight == 0:
            return losses
        # 数字7の正例アンカーに対する追加の分類損失。
        seven_logits = []
        num_foreground = 0
        for logits, target, matches in zip(head_outputs["cls_logits"], targets, matched_idxs):
            foreground = torch.where(matches >= 0)[0]
            num_foreground += foreground.numel()
            labels = target["labels"][matches[foreground]]
            seven_logits.append(logits[foreground[labels == DIGIT_SEVEN_LABEL]])

        logits = torch.cat(seven_logits)
        if logits.size(0):
            labels = logits.new_full((logits.size(0),), DIGIT_SEVEN_LABEL, dtype=torch.long)
            extra_loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
            losses["classification"] += self.extra_weight * extra_loss / num_foreground
        return losses


def create_model(extra_weight):
    """COCO事前学習済みSSDを16クラス用に作り直す。"""
    model = ssd300_vgg16(weights=SSD300_VGG16_Weights.DEFAULT)
    model.head.classification_head = SSDClassificationHead(
        retrieve_out_channels(model.backbone, (300, 300)),
        model.anchor_generator.num_anchors_per_location(),
        NUM_CLASSES,
    )
    weighted_model = DigitWeightedSSD(
        model.backbone,
        model.anchor_generator,
        (300, 300),
        NUM_CLASSES,
        head=model.head,
        image_mean=model.transform.image_mean,
        image_std=model.transform.image_std,
    ).to(device)
    weighted_model.extra_weight = extra_weight
    return weighted_model


def train_for_seed(seed, model_output_dir, csv_output_dir, config):
    """指定seedで学習し、そのseed内で最高mAPのモデルを保存する。"""
    set_random_seed(seed)
    train_loader, val_loader = create_loaders(seed, config)
    model = create_model(config.digit_seven_extra_weight)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )

    def learning_rate_multiplier(epoch):
        if epoch < config.warmup_epochs:
            warmup_progress = epoch / config.warmup_epochs
            return config.warmup_start_factor + (1 - config.warmup_start_factor) * warmup_progress

        cosine_epochs = config.num_epochs - config.warmup_epochs
        cosine_progress = (epoch - config.warmup_epochs) / max(cosine_epochs - 1, 1)
        minimum_multiplier = config.min_learning_rate / config.learning_rate
        return minimum_multiplier + (1.0 - minimum_multiplier) * 0.5 * (
            1.0 + math.cos(math.pi * cosine_progress)
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_multiplier,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model_path = os.path.join(
        model_output_dir, f"ssd_calculator_seed{seed}_state_dict.pth"
    )
    csv_path = os.path.join(
        csv_output_dir, f"training_results_seed{seed}.csv"
    )
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    print(
        f"\n===== seed {seed} の学習を開始 =====\n"
        f"device: {device} / train images: {len(train_loader.dataset)} "
        f"/ val images: {len(val_loader.dataset)} "
        f"/ AMP: {'enabled' if use_amp else 'disabled'}"
        f"\ntrain augmentation: horizontal shear +/-{config.train_shear_degrees:g} deg "
        f"(p={config.train_shear_probability:g})"
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["seed", "epoch", "learning_rate", "train_loss", "val_loss", "map"]
        )

    best_map = float("-inf")
    best_epoch = 0
    early_stopping_best_map = float("-inf")
    epochs_without_map_improvement = 0

    for epoch in range(config.num_epochs):
        model.train()
        running_loss = 0.0
        current_learning_rate = optimizer.param_groups[0]["lr"]

        progress = tqdm(
            train_loader,
            desc=f"Seed {seed} | Epoch {epoch + 1}/{config.num_epochs}",
        )
        for batch_index, (images, targets, image_ids) in enumerate(progress):
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)

            with amp_autocast():
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
                if not(torch.isfinite(loss)):
                    print(
                        f"NaN detected:epoch={epoch+1}"
                        f"batch={batch_index} image_index={image_ids}"
                          )
                    raise RuntimeError("Non-finite training loss detected")           

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        mean_loss = running_loss / len(train_loader)
        val_loss = evaluate_loss(model, val_loader)
        mean_average_precision = evaluate_map(model, val_loader)
        print(
            f"Seed {seed} / Epoch {epoch + 1}: "
            f"lr={current_learning_rate:.6g}, train_loss={mean_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"mAP@0.50:0.95={mean_average_precision:.4f}"
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(
                [
                    seed,
                    epoch + 1,
                    current_learning_rate,
                    mean_loss,
                    val_loss,
                    mean_average_precision,
                ]
            )

        if mean_average_precision > best_map:
            best_map = mean_average_precision
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_path)
            print(
                f"最高mAPを更新したためモデルを保存しました: "
                f"seed={seed}, epoch={best_epoch}, "
                f"mAP={best_map:.4f}, path={model_path}"
            )

        if (
            mean_average_precision
            > early_stopping_best_map + config.early_stopping_min_delta
        ):
            early_stopping_best_map = mean_average_precision
            epochs_without_map_improvement = 0
        else:
            epochs_without_map_improvement += 1

        if epochs_without_map_improvement >= config.early_stopping_patience:
            print(
                f"Early stopping: mAPが{config.early_stopping_patience} epoch連続で"
                f"{config.early_stopping_min_delta:g}以上改善しなかったため、"
                f"epoch {epoch + 1}で学習を終了します。"
            )
            break

        scheduler.step()

    print(
        f"seed {seed} の最高mAPモデル: epoch={best_epoch}, "
        f"mAP@0.50:0.95={best_map:.4f}, path={model_path}"
    )
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_map": best_map,
        "model_path": model_path,
        "csv_path": csv_path,
    }


def write_csv_atomically(path, rows):
    """並列ジョブから途中まで書かれたCSVが見えないように保存する。"""
    temporary_path = f"{path}.{os.getpid()}.tmp"
    try:
        with open(temporary_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def write_training_summaries(result, csv_output_dir, seeds):
    """seed別サマリーを書き、全seed完了時には統合版も生成する。"""
    header = ["seed", "best_epoch", "best_map", "model_path", "csv_path"]
    result_row = [
        result["seed"],
        result["best_epoch"],
        result["best_map"],
        result["model_path"],
        result["csv_path"],
    ]
    seed_summary_path = os.path.join(
        csv_output_dir, f"training_seed_summary_seed{result['seed']}.csv"
    )
    write_csv_atomically(seed_summary_path, [header, result_row])

    seed_summary_paths = [
        os.path.join(csv_output_dir, f"training_seed_summary_seed{seed}.csv")
        for seed in seeds
    ]
    if not all(os.path.exists(path) for path in seed_summary_paths):
        return seed_summary_path, None

    combined_rows = [header]
    for path in seed_summary_paths:
        with open(path, newline="", encoding="utf-8") as csv_file:
            rows = list(csv.reader(csv_file))
        if len(rows) != 2 or rows[0] != header:
            raise ValueError(f"不正なseed別サマリーです: {path}")
        combined_rows.append(rows[1])

    combined_summary_path = os.path.join(
        csv_output_dir, "training_seed_summary.csv"
    )
    write_csv_atomically(combined_summary_path, combined_rows)
    return seed_summary_path, combined_summary_path


def save_config_snapshot(path: Path, content: bytes):
    """完成した設定ファイルを公開し、同時実行するseed間で共有する。"""
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(content)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"{path} に異なる設定が保存されています。"
                                 "別の --output-dir-name を指定してください。")


if __name__ == "__main__":
    args, config, config_yaml = parse_args()
    run_output_dir = os.path.join(OUTPUT_BASE_DIR, args.output_dir_name)
    os.makedirs(run_output_dir, exist_ok=True)
    try:
        save_config_snapshot(Path(run_output_dir) / "training.yaml", config_yaml)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    model_output_dir = os.path.join(run_output_dir, "model")
    csv_output_dir = os.path.join(run_output_dir, "csv")
    os.makedirs(model_output_dir, exist_ok=True)
    os.makedirs(csv_output_dir, exist_ok=True)

    print(f"学習結果の保存先: {run_output_dir}")
    for seed in config.seeds if args.seed is None else (args.seed,):
        result = train_for_seed(seed, model_output_dir, csv_output_dir, config)
        seed_summary_path, combined_summary_path = write_training_summaries(
            result, csv_output_dir, config.seeds
        )

        print(
            f"\n学習完了: seed={result['seed']}, "
            f"best_epoch={result['best_epoch']}, "
            f"best_map={result['best_map']:.4f}"
        )
        print(f"seed別学習サマリー: {seed_summary_path}")
        if combined_summary_path is not None:
            print(f"全seed学習サマリー: {combined_summary_path}")
