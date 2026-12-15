"""
③ YOLO 학습 스크립트 (vision/train.py)

하는 일 (위에서 아래로 순서대로 실행된다)
  1단계. dataset/raw 의 (이미지 .jpg, 라벨 .txt) 쌍을 학습용/검증용으로 나눠 복사한다.
         → dataset/train/{images,labels}, dataset/val/{images,labels}
  2단계. 학습용에만 "노이즈", "블러" 사진을 추가로 만들어 넣는다(오프라인 증강).
         회전·대칭은 YOLO가 학습 중에 매번 무작위로 해 준다(온라인 증강, 3단계 설정).
  3단계. GPU로 YOLOv8n 을 학습한다. 검증 성능이 patience 에폭 동안 안 좋아지면 일찍 멈춘다.
  4단계. best.pt 를 vision/best.pt 로 복사하고,
         손실 함수 그래프(학습 vs 검증)와 혼동 행렬을 vision/runs/<이름>/report/ 에 그린다.

실행 예 (PowerShell, vision 폴더에서)
  python train.py                       # 기본 설정으로 전체 실행
  python train.py --epochs 150 --patience 30
  python train.py --prepare-only        # 1~2단계(데이터 나누기·증강)만 하고 끝내기
"""

import argparse
import csv
import os
import random
import shutil
import stat
import sys
from pathlib import Path

import cv2
import numpy as np

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 파일(vision/train.py)을 기준으로 잡는다. 어느 폴더에서 실행해도 같은 곳을 가리키게 하려고.
VISION_DIR = Path(__file__).resolve().parent
RAW_DIR = VISION_DIR / "dataset" / "raw"
TRAIN_DIR = VISION_DIR / "dataset" / "train"
VAL_DIR = VISION_DIR / "dataset" / "val"
DATA_YAML = VISION_DIR / "dataset" / "data.yaml"
RUNS_DIR = VISION_DIR / "runs"

# 클래스 번호는 라벨링 도구(raw/classes.txt)와 같아야 한다. 순서를 바꾸면 라벨이 틀어진다.
# 팀 재논의(2026-12-15)로 두 클래스만 쓴다: car = 흰 종이컵(정상), ambulance = 바닥을 검게 칠한 종이컵(비정상).
# 번호(0=ambulance, 1=car)는 예전 모델과 같게 유지 → webcam_test.py 등 다른 코드가 그대로 동작한다.
CLASS_NAMES = ["ambulance", "car"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ═══════════════════════════════════════════════════════════════════════
# 1단계: 학습/검증 나누기
# ═══════════════════════════════════════════════════════════════════════
def collect_pairs(raw_dir: Path):
    """raw 폴더에서 이미지와 같은 이름의 라벨 파일을 짝지어 돌려준다.

    라벨 파일이 없는 이미지는 "배경 사진"(손·사람만 있고 물체 없음)으로 본다.
    YOLO는 빈 라벨 이미지를 '여기엔 찾을 게 없다'는 정답으로 학습하므로
    손이나 사람을 차로 잘못 잡는 일을 줄여 준다.
    """
    pairs = []
    for img in sorted(raw_dir.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        label = img.with_suffix(".txt")
        pairs.append((img, label if label.exists() else None))
    return pairs


def group_key(img_path: Path, label_path):
    """층화 분할(stratified split)에 쓸 그룹 이름.

    파일 이름 앞부분(ambulance_..., car_...)이 촬영할 때 고른 클래스다.
    배경 사진은 따로 묶어서 학습·검증 양쪽에 고르게 들어가게 한다.
    """
    if label_path is None or label_path.stat().st_size == 0:
        return "background"
    parts = img_path.stem.split("_")
    # car 사진은 reclassify_car.py로 car_teabag_..., car_candy_... 처럼 물체 이름이 붙어 있다.
    # 물체별로 묶어야 검증 세트에 티백·크리스피롤·비스킷·사탕이 골고루 들어간다.
    # (YOLO 클래스는 넷 다 car 그대로다. 나누는 건 학습/검증 분할뿐이다.)
    if parts[0] == "car" and len(parts) > 1 and not parts[1].isdigit():
        return f"car_{parts[1]}"
    return parts[0]


def _clear_readonly_and_retry(func, path, exc):
    """rmtree가 파일/폴더 하나를 지우다 실패했을 때 불리는 함수.

    왜 필요한가? Windows는 '읽기 전용' 속성이 붙은 파일·폴더를 지우려 하면
    PermissionError [WinError 5] 액세스가 거부되었습니다 를 낸다.
    (탐색기 속성 창, 백신, 동기화 프로그램 등이 이 속성을 붙일 수 있다.)
    그래서 쓰기 권한을 다시 주고(= 읽기 전용 해제) 같은 삭제(func)를 한 번 더 시도한다.
    그래도 실패하면(예: 다른 프로그램이 파일을 열고 있음) 원래 에러를 그대로 보여 준다.
    """
    if not isinstance(exc, PermissionError):
        raise exc
    os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path: Path):
    """shutil.rmtree + 읽기 전용 자동 해제."""
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_readonly_and_retry)
    else:
        # 3.11 이하에는 onexc가 없고 onerror만 있다. onerror는 예외 정보를 (종류, 값, traceback)으로 준다.
        shutil.rmtree(path, onerror=lambda f, p, ei: _clear_readonly_and_retry(f, p, ei[1]))


def split_dataset(val_ratio: float, seed: int):
    pairs = collect_pairs(RAW_DIR)
    if not pairs:
        sys.exit(f"[오류] {RAW_DIR} 에 이미지가 없습니다.")

    # 그룹별로 나눈 뒤 각 그룹에서 같은 비율로 검증용을 뽑는다.
    # 왜? 그냥 섞으면 우연히 검증에 구급차가 거의 없을 수 있어서 평가가 흔들린다.
    groups = {}
    for img, label in pairs:
        groups.setdefault(group_key(img, label), []).append((img, label))

    rng = random.Random(seed)  # seed 고정 → 다시 실행해도 같은 분할
    train, val = [], []
    for name, items in sorted(groups.items()):
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio)) if len(items) > 1 else 0
        val += items[:n_val]
        train += items[n_val:]
        print(f"  {name:15s}: 전체 {len(items):3d}  →  학습 {len(items) - n_val:3d} / 검증 {n_val:3d}")

    # 이전 실행 결과를 지우고 새로 만든다(이전 증강 사진이 섞이지 않게).
    for d in (TRAIN_DIR, VAL_DIR):
        if d.exists():
            remove_tree(d)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)

    for items, dst in ((train, TRAIN_DIR), (val, VAL_DIR)):
        for img, label in items:
            shutil.copy2(img, dst / "images" / img.name)
            out_label = dst / "labels" / (img.stem + ".txt")
            if label is not None:
                shutil.copy2(label, out_label)
            else:
                out_label.write_text("", encoding="utf-8")  # 배경 사진 = 빈 라벨

    print(f"  합계: 학습 {len(train)}장, 검증 {len(val)}장")
    return train


# ═══════════════════════════════════════════════════════════════════════
# 2단계: 오프라인 증강 (노이즈, 블러) — 학습용에만!
# ═══════════════════════════════════════════════════════════════════════
# 노이즈와 블러는 픽셀 값만 바꾸고 물체 위치는 그대로라서 라벨을 그대로 복사하면 된다.
# 검증용에는 절대 넣지 않는다. 검증은 "실제 카메라 화면"으로 평가해야 의미가 있기 때문.
def add_gaussian_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """카메라 센서 잡음 흉내. 표준편차 5~20(0~255 밝기 기준)의 정규분포 잡음을 더한다."""
    sigma = rng.uniform(5, 20)
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """초점이 살짝 나가거나 차가 움직여 번진 화면 흉내. 커널 3/5/7 중 하나로 가우시안 블러."""
    k = int(rng.choice([3, 5, 7]))
    return cv2.GaussianBlur(img, (k, k), 0)


def augment_train(train_items, seed: int):
    rng = np.random.default_rng(seed)
    made = 0
    for img_path, label_path in train_items:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [경고] 읽을 수 없는 이미지 건너뜀: {img_path.name}")
            continue
        for suffix, func in (("noise", add_gaussian_noise), ("blur", add_blur)):
            stem = f"{img_path.stem}_{suffix}"
            cv2.imwrite(str(TRAIN_DIR / "images" / f"{stem}.jpg"), func(img, rng))
            src_label = TRAIN_DIR / "labels" / (img_path.stem + ".txt")
            shutil.copy2(src_label, TRAIN_DIR / "labels" / f"{stem}.txt")
            made += 1
    print(f"  노이즈·블러 사진 {made}장 추가 → 학습용 총 {len(train_items) + made}장")


def write_data_yaml():
    """YOLO가 읽는 데이터 설정 파일. 절대 경로로 적어 두면 실행 위치와 상관없이 찾는다."""
    lines = [
        "# vision/train.py 가 자동으로 만든 파일 (직접 고치지 말고 train.py를 고칠 것)",
        f"path: {VISION_DIR.joinpath('dataset').as_posix()}",
        "train: train/images",
        "val: val/images",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    DATA_YAML.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  데이터 설정 저장: {DATA_YAML}")


# ═══════════════════════════════════════════════════════════════════════
# 3단계: 학습 (GPU)
# ═══════════════════════════════════════════════════════════════════════
def check_gpu(device: str):
    import torch

    if device == "cpu":
        print("  [주의] CPU로 학습합니다. 매우 느립니다.")
        return
    if not torch.cuda.is_available():
        sys.exit("[오류] CUDA GPU를 찾지 못했습니다. NVIDIA 드라이버와 CUDA용 torch 설치를 확인하세요.\n"
                 "       (정말 CPU로 하려면 --device cpu)")
    print(f"  GPU: {torch.cuda.get_device_name(int(device.split(',')[0]))}")


def train(args):
    from ultralytics import YOLO

    model = YOLO(args.model)  # yolov8n.pt: COCO로 미리 학습된 가중치에서 시작(전이 학습)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        patience=args.patience,   # 검증 성능(fitness)이 이만큼 에폭 동안 안 좋아지면 조기 종료 → 과적합 방지
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,       # "0" = 첫 번째 GPU
        workers=args.workers,
        seed=args.seed,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        plots=True,               # YOLO 기본 그래프(results.png, confusion_matrix.png 등)도 저장

        # ── 온라인 증강: 학습 중 매 배치마다 무작위로 적용 (박스 좌표도 함께 변환됨) ──
        degrees=args.degrees,     # 회전: ±degrees 도
        fliplr=0.5,               # 좌우 대칭 확률
        flipud=args.flipud,       # 상하 대칭 확률 (교차로는 위에서 보는 화면이라 위아래가 바뀌어도 차는 차)
        translate=0.1,            # 평행 이동
        scale=0.5,                # 확대·축소
        mosaic=1.0,               # 4장 이어 붙이기
        # 카메라가 흑백이라 색상(H)·채도(S) 증강은 의미가 없어서 끈다. 밝기(V)만 바꾼다.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.4,
    )
    # model.trainer.save_dir: 이번 학습 결과가 저장된 폴더 (runs/<name>)
    return Path(model.trainer.save_dir)


# ═══════════════════════════════════════════════════════════════════════
# 4단계: best.pt 복사 + 손실 그래프 + 혼동 행렬
# ═══════════════════════════════════════════════════════════════════════
def plot_losses(save_dir: Path, report_dir: Path):
    """results.csv(에폭별 기록)에서 학습/검증 손실을 꺼내 한 장에 그린다.

    읽는 법: 학습 손실은 계속 내려가는데 검증 손실이 다시 올라가기 시작하면 과적합 신호.
    """
    import matplotlib
    matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
    import matplotlib.pyplot as plt

    csv_path = save_dir / "results.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    epochs = [int(float(r["epoch"])) for r in rows]

    # YOLOv8 손실 3종: box(박스 위치), cls(클래스 분류), dfl(박스 경계 분포)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, name in zip(axes[:3], ["box_loss", "cls_loss", "dfl_loss"]):
        ax.plot(epochs, [float(r[f"train/{name}"]) for r in rows], "o-", ms=3, label="train")
        ax.plot(epochs, [float(r[f"val/{name}"]) for r in rows], "s-", ms=3, label="val")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()

    # 총 손실(세 손실의 합)과 검증 mAP를 같이 보면 "언제가 제일 좋았는지" 보인다.
    ax = axes[3]
    tr_total = [sum(float(r[f"train/{n}"]) for n in ("box_loss", "cls_loss", "dfl_loss")) for r in rows]
    va_total = [sum(float(r[f"val/{n}"]) for n in ("box_loss", "cls_loss", "dfl_loss")) for r in rows]
    ax.plot(epochs, tr_total, "o-", ms=3, label="train total")
    ax.plot(epochs, va_total, "s-", ms=3, label="val total")
    ax.set_title("total loss  &  val mAP50-95")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    map_key = "metrics/mAP50-95(B)"
    if map_key in rows[0]:
        ax2 = ax.twinx()
        ax2.plot(epochs, [float(r[map_key]) for r in rows], "g--", label="val mAP50-95")
        ax2.set_ylim(0, 1)
        ax2.legend(loc="center right")
    ax.legend(loc="upper right")

    fig.tight_layout()
    out = report_dir / "loss_curves.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  손실 그래프: {out}")


def make_confusion_matrix(best_pt: Path, report_dir: Path, args):
    """best.pt 로 검증 데이터를 다시 평가해서 혼동 행렬을 만든다.

    행렬 읽는 법: 세로축 = 모델이 예측한 것, 가로축 = 실제 정답.
    'background' 행/열은 "아무것도 없는데 잡음(오탐)" / "있는데 못 잡음(미탐)"이다.
    """
    from ultralytics import YOLO

    model = YOLO(str(best_pt))
    metrics = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
        project=str(RUNS_DIR),
        name=f"{args.name}_val",
        exist_ok=True,
    )
    val_dir = Path(metrics.save_dir)
    for fname in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
        src = val_dir / fname
        if src.exists():
            shutil.copy2(src, report_dir / fname)
            print(f"  혼동 행렬: {report_dir / fname}")
    print(f"  검증 mAP50 = {metrics.box.map50:.3f},  mAP50-95 = {metrics.box.map:.3f}")


# ═══════════════════════════════════════════════════════════════════════
# 5단계: 물체별 채점 (티백·크리스피롤·비스킷·사탕을 따로 본다)
# ═══════════════════════════════════════════════════════════════════════
# 왜 필요한가? 넷 다 YOLO 클래스는 car 하나라서 mAP도 car 전체 점수 하나만 나온다.
# 평균이 좋아도 "사탕만 자주 놓친다" 같은 약점은 묻힌다. 그래서 검증 사진을
# 파일 이름(car_candy_...)으로 묶어서 물체마다 얼마나 잡았는지 따로 센다.
# 두 기준으로 채점한다. 0.5 = webcam_test.py 기본값, 0.25 = YOLO 기본값.
# 과자처럼 작은 물체는 위치는 맞혀도 신뢰도가 0.3~0.4로 낮게 나올 수 있어서,
# 기준을 낮췄을 때 재현율이 얼마나 오르는지(그리고 헛탐지가 늘지 않는지) 같이 본다.
EVAL_CONFS = (0.5, 0.25)


def box_iou(a, b):
    """두 박스 (x1,y1,x2,y2)가 겹치는 비율. 0 = 안 겹침, 1 = 완전히 같음."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_gt(label_path: Path, w: int, h: int):
    """YOLO 라벨(클래스 중심x 중심y 너비 높이, 0~1 비율)을 픽셀 (cls, x1,y1,x2,y2)로 바꾼다."""
    boxes = []
    for line in label_path.read_text(encoding="utf-8").split("\n"):
        v = line.split()
        if len(v) != 5:
            continue
        c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
        boxes.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return boxes


def per_object_report(best_pt: Path, report_dir: Path, args, conf: float = 0.5, iou_th: float = 0.5):
    """검증 사진마다 예측 박스와 정답 박스를 짝지어 물체별로 센다.

    conf=0.5 는 webcam_test.py 기본값과 같다 → 실제 화면에서 보게 될 결과와 같은 기준.
    짝짓기: IoU가 iou_th 이상인 것 중 가장 많이 겹치는 것끼리 1:1로 (욕심쟁이 방식).
      맞춤     = 위치도 맞고 클래스도 맞음
      클래스X  = 위치는 맞는데 다른 클래스로 잡음 (예: 사탕을 ambulance로)
      놓침     = 정답 박스인데 아무것도 못 잡음
      헛탐지   = 정답이 없는 곳에 박스를 그림 (손을 차로 잡는 등)
    """
    from ultralytics import YOLO

    model = YOLO(str(best_pt))
    stats = {}  # 묶음 이름 → 숫자들
    for img_path in sorted((VAL_DIR / "images").iterdir()):
        label_path = VAL_DIR / "labels" / (img_path.stem + ".txt")
        group = group_key(img_path, label_path)
        s = stats.setdefault(group, {"사진": 0, "정답": 0, "맞춤": 0, "클래스X": 0, "놓침": 0, "헛탐지": 0})
        s["사진"] += 1

        r = model.predict(str(img_path), conf=conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        h, w = r.orig_shape
        gts = read_gt(label_path, w, h)
        preds = list(zip(r.boxes.cls.cpu().numpy().astype(int).tolist(), r.boxes.xyxy.cpu().numpy().tolist()))
        s["정답"] += len(gts)

        # 겹치는 쌍을 IoU 큰 순서로 정렬해서, 이미 쓴 박스는 건너뛰며 1:1로 짝짓는다.
        pairs = sorted(((box_iou(g[1], p[1]), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)),
                       reverse=True)
        used_g, used_p = set(), set()
        for iou, gi, pi in pairs:
            if iou < iou_th:
                break
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            s["맞춤" if gts[gi][0] == preds[pi][0] else "클래스X"] += 1
        s["놓침"] += len(gts) - len(used_g)
        s["헛탐지"] += len(preds) - len(used_p)

    # 표로 출력하고 CSV로도 남긴다 (발표 자료에 쓸 수 있게).
    cols = ["사진", "정답", "맞춤", "클래스X", "놓침", "헛탐지"]
    print(f"  (conf ≥ {conf}, IoU ≥ {iou_th})")
    print(f"  {'묶음':16s}" + "".join(f"{c:>7s}" for c in cols) + "   재현율(맞춤/정답)")
    rows = []
    for g in sorted(stats):
        s = stats[g]
        recall = s["맞춤"] / s["정답"] if s["정답"] else float("nan")
        print(f"  {g:16s}" + "".join(f"{s[c]:>8d}" for c in cols) + f"   {recall:6.1%}")
        rows.append([g] + [s[c] for c in cols] + [f"{recall:.3f}"])
    out = report_dir / f"per_object_conf{conf:.2f}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: 엑셀에서 한글 안 깨짐
        csv.writer(f).writerows([["group"] + cols + ["recall"]] + rows)
    print(f"  물체별 결과: {out}")


# ═══════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(description="③ YOLOv8n 학습 (car / ambulance)")
    p.add_argument("--model", default="yolov8n.pt", help="시작 가중치 (CLAUDE.md 6절: YOLOv8n)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20, help="조기 종료 기다리는 에폭 수")
    p.add_argument("--imgsz", type=int, default=640, help="학습 입력 크기 (원본 1280x720 → 640으로 줄여 학습)")
    p.add_argument("--batch", type=int, default=16, help="GPU 메모리 부족(CUDA out of memory)이면 8로")
    p.add_argument("--device", default="0", help="GPU 번호. CPU는 'cpu'")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.2, help="검증용 비율 (기본 20%%)")
    p.add_argument("--degrees", type=float, default=15.0, help="회전 증강 범위(±도)")
    p.add_argument("--flipud", type=float, default=0.3, help="상하 대칭 확률")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="train", help="결과 폴더 이름: vision/runs/<name>")
    p.add_argument("--prepare-only", action="store_true", help="데이터 나누기·증강만 하고 종료")
    p.add_argument("--eval-only", action="store_true",
                   help="학습 없이 vision/best.pt 로 현재 val 세트를 물체별 채점만 한다")
    return p.parse_args()


def main():
    args = parse_args()

    if args.eval_only:
        # 데이터를 다시 나누지 않는다 → best.pt 를 학습할 때 쓴 val 세트 그대로 채점
        report_dir = RUNS_DIR / args.name / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        print("[물체별 채점] vision/best.pt")
        for c in EVAL_CONFS:
            per_object_report(VISION_DIR / "best.pt", report_dir, args, conf=c)
        return

    print("[1/5] 학습/검증 나누기")
    train_items = split_dataset(args.val_ratio, args.seed)

    print("[2/5] 노이즈·블러 증강 (학습용만)")
    augment_train(train_items, args.seed)
    write_data_yaml()
    if args.prepare_only:
        print("--prepare-only: 여기서 끝냅니다.")
        return

    print("[3/5] 학습")
    check_gpu(args.device)
    save_dir = train(args)

    print("[4/5] 결과 정리")
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        sys.exit(f"[오류] best.pt 가 없습니다: {best_pt}")
    shutil.copy2(best_pt, VISION_DIR / "best.pt")  # CLAUDE.md 8절: vision/best.pt
    print(f"  완성 모델: {VISION_DIR / 'best.pt'}")

    report_dir = save_dir / "report"
    report_dir.mkdir(exist_ok=True)
    plot_losses(save_dir, report_dir)
    make_confusion_matrix(best_pt, report_dir, args)

    print("[5/5] 묶음별 채점 (car / ambulance / background)")
    for c in EVAL_CONFS:
        per_object_report(best_pt, report_dir, args, conf=c)
    print(f"\n끝. 그래프는 여기서 보세요: {report_dir}")


# Windows에서는 DataLoader가 프로세스를 새로 띄울 때 이 파일을 다시 읽는다.
# 이 줄이 없으면 학습이 무한히 다시 시작되거나 오류가 난다.
if __name__ == "__main__":
    main()
