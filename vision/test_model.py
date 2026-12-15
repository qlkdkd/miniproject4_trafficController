"""
③ 학습된 모델 자동 테스트 (vision/test_model.py) — 사람 조작 없이 끝까지 돌고 합격/불합격을 출력한다.

train.py 가 이미 검증 세트 점수(mAP)를 낸다. 여기서는 "시연에서 실제로 문제 될 상황"을 따로 확인한다.

  테스트 1. 검증 사진    : 학습에 안 쓴 사진에서 컵 1개를 맞는 클래스로 잡는가?
  테스트 2. 빈 장면      : 컵이 없는 화면에서 아무것도 안 잡는가? (헛탐지 → 대기 대수 부풀림)
  테스트 3. 여러 대 세기 : 흰 컵·검은 컵을 한 화면에 여러 개 붙여 넣은 합성 사진에서 개수가 맞는가?
                           (우리 사진은 한 장에 컵 1개뿐이라, 대기 대수를 셀 수 있는지 따로 확인해야 한다)
  테스트 4. 밝기 변화    : 화면을 어둡게/밝게 바꿔도 잡는가? (발표장 조명이 다를 수 있다)
  테스트 5. 속도         : 한 프레임 추론 시간. 2초 안에 긴급차량 5프레임 연속(CLAUDE.md 6절)을 채우려면 충분히 빨라야 한다.

실행 (vision 폴더에서)
    python test_model.py                    # vision/best.pt 로 테스트
    python test_model.py --model runs/cups/weights/best.pt --conf 0.5
결과 그림: vision/test_results/ (테스트별로 박스를 그린 사진)
"""

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
DATASET_DIR = VISION_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
VAL_DIR = DATASET_DIR / "val"
OUT_DIR = VISION_DIR / "test_results"

COLORS = {"car": (0, 255, 0), "ambulance": (0, 0, 255)}


# ── 공통 도우미 ────────────────────────────────────────────────────────
def read_labels(label_path: Path, w, h):
    """YOLO 라벨 → [(클래스번호, (x1,y1,x2,y2)), ...] 픽셀 좌표."""
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) != 5:
            continue
        c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
        out.append((c, (int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))))
    return out


def predict(model, img, args):
    """예측 결과를 [(클래스이름, 신뢰도, (x1,y1,x2,y2)), ...] 로 돌려준다."""
    r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
    return [(model.names[int(c)], float(s), tuple(int(v) for v in b))
            for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]


def draw(img, preds, title):
    img = img.copy()
    for name, s, (x1, y1, x2, y2) in preds:
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS.get(name, (255, 255, 0)), 3)
        cv2.putText(img, f"{name} {s:.2f}", (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS.get(name, (255, 255, 0)), 2)
    cv2.putText(img, title, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return img


def save_sheet(images, path, cols=4):
    """여러 장을 줄여서 한 장으로 이어 붙여 저장 (한눈에 확인용)."""
    if not images:
        return
    tiles = [cv2.resize(im, (480, 270)) for im in images]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def count_by_class(preds):
    c = {"car": 0, "ambulance": 0}
    for name, _, _ in preds:
        c[name] = c.get(name, 0) + 1
    return c


# ── 테스트 1: 검증 사진 ────────────────────────────────────────────────
def test_val(model, args, names):
    imgs = sorted((VAL_DIR / "images").glob("*.jpg"))
    if not imgs:
        print("  [건너뜀] dataset/val 이 없습니다. train.py 를 먼저 실행하세요.")
        return None
    ok, wrong_cls, miss, extra, shown = 0, 0, 0, 0, []
    for p in imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gts = read_labels(VAL_DIR / "labels" / (p.stem + ".txt"), w, h)
        preds = predict(model, img, args)
        want = count_by_class([(names[c], 0, b) for c, b in gts])
        got = count_by_class(preds)
        if want == got:
            ok += 1
        else:
            # 왜 틀렸는지 나눠서 센다
            if sum(want.values()) == sum(got.values()):
                wrong_cls += 1
            elif sum(got.values()) < sum(want.values()):
                miss += 1
            else:
                extra += 1
            shown.append(draw(img, preds, f"WRONG want={want} got={got}"))
            print(f"    틀림: {p.name}  정답 {want}  예측 {got}")
    save_sheet(shown, OUT_DIR / "1_val_wrong.jpg")
    acc = ok / len(imgs)
    print(f"  검증 사진 {len(imgs)}장: 개수·클래스 모두 맞음 {ok}장 ({acc:.0%})  "
          f"| 클래스 틀림 {wrong_cls} / 놓침 {miss} / 헛탐지 {extra}")
    return acc >= 0.9


# ── 테스트 2: 빈 장면 ──────────────────────────────────────────────────
def make_background():
    """raw 사진들의 '중앙값' 영상 = 컵·손이 지워진 빈 책상.
    (컵 위치가 사진마다 달라서, 픽셀마다 중앙값을 내면 대부분 책상 바닥이 남는다)"""
    paths = sorted(RAW_DIR.glob("*.jpg"))
    stack = np.stack([cv2.imread(str(p)) for p in paths[::2]])
    return np.median(stack, axis=0).astype(np.uint8)


def test_empty(model, args, bg):
    preds = predict(model, bg, args)
    cv2.imwrite(str(OUT_DIR / "2_empty.jpg"), draw(bg, preds, f"empty scene: {len(preds)} detections"))
    print(f"  빈 장면 헛탐지: {len(preds)}개 {[(n, round(s, 2)) for n, s, _ in preds]}")
    return len(preds) == 0


# ── 테스트 3: 여러 대 세기 (합성) ──────────────────────────────────────
def collect_cup_crops(names):
    """raw 의 라벨 박스로 컵 이미지를 잘라 모은다. 손이 없는(배경과 비슷한) 사진만 쓰도록
    여유 있게 많이 모은 뒤 무작위로 고른다."""
    crops = {"car": [], "ambulance": []}
    for lbl in sorted(RAW_DIR.glob("*.txt")):
        if lbl.name == "classes.txt":
            continue
        img = cv2.imread(str(lbl.with_suffix(".jpg")))
        h, w = img.shape[:2]
        for c, (x1, y1, x2, y2) in read_labels(lbl, w, h):
            crops[names[c]].append(img[max(0, y1):y2, max(0, x1):x2].copy())
    return crops


def test_multi(model, args, bg, names, trials=12):
    """빈 책상 위에 컵 2~5개(흰·검은 섞어서)를 겹치지 않게 붙여 넣고 개수를 센다."""
    rng = random.Random(0)
    crops = collect_cup_crops(names)
    # 컵이 놓일 수 있는 책상 영역 (raw 라벨 박스들이 있던 범위)
    H, W = bg.shape[:2]
    ok, shown = 0, []
    for t in range(trials):
        canvas = bg.copy()
        n = rng.randint(2, 5)
        want = {"car": 0, "ambulance": 0}
        placed = []
        for _ in range(n):
            cls = rng.choice(["car", "ambulance"])
            crop = rng.choice(crops[cls])
            ch, cw = crop.shape[:2]
            for _try in range(50):   # 다른 컵과 겹치지 않는 자리를 찾는다
                x, y = rng.randint(0, int(W * 0.55)), rng.randint(int(H * 0.3), H - ch)
                box = (x, y, x + cw, y + ch)
                if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                    canvas[y:y + ch, x:x + cw] = crop
                    placed.append(box)
                    want[cls] += 1
                    break
        preds = predict(model, canvas, args)
        got = count_by_class(preds)
        hit = got == want
        ok += hit
        shown.append(draw(canvas, preds, f"{'OK' if hit else 'WRONG'} want={want} got={got}"))
        print(f"    합성 {t + 1:2d}: 정답 {want}  예측 {got}  {'OK' if hit else '틀림'}")
    save_sheet(shown, OUT_DIR / "3_multi.jpg")
    print(f"  여러 대 세기: {ok}/{trials} 장면 정확")
    return ok / trials >= 0.75


# ── 테스트 4: 밝기 변화 ────────────────────────────────────────────────
def test_brightness(model, args, names):
    imgs = sorted((VAL_DIR / "images").glob("*.jpg"))
    if not imgs:
        return None
    results = {}
    shown = []
    for factor in (0.6, 0.8, 1.2):
        ok = 0
        for p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            want = count_by_class([(names[c], 0, b) for c, b in read_labels(VAL_DIR / "labels" / (p.stem + ".txt"), w, h)])
            dim = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
            preds = predict(model, dim, args)
            ok += count_by_class(preds) == want
            if p == imgs[0]:
                shown.append(draw(dim, preds, f"brightness x{factor}"))
        results[factor] = ok / len(imgs)
        print(f"  밝기 x{factor}: {ok}/{len(imgs)} ({results[factor]:.0%})")
    save_sheet(shown, OUT_DIR / "4_brightness.jpg", cols=3)
    return min(results.values()) >= 0.8


# ── 테스트 5: 속도 ─────────────────────────────────────────────────────
def test_speed(model, args, bg):
    for _ in range(3):                       # 처음 몇 번은 GPU 준비 때문에 느리므로 버린다
        predict(model, bg, args)
    n = 30
    t0 = time.time()
    for _ in range(n):
        predict(model, bg, args)
    ms = (time.time() - t0) / n * 1000
    print(f"  추론 {ms:.1f} ms/프레임 (약 {1000 / ms:.0f} FPS)")
    # 긴급차량 5프레임 연속 확인이 0.5초 안에 끝나려면 프레임당 100ms 이하가 필요
    return ms <= 100


def main():
    ap = argparse.ArgumentParser(description="학습된 모델 자동 테스트")
    ap.add_argument("--model", default=str(VISION_DIR / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.5, help="webcam_test.py 기본값과 같게 0.5")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO
    args.device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    names = model.names
    print(f"[모델] {args.model}  클래스={names}  conf≥{args.conf}")
    if set(names.values()) != {"car", "ambulance"}:
        print("  [경고] 클래스가 car/ambulance 두 개가 아닙니다. 새로 학습한 모델이 맞는지 확인하세요.")
    OUT_DIR.mkdir(exist_ok=True)

    bg = make_background()
    cv2.imwrite(str(OUT_DIR / "background.jpg"), bg)

    report = {}
    print("\n[테스트 1] 검증 사진");      report["1 검증 사진"] = test_val(model, args, names)
    print("\n[테스트 2] 빈 장면");        report["2 빈 장면"] = test_empty(model, args, bg)
    print("\n[테스트 3] 여러 대 세기");   report["3 여러 대 세기"] = test_multi(model, args, bg, names)
    print("\n[테스트 4] 밝기 변화");      report["4 밝기 변화"] = test_brightness(model, args, names)
    print("\n[테스트 5] 속도");           report["5 속도"] = test_speed(model, args, bg)

    print("\n================ 결과 ================")
    for k, v in report.items():
        print(f"  {k:12s}: {'건너뜀' if v is None else ('합격' if v else '불합격')}")
    print(f"  그림: {OUT_DIR}")
    return 0 if all(v is not False for v in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
