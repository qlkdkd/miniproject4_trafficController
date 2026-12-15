"""
③ 자동 라벨링 (vision/auto_label.py)

무엇을 하나?
    dataset/raw 의 사진마다 YOLO 라벨 파일(.txt)을 자동으로 만든다.
        car_2026...jpg        →  car_2026...txt        (흰 종이컵 = 정상)
        ambulance_2026...jpg  →  ambulance_2026...txt  (바닥을 검게 칠한 종이컵 = 비정상)

어떻게 하나? (두 가지 정보를 합친다)
    1) "어디에" 있나 → 예전에 학습한 모델(best.pt)에게 묻는다.
       예전 모델은 '바닥이 빨간 종이컵'을 ambulance로 배웠다. 흑백 카메라에서는 빨강도 어둡게 보여서
       이번의 흰 컵·검은 컵을 둘 다 "컵 모양 물체 = ambulance"로 잘 찾는다(직접 확인함).
       반대로 예전 모델의 car 박스는 대부분 '손'이라서 버린다.
    2) "무엇인지" → 파일 이름 앞부분에서 가져온다.
       capture.py로 찍을 때 1(car)/2(ambulance) 모드를 골라 찍었고, 사진마다 컵이 하나씩만 있다.
       그래서 위치만 맞으면 클래스는 틀릴 수가 없다.

결과 분류
    OK      : 컵 박스가 하나이고 신뢰도가 높음 → 라벨 저장
    REVIEW  : 박스가 여러 개이거나 신뢰도가 낮음 → 제일 그럴듯한 박스로 라벨을 저장하되,
              사람이 label_review.py 로 꼭 확인해야 한다
    MISSING : 컵을 못 찾음 → 사진을 dataset/unlabeled/ 로 옮긴다
              (왜 옮기나? train.py는 라벨 없는 사진을 '아무것도 없는 배경'으로 학습한다.
               컵이 있는데 배경이라고 가르치면 모델이 컵을 무시하게 된다.)

실행 (vision 폴더에서)
    python auto_label.py                 # 라벨 만들기 + 미리보기 그림 저장
    python auto_label.py --overwrite     # 이미 있는 라벨도 다시 만들기
    다음 단계: python label_review.py    # REVIEW·MISSING 사진을 사람이 확인/수정
"""

import argparse
import shutil
from pathlib import Path

import cv2

VISION_DIR = Path(__file__).resolve().parent
DATASET_DIR = VISION_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
UNLABELED_DIR = DATASET_DIR / "unlabeled"     # 컵을 못 찾은 사진을 잠시 옮겨 두는 곳
PREVIEW_DIR = DATASET_DIR / "label_preview"   # 박스를 그린 확인용 그림
REVIEW_LIST = DATASET_DIR / "review_list.txt" # 사람이 확인할 사진 목록 (label_review.py가 읽음)

# 클래스 번호. train.py 의 CLASS_NAMES 와 순서가 반드시 같아야 한다.
CLASS_NAMES = ["ambulance", "car"]

HELPER_MODEL = VISION_DIR / "best.pt"   # 위치를 찾아 줄 예전 모델
HELPER_CUP_CLASS = "ambulance"          # 예전 모델에서 '컵'을 뜻하는 클래스 이름
MIN_CONF = 0.15                         # 이보다 낮은 박스는 아예 후보로도 안 본다
OK_CONF = 0.45                          # 이 이상이고 후보가 하나뿐이면 사람 확인 없이 OK

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def class_from_filename(img_path: Path):
    """car_2026... → 'car'. 모르는 접두어면 None."""
    prefix = img_path.stem.split("_")[0]
    return prefix if prefix in CLASS_NAMES else None


def to_yolo_line(cls_id, box, w, h):
    """픽셀 박스 (x1,y1,x2,y2) → YOLO 한 줄 '클래스 중심x 중심y 너비 높이' (0~1 비율)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def find_cup_boxes(model, img_path):
    """예전 모델로 컵 후보 박스를 찾는다. [(신뢰도, (x1,y1,x2,y2)), ...] 신뢰도 높은 순."""
    r = model.predict(str(img_path), conf=MIN_CONF, verbose=False)[0]
    cands = []
    for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
        if model.names[int(c)] == HELPER_CUP_CLASS:     # 손(car)으로 잡은 박스는 버린다
            cands.append((float(s), tuple(b)))
    return sorted(cands, reverse=True), r.orig_shape    # orig_shape = (높이, 너비)


def save_preview(img_path, box, status, cls_name):
    """박스를 그린 그림을 label_preview/<상태>/ 에 저장 → 탐색기에서 훑어보며 확인."""
    img = cv2.imread(str(img_path))
    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        color = (0, 0, 255) if cls_name == "ambulance" else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, cls_name, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    out = PREVIEW_DIR / status / img_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def main():
    p = argparse.ArgumentParser(description="best.pt + 파일 이름으로 자동 라벨링")
    p.add_argument("--overwrite", action="store_true", help="이미 있는 .txt 라벨도 다시 만든다")
    args = p.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(HELPER_MODEL))
    if HELPER_CUP_CLASS not in model.names.values():
        raise SystemExit(f"[오류] {HELPER_MODEL.name} 에 '{HELPER_CUP_CLASS}' 클래스가 없습니다: {model.names}")

    # 미리보기는 매번 새로 만든다(예전 결과와 섞이지 않게)
    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)

    # 라벨링 도구가 클래스 이름을 알 수 있게 classes.txt 도 같이 둔다
    (RAW_DIR / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    counts = {"OK": 0, "REVIEW": 0, "MISSING": 0, "SKIP": 0}
    review = []
    for img_path in sorted(RAW_DIR.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        label_path = img_path.with_suffix(".txt")
        if label_path.exists() and not args.overwrite:
            counts["SKIP"] += 1
            continue

        cls_name = class_from_filename(img_path)
        if cls_name is None:
            print(f"  [건너뜀] 파일 이름으로 클래스를 알 수 없음: {img_path.name}")
            continue

        cands, (h, w) = find_cup_boxes(model, img_path)

        if not cands:
            # 컵을 못 찾음 → raw 에서 빼 둔다 (배경으로 잘못 학습되는 것 방지)
            status = "MISSING"
            save_preview(img_path, None, status, cls_name)
            UNLABELED_DIR.mkdir(parents=True, exist_ok=True)
            shutil.move(str(img_path), UNLABELED_DIR / img_path.name)
            if label_path.exists():
                label_path.unlink()
            review.append(f"unlabeled/{img_path.name}")
        else:
            conf, box = cands[0]    # 사진마다 컵은 하나 → 가장 확실한 박스 하나만 쓴다
            status = "OK" if (len(cands) == 1 and conf >= OK_CONF) else "REVIEW"
            label_path.write_text(to_yolo_line(CLASS_NAMES.index(cls_name), box, w, h) + "\n", encoding="utf-8")
            save_preview(img_path, box, status, cls_name)
            if status == "REVIEW":
                review.append(f"raw/{img_path.name}")
            print(f"  {status:7s} {img_path.name}  conf={conf:.2f}  후보 {len(cands)}개")
        counts[status] += 1

    REVIEW_LIST.write_text("\n".join(review) + ("\n" if review else ""), encoding="utf-8")
    print(f"\n[결과] {counts}")
    print(f"  확인용 그림: {PREVIEW_DIR}  (OK / REVIEW / MISSING 폴더)")
    print(f"  사람이 확인할 사진 {len(review)}장 → python label_review.py")


if __name__ == "__main__":
    main()
