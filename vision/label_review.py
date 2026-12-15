"""
③ 라벨 확인·수정 도구 (vision/label_review.py)

auto_label.py 가 "사람이 봐야 한다"고 남긴 사진(dataset/review_list.txt)을 하나씩 띄운다.
자동 라벨이 맞으면 Enter, 틀리면 마우스로 다시 그린다.

실행 (vision 폴더에서)
    python label_review.py            # review_list.txt 의 사진만
    python label_review.py --all      # raw 의 모든 사진 (전체 검수)

조작
    마우스 드래그 : 박스 새로 그리기 (기존 박스는 지워짐. 사진마다 컵은 하나)
    Enter / Space: 지금 박스로 저장하고 다음 사진
                   (unlabeled 폴더 사진이면 raw 로 되돌려 놓는다 → 학습에 들어감)
    x            : 이 사진 제외 (컵이 거의 안 보임 등) → dataset/excluded/ 로 옮김
    a / d        : 이전 / 다음 사진 (저장 안 함)
    q / Esc      : 종료

클래스는 파일 이름(car_ / ambulance_)으로 정해지므로 박스 위치만 고치면 된다.
박스는 손에 가려진 부분까지 포함해 '컵 전체'를 감싸게 그린다.
"""

import argparse
import shutil
from pathlib import Path

import cv2

from auto_label import CLASS_NAMES, DATASET_DIR, RAW_DIR, REVIEW_LIST, class_from_filename, to_yolo_line

EXCLUDED_DIR = DATASET_DIR / "excluded"
WINDOW = "label_review"
VIEW_SCALE = 0.75   # 1280x720 은 노트북 화면에 꽉 차서 조금 줄여서 보여 준다


def read_box(label_path: Path, w, h):
    """YOLO 라벨 첫 줄 → 픽셀 박스. 없으면 None."""
    if not label_path.exists():
        return None
    v = label_path.read_text(encoding="utf-8").split()
    if len(v) < 5:
        return None
    cx, cy, bw, bh = (float(x) for x in v[1:5])
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


class Drawer:
    """마우스 드래그로 박스를 그리는 상태를 담는다 (OpenCV 마우스 콜백용)."""
    def __init__(self):
        self.box = None       # 원본 좌표 [x1,y1,x2,y2]
        self.start = None

    def on_mouse(self, event, x, y, flags, param):
        # 화면 좌표 → 원본 좌표 (줄여서 보여 주므로 다시 키운다)
        X, Y = x / VIEW_SCALE, y / VIEW_SCALE
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = (X, Y)
            self.box = [X, Y, X, Y]
        elif event == cv2.EVENT_MOUSEMOVE and self.start:
            self.box = [self.start[0], self.start[1], X, Y]
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            x1, y1 = self.start
            self.box = [min(x1, X), min(y1, Y), max(x1, X), max(y1, Y)]
            self.start = None


def build_list(use_all):
    if use_all:
        return sorted(p for p in RAW_DIR.glob("*.jpg"))
    if not REVIEW_LIST.exists():
        raise SystemExit("[안내] review_list.txt 가 없습니다. 먼저 python auto_label.py 를 실행하세요.")
    items = [DATASET_DIR / line.strip() for line in REVIEW_LIST.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [p for p in items if p.exists()]


def main():
    ap = argparse.ArgumentParser(description="자동 라벨 확인·수정")
    ap.add_argument("--all", action="store_true", help="raw 의 모든 사진을 검수")
    args = ap.parse_args()

    items = build_list(args.all)
    if not items:
        print("확인할 사진이 없습니다.")
        return

    drawer = Drawer()
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, drawer.on_mouse)
    i, done = 0, set()

    while 0 <= i < len(items):
        img_path = items[i]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        cls_name = class_from_filename(img_path)
        drawer.box = read_box(RAW_DIR / (img_path.stem + ".txt"), w, h)

        while True:
            view = img.copy()
            if drawer.box:
                x1, y1, x2, y2 = map(int, drawer.box)
                color = (0, 0, 255) if cls_name == "ambulance" else (0, 255, 0)
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 3)
            where = "unlabeled(컵 못 찾음)" if img_path.parent.name == "unlabeled" else "raw"
            info = f"[{i + 1}/{len(items)}] {img_path.name}  class={cls_name}  ({where})"
            cv2.putText(view, info.encode("ascii", "ignore").decode(), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(view, "drag=box  Enter=save  x=exclude  a/d=prev/next  q=quit",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(WINDOW, cv2.resize(view, None, fx=VIEW_SCALE, fy=VIEW_SCALE))
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 32):                       # Enter / Space → 저장
                if drawer.box is None or drawer.box[2] - drawer.box[0] < 5:
                    print("  박스가 없습니다. 드래그로 그리거나 x로 제외하세요.")
                    continue
                dst_img = RAW_DIR / img_path.name
                if img_path != dst_img:               # unlabeled → raw 로 되돌림
                    shutil.move(str(img_path), dst_img)
                    items[i] = dst_img
                line = to_yolo_line(CLASS_NAMES.index(cls_name), drawer.box, w, h)
                (RAW_DIR / (img_path.stem + ".txt")).write_text(line + "\n", encoding="utf-8")
                print(f"  저장: {img_path.name}")
                done.add(img_path.name)
                i += 1
                break
            if key == ord("x"):                       # 제외
                EXCLUDED_DIR.mkdir(parents=True, exist_ok=True)
                shutil.move(str(img_path), EXCLUDED_DIR / img_path.name)
                lbl = RAW_DIR / (img_path.stem + ".txt")
                if lbl.exists():
                    shutil.move(str(lbl), EXCLUDED_DIR / lbl.name)
                print(f"  제외: {img_path.name} → excluded/")
                items.pop(i)
                break
            if key == ord("d"):
                i += 1
                break
            if key == ord("a"):
                i = max(0, i - 1)
                break
            if key in (ord("q"), 27):
                i = -1
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                i = -1
                break

    cv2.destroyAllWindows()
    left = [p.name for p in items if p.parent.name == "unlabeled"]
    print(f"\n저장한 사진 {len(done)}장. unlabeled 에 남은 사진 {len(left)}장 (학습에 안 들어감).")


if __name__ == "__main__":
    main()
