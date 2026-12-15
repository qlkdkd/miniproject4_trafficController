"""
③ 학습된 모델(best.pt) 웹캠 테스트 프로그램 (vision/webcam_test.py)

목적: 학습한 모델이 실제 카메라 화면에서 차/구급차/인증X 차량을 잘 잡는지 눈으로 확인한다.
      MQTT 발행은 하지 않는다(테스트 전용). 실제 발행 프로그램은 따로 만든다.

카메라 고르는 방식은 capture.py와 같다: LRCP V720P를 먼저 찾고, 없으면 번호를 골라서 쓴다.

실행 예 (vision 폴더에서)
  python webcam_test.py                       # 카메라 자동 선택
  python webcam_test.py --camera 1            # 1번 카메라 강제
  python webcam_test.py --source test.mp4     # 카메라 대신 동영상/사진 파일로 시험
  python webcam_test.py --source dataset/val/images              # 검증 사진 폴더를 한 장씩 넘겨 보기
  python webcam_test.py --source dataset/val/images --only candy # 사탕 사진만 (teabag/crispyroll/biscuit/candy/ambulance ...)

키
  q / ESC : 종료
  + / -   : 신뢰도 기준(conf) 0.05씩 올리기/내리기 → 오탐이 많으면 올리고, 놓치면 내린다
  s       : 지금 화면(박스 포함)을 vision/test_shots/ 에 저장
  space   : 일시 정지 / 다시 재생
  n / p   : (폴더 모드) 다음 / 이전 사진

폴더 모드에서 보이는 것
  - 화면 위에 파일 이름의 물체 종류(티백·크리스피롤·비스킷·사탕 등)를 띄운다.
    모델은 넷을 모두 car로만 알기 때문에, 어떤 과자를 잘 못 잡는지는 이렇게 사람이 보고 판단한다.
  - 옆 labels 폴더에 정답 라벨이 있으면 정답 박스를 흰색 얇은 선으로 그린다.
    흰 박스만 있고 색 박스가 없으면 = 놓친 것.
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# capture.py에 이미 있는 카메라 선택·한글 글자 함수를 그대로 쓴다(같은 코드를 두 번 쓰지 않기 위해).
from capture import FONT, FONT_BIG, draw_texts, select_camera

VISION_DIR = Path(__file__).resolve().parent
WINDOW = "webcam_test"
SHOT_DIR = VISION_DIR / "test_shots"

# 클래스별 박스 색 (BGR). capture.py 의 촬영 모드 색과 맞췄다.
CLASS_COLORS = {
    "car": (0, 255, 0),            # 초록
    "ambulance": (0, 0, 255),      # 빨강
}
# 팀 재논의(2026-12-15): car = 흰 종이컵(정상), ambulance = 바닥을 검게 칠한 종이컵(비정상)
CLASS_KO = {"car": "정상(흰 컵)", "ambulance": "비정상(검은 컵)"}

# CLAUDE.md 6절: 긴급차량은 "연속 5프레임 이상" 탐지될 때만 발행한다.
# 테스트 화면에서도 같은 규칙으로 "발행했을 상황인지"를 보여 줘서 실제 동작을 미리 확인한다.
EMERGENCY_MIN_FRAMES = 5

KEY_ESC = 27
KEY_SPACE = 32

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# reclassify_car.py 가 car 사진 이름에 붙인 물체 이름 → 화면에 띄울 한글
OBJECT_KO = {"teabag": "티백", "crispyroll": "크리스피롤", "biscuit": "비스킷", "candy": "사탕"}


def object_name(stem: str) -> str:
    """파일 이름에서 물체 종류를 읽는다.

    car_candy_20261215_..._blur → '사탕(car)',  ambulance_2026... → 'ambulance'
    """
    parts = stem.split("_")
    if parts[0] == "car" and len(parts) > 1 and not parts[1].isdigit():
        return f"{OBJECT_KO.get(parts[1], parts[1])}(car)"
    return parts[0]


def draw_ground_truth(frame, label_path: Path):
    """정답 라벨(YOLO 형식)을 흰색 얇은 박스로 그린다. 예측 박스와 겹쳐 보면 놓친 것이 보인다."""
    if not label_path.exists():
        return 0
    h, w = frame.shape[:2]
    n = 0
    for line in label_path.read_text(encoding="utf-8").split("\n"):
        v = line.split()
        if len(v) != 5:
            continue
        cx, cy, bw, bh = map(float, v[1:])
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(frame, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (255, 255, 255), 1)
        n += 1
    return n


def open_source(args):
    """카메라 또는 파일을 연다. (cap, 설명 글자) 를 돌려준다.

    사진 파일이면 cap 대신 이미지 배열, 폴더면 사진 경로 목록(list)을 돌려준다.
    """
    if args.source:
        path = args.source
        if not os.path.exists(path):
            sys.exit(f"[오류] 파일이 없습니다: {path}")
        if os.path.isdir(path):             # 폴더: 사진 목록
            files = sorted(p for p in Path(path).iterdir() if p.suffix.lower() in IMG_EXTS)
            if args.only:                   # 예: --only candy → car_candy_... 만
                files = [p for p in files if args.only in p.stem.split("_")[:2]]
            if not files:
                sys.exit(f"[오류] 폴더에 (조건에 맞는) 사진이 없습니다: {path}")
            return files, f"폴더: {len(files)}장"
        img = cv2.imread(path)
        if img is not None:                 # 사진 파일
            return img, f"사진: {os.path.basename(path)}"
        cap = cv2.VideoCapture(path)        # 동영상 파일
        if not cap.isOpened():
            sys.exit(f"[오류] 열 수 없는 파일입니다: {path}")
        return cap, f"동영상: {os.path.basename(path)}"

    cap, idx = select_camera(args.camera)
    # cv2.destroyWindow("capture")  # capture.py의 카메라 선택 화면이 떠 있었다면 닫는다
        # 번호 선택 화면은 V720P를 못 찾았을 때만 뜬다. 창이 없을 수도 있으니 에러를 무시한다.
    try:
        cv2.destroyWindow("capture")
    except cv2.error:
        pass
    if cap is None:
        sys.exit("[종료] 카메라를 선택하지 않았습니다.")
    return cap, f"카메라 {idx}번"


def draw_detections(frame, result, names):
    """박스와 '클래스 신뢰도'를 그리고, 클래스별 개수를 센다."""
    counts = {n: 0 for n in names.values()}
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return frame, counts

    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), conf, c in zip(xyxy, confs, clss):
        name = names[c]
        counts[name] += 1
        color = CLASS_COLORS.get(name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"{name} {conf:.2f}"   # 영어 글자라 cv2.putText로 충분(빠름)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return frame, counts


def main():
    p = argparse.ArgumentParser(description="best.pt 웹캠 테스트")
    p.add_argument("--model", default=str(VISION_DIR / "best.pt"))
    p.add_argument("--camera", type=int, default=None, help="카메라 번호 강제 지정 (생략하면 V720P 자동 탐색)")
    p.add_argument("--source", default=None, help="카메라 대신 쓸 사진/동영상 파일 또는 사진 폴더")
    p.add_argument("--only", default=None,
                   help="폴더 모드에서 이 물체만 보기 (car/ambulance)")
    p.add_argument("--conf", type=float, default=0.5, help="신뢰도 기준 (이보다 낮은 박스는 버림)")
    p.add_argument("--imgsz", type=int, default=640, help="학습 때와 같은 크기로 맞춘다")
    p.add_argument("--device", default=None, help="'0'=GPU, 'cpu'. 생략하면 GPU가 있으면 GPU")
    args = p.parse_args()

    # ── 1. 모델 불러오기 ──
    import torch
    from ultralytics import YOLO

    if not os.path.exists(args.model):
        sys.exit(f"[오류] 모델 파일이 없습니다: {args.model}  (train.py로 먼저 학습)")
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    names = model.names  # {0: 'ambulance', 1: 'car'} — 학습 때 정한 순서
    print(f"[모델] {args.model}  클래스={names}  장치={'GPU' if device != 'cpu' else 'CPU'}")

    # ── 2. 입력 열기 ──
    src, src_desc = open_source(args)
    is_folder = isinstance(src, list)
    is_image = isinstance(src, np.ndarray) or is_folder   # 폴더도 '한 장씩 보는 사진'처럼 다룬다
    idx = 0                                                # 폴더 모드: 지금 보는 사진 번호

    def load_folder_image(i):
        """폴더의 i번째 사진을 읽는다. 한글 경로에서도 되게 imdecode 사용."""
        return cv2.imdecode(np.fromfile(str(src[i]), dtype=np.uint8), cv2.IMREAD_COLOR)

    if is_folder:
        src_img = load_folder_image(idx)
    elif is_image:
        src_img = src
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)   # 창 크기를 마우스로 조절 가능
    cv2.resizeWindow(WINDOW, 1280, 720)

    conf = args.conf
    paused = False
    frame = src_img.copy() if is_image else None
    need_infer = True      # True일 때만 추론한다 (사진·일시 정지 중에는 conf가 바뀔 때만 다시 추론)
    emergency_streak = 0   # 구급차가 연속으로 잡힌 프레임 수
    fps = 0.0
    msg, msg_until = "", 0.0

    # ── 3. 반복: 프레임 읽기 → 추론 → 그리기 → 키 처리 ──
    while True:
        # 3-1. 새 프레임 읽기 (카메라·동영상이고 정지 상태가 아닐 때만)
        if not is_image and (not paused or frame is None):
            ok, new = src.read()
            if not ok or new is None:
                if args.source:          # 동영상이 끝나면 처음부터 다시
                    src.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("[경고] 카메라 프레임을 못 읽음. 연결을 확인하세요.")
                time.sleep(0.1)
                continue
            frame = new
            need_infer = True

        # 3-2. 추론
        if need_infer:
            need_infer = False
            t0 = time.time()
            # verbose=False: 매 프레임마다 콘솔에 결과를 찍지 않게
            result = model.predict(frame, conf=conf, imgsz=args.imgsz, device=device, verbose=False)[0]
            dt = time.time() - t0
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6)) if fps else 1.0 / max(dt, 1e-6)  # 깜빡임 줄이려 평균

            shown, counts = draw_detections(frame.copy(), result, names)
            n_gt = None
            if is_folder:   # 정답 박스: .../images/x.jpg → .../labels/x.txt
                n_gt = draw_ground_truth(shown, src[idx].parent.parent / "labels" / (src[idx].stem + ".txt"))
            if not paused and not is_image:   # 사진은 '연속 프레임'이 아니므로 긴급차량 연속 수를 세지 않는다   # 정지 화면을 다시 추론한 것은 '새 프레임'이 아니므로 세지 않는다
                emergency_streak = emergency_streak + 1 if counts.get("ambulance", 0) > 0 else 0

        # ── 화면 글자(한글) ──
        evp_on = emergency_streak >= EMERGENCY_MIN_FRAMES
        lines = [
            (15, 10, f"{src_desc} | 추론 {fps:4.1f} FPS | conf ≥ {conf:.2f}", (255, 255, 255), FONT),
        ]
        y = 45
        if is_folder:
            n_pred = sum(counts.values())
            lines.append((15, y, f"[{idx + 1}/{len(src)}] {object_name(src[idx].stem)}  "
                                 f"정답 {n_gt}개 / 잡음 {n_pred}개   {src[idx].name}", (0, 255, 255), FONT))
            y += 32
        for n in names.values():
            lines.append((15, y, f"{CLASS_KO.get(n, n)}({n}): {counts.get(n, 0)}대",
                          CLASS_COLORS.get(n, (255, 255, 255)), FONT))
            y += 32
        if evp_on:
            lines.append((15, y + 5, f"긴급차량 확정 ({emergency_streak}프레임 연속) → 발행 대상",
                          (0, 0, 255), FONT_BIG))
        elif emergency_streak > 0:
            lines.append((15, y + 5, f"긴급차량 후보 {emergency_streak}/{EMERGENCY_MIN_FRAMES}",
                          (0, 200, 255), FONT))
        h = shown.shape[0]
        if paused:
            lines.append((15, h - 70, "일시 정지 (space: 재생)", (0, 255, 255), FONT))
        if msg and time.time() < msg_until:
            lines.append((15, h - 105, msg, (0, 255, 255), FONT))
        help_text = "q:종료  +/-:conf  s:저장  n/p:다음/이전" if is_folder else "q:종료  +/-:conf  s:저장  space:정지"
        lines.append((15, h - 35, help_text, (200, 200, 200), FONT))
        cv2.imshow(WINDOW, draw_texts(shown, lines))

        # ── 키 처리 ──
        key = cv2.waitKey(30 if is_image else 1) & 0xFF
        if key in (ord("q"), ord("Q"), KEY_ESC):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # 창 X 버튼
            break
        if key in (ord("+"), ord("=")):
            conf = min(0.95, round(conf + 0.05, 2))
            need_infer = True   # 정지 화면·사진도 새 기준으로 다시 추론해서 바로 비교할 수 있게
        elif key in (ord("-"), ord("_")):
            conf = max(0.05, round(conf - 0.05, 2))
            need_infer = True
        elif key == KEY_SPACE and not is_image:
            paused = not paused
        elif is_folder and key in (ord("n"), ord("N"), ord("p"), ord("P")):
            step = 1 if key in (ord("n"), ord("N")) else -1
            idx = (idx + step) % len(src)          # 끝에서 넘기면 처음으로
            frame = load_folder_image(idx)
            need_infer = True
        elif key in (ord("s"), ord("S")):
            SHOT_DIR.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]   # 밀리초까지
            out = SHOT_DIR / f"test_{stamp}.jpg"
            # imencode + 직접 쓰기: 경로에 한글이 있어도 저장되게 (cv2.imwrite는 한글 경로 실패)
            ok, buf = cv2.imencode(".jpg", shown)
            if ok:
                out.write_bytes(buf.tobytes())
                msg, msg_until = f"저장: {out.name}", time.time() + 2
                print(f"[저장] {out}")

    if not is_image:   # 카메라·동영상만 release (사진·폴더는 열어 둔 장치가 없다)
        src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
