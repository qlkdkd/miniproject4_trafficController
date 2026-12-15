"""
③ YOLO 학습용 데이터 수집 프로그램 (웹캠 촬영)

실행 예:
    python vision/capture.py                 # LRCP V720P 카메라를 자동으로 찾음
    python vision/capture.py --camera 2      # 카메라 번호를 직접 지정
    python vision/capture.py --out vision/dataset/raw

조작:
    1          : 일반차량 모드 (파일 이름 car_...)
    2          : 긴급차량 모드 (파일 이름 ambulance_...)
    space      : 사진 촬영 (꾹 누르면 연속 촬영)
    ctrl+z     : 직전 사진 취소 (꾹 누르면 연속 취소) - 아직 저장 안 한 사진만
    ctrl+s     : 찍어 둔 사진을 디스크에 저장
    q          : 종료 (저장 안 한 사진이 있으면 확인 창: Enter=저장 후 종료, Esc=계속)

왜 "촬영"과 "저장"을 나눴나?
    - 지시 문서대로 ctrl+z로 잘못 찍은 사진을 바로 지울 수 있게 하려고,
      촬영한 사진은 먼저 메모리(JPEG 바이트)에 모아 두고 ctrl+s 때 한꺼번에 파일로 쓴다.
    - 원본 프레임(1280x720x3 = 약 2.7MB) 대신 JPEG(약 0.1~0.3MB)로 들고 있어서 수백 장도 메모리 걱정이 없다.

데이터 수집 팁 (라벨링은 나중에 수동으로):
    - 클래스는 car, ambulance 두 개 (CLAUDE.md 6절).
      팀 재논의 결과 물체는 종이컵 두 종류로 정했다: 그냥 종이컵(정상) / 검은색으로 칠한 종이컵(비정상).
    - 카메라(LPCR V720P)가 흑백이므로 색이 아니라 모양·무늬로 클래스가 구분되게 물체를 고른다.
    - 손·사람은 '라벨을 달지 않는다'. 손이 함께 찍힌 사진을 일부러 섞어 두면
      모델이 손을 배경으로 배워서 시연 때 손을 차로 오인하지 않는다.
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# 설정 상수
# ---------------------------------------------------------------------------
# 사용할 카메라는 LPCR V720P(흑백 카메라). Windows 장치 목록에는 "LRCP V720P"처럼
# 글자 순서가 다르게 잡힐 수 있어서, 철자와 상관없이 공통 부분 "V720P"로 찾는다.
TARGET_CAMERA_KEYWORD = "V720P"

# 촬영 모드: (키, 파일 이름 접두어 = CLAUDE.md 6절 클래스 이름, 화면 표시 이름, 표시 색(BGR))
# 왜 클래스 이름을 접두어로 쓰나? 라벨링할 때 파일 이름만 보고 어떤 클래스를 찍은 사진인지 바로 알 수 있게.
# 주의: 접두어는 '분류용 메모'일 뿐 라벨이 아니다. 라벨(박스)은 나중에 사진마다 직접 그린다.
MODES = {
    ord("1"): ("car", "일반차량", (0, 255, 0)),
    ord("2"): ("ambulance", "긴급차량", (0, 0, 255)),
}
DEFAULT_MODE_KEY = ord("1")

FRAME_W, FRAME_H = 1280, 720      # 학습 데이터 해상도(지시 문서)
JPEG_QUALITY = 95                 # 학습용이므로 화질을 높게
CAPTURE_INTERVAL = 0.15           # 꾹 눌러 연속 촬영할 때 최소 간격(초). 거의 같은 사진이 수십 장 쌓이는 것 방지
UNDO_INTERVAL = 0.10              # 꾹 눌러 연속 취소할 때 최소 간격(초)
MAX_PROBE_INDEX = 10              # 카메라 번호를 0~9까지 시험해 본다

DEFAULT_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "raw")
WINDOW = "capture"

# cv2.waitKey가 돌려주는 키 코드 (Windows 기본 창 기준)
KEY_SPACE = 32
KEY_ENTER = 13
KEY_ESC = 27
KEY_CTRL_Z = 26   # ctrl+z → 제어 문자 0x1A
KEY_CTRL_S = 19   # ctrl+s → 제어 문자 0x13


# ---------------------------------------------------------------------------
# 한글 글자 그리기
# ---------------------------------------------------------------------------
# cv2.putText는 한글을 못 그린다(??? 로 나옴). 그래서 PIL + 맑은 고딕으로 그린다.
def load_font(size):
    for path in (r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()   # 폰트가 없어도 프로그램이 죽지 않게


FONT = load_font(22)
FONT_BIG = load_font(40)


def draw_texts(img_bgr, items):
    """items: [(x, y, 글자, (B,G,R), font), ...] 를 img 위에 그려서 돌려준다."""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for x, y, text, bgr, font in items:
        rgb = (bgr[2], bgr[1], bgr[0])
        # 검은 테두리를 둘러 밝은 배경에서도 읽히게
        draw.text((x, y), text, font=font, fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 카메라 찾기
# ---------------------------------------------------------------------------
def get_camera_names():
    """DirectShow 장치 이름 목록. 순서가 cv2.CAP_DSHOW의 번호와 같다.
    pygrabber가 없으면 빈 목록(이름 없이 번호로만 고르게 됨)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception as e:
        print(f"[경고] 카메라 이름을 읽지 못함 ({e}). 'pip install pygrabber'를 확인하세요.")
        return []


def open_camera(index):
    """카메라를 열고 1280x720으로 설정한 뒤, 실제로 프레임이 나오는지 확인한다.
    실패하면 None."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)   # Windows에서는 DSHOW가 열기 빠르고 번호가 이름 목록과 일치
    if not cap.isOpened():
        cap.release()
        return None
    # MJPG로 받아야 USB 카메라가 1280x720에서도 프레임이 잘 나오는 경우가 많다
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    for _ in range(10):                 # 켜진 직후 몇 프레임은 비어 있을 수 있어서 여러 번 시도
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        time.sleep(0.05)
    cap.release()
    return None


def probe_cameras(names):
    """사용 가능한 카메라 번호를 모두 찾는다. [(번호, 이름), ...]"""
    count = max(len(names), MAX_PROBE_INDEX)
    found = []
    for i in range(count):
        cap = open_camera(i)
        if cap is not None:
            cap.release()
            found.append((i, names[i] if i < len(names) else "(이름 모름)"))
    return found


def choose_camera_by_key(available):
    """LRCP V720P를 못 쓸 때: 사용 가능한 번호를 화면에 띄우고 숫자 키로 고르게 한다."""
    lines = [(30, 30, "LRCP V720P 카메라를 사용할 수 없습니다.", (0, 200, 255), FONT),
             (30, 70, "사용할 카메라 번호를 누르세요 (q: 종료)", (255, 255, 255), FONT)]
    for k, (idx, name) in enumerate(available):
        lines.append((50, 120 + k * 36, f"[{idx}] {name}", (0, 255, 0), FONT))
    if not available:
        lines.append((50, 120, "사용 가능한 카메라가 없습니다. 연결을 확인하세요.", (0, 0, 255), FONT))
    screen = draw_texts(np.zeros((max(240, 160 + len(available) * 36), 720, 3), np.uint8), lines)

    valid = {idx for idx, _ in available}
    while True:
        cv2.imshow(WINDOW, screen)
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), ord("Q")):
            return None
        if ord("0") <= key <= ord("9") and (key - ord("0")) in valid:
            return key - ord("0")
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # 창 X 버튼
            return None


def select_camera(forced_index):
    names = get_camera_names()
    print("[카메라 목록]", list(enumerate(names)) if names else "(이름 정보 없음)")

    # 1) 사용자가 --camera로 지정했으면 그 번호
    if forced_index is not None:
        cap = open_camera(forced_index)
        if cap is not None:
            return cap, forced_index
        print(f"[경고] {forced_index}번 카메라를 열 수 없음. 자동 선택으로 넘어갑니다.")

    # 2) 이름에 V720P가 들어간 카메라를 반드시 우선 사용
    for i, name in enumerate(names):
        if TARGET_CAMERA_KEYWORD.lower() in name.lower():
            cap = open_camera(i)
            if cap is not None:
                print(f"[카메라] {i}번 '{name}' 사용")
                return cap, i
            print(f"[경고] '{name}'({i}번)가 있지만 열 수 없음 (다른 프로그램이 쓰는 중인지 확인)")

    # 3) 못 쓰면 사용 가능한 번호를 보여 주고 숫자 키로 선택
    available = probe_cameras(names)
    while True:
        idx = choose_camera_by_key(available)
        if idx is None:
            return None, None
        cap = open_camera(idx)
        if cap is not None:
            print(f"[카메라] {idx}번 사용 (대체 카메라)")
            return cap, idx
        print(f"[경고] {idx}번을 열 수 없음. 다시 고르세요.")


# ---------------------------------------------------------------------------
# 저장
# ---------------------------------------------------------------------------
def count_saved(out_dir, prefix=""):
    """폴더에 있는 jpg 수. prefix를 주면 그 클래스(car_ / ambulance_)만 센다."""
    if not os.path.isdir(out_dir):
        return 0
    return sum(1 for f in os.listdir(out_dir)
               if f.lower().endswith(".jpg") and f.startswith(prefix))


def save_pending(pending, out_dir):
    """메모리에 모아 둔 사진을 파일로 쓴다. 성공한 개수를 돌려준다.
    cv2.imwrite는 경로에 한글이 있으면 실패하므로, 이미 인코딩한 바이트를 open()으로 직접 쓴다."""
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for filename, data in pending:
        try:
            with open(os.path.join(out_dir, filename), "wb") as f:
                f.write(data)
            saved += 1
        except OSError as e:
            print(f"[오류] {filename} 저장 실패: {e}")
    print(f"[저장] {saved}장 → {out_dir}")
    return saved


# ---------------------------------------------------------------------------
# 메인 루프
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="YOLO 학습용 사진 촬영")
    parser.add_argument("--camera", type=int, default=None, help="카메라 번호 강제 지정 (생략하면 V720P 자동 탐색)")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="사진 저장 폴더")
    args = parser.parse_args()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cap, cam_index = select_camera(args.camera)
    if cap is None:
        print("[종료] 카메라를 선택하지 않았습니다.")
        cv2.destroyAllWindows()
        return

    pending = []                 # [(파일 이름, JPEG 바이트), ...] 아직 저장 안 한 사진
    mode_key = DEFAULT_MODE_KEY  # 지금 촬영 모드 (1=일반, 2=긴급)
    # 클래스별로 이미 폴더에 저장된 장수 (예: {"car": 120, "ambulance": 40})
    saved = {cls: count_saved(args.out, cls + "_") for cls, _, _ in MODES.values()}
    last_capture = 0.0
    last_undo = 0.0
    message, message_until = "", 0.0
    flash_until = 0.0            # 촬영 순간 테두리를 번쩍여서 찍힌 걸 눈으로 확인
    confirm_quit = False         # '저장하시겠습니까?' 확인 창 상태
    warned_size = False
    fail_count = 0

    def say(text, sec=1.5):
        nonlocal message, message_until
        message, message_until = text, time.time() + sec
        print(text)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                # 카메라가 잠깐 끊겨도 죽지 않고 다시 시도
                fail_count += 1
                if fail_count % 30 == 1:
                    print("[경고] 프레임을 읽지 못함. 카메라 연결을 확인하세요.")
                frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
            else:
                fail_count = 0

            # 카메라가 1280x720을 지원하지 않으면 강제로 맞춘다(학습 데이터 크기 통일)
            if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                if not warned_size:
                    print(f"[경고] 카메라 해상도가 {frame.shape[1]}x{frame.shape[0]}입니다. "
                          f"{FRAME_W}x{FRAME_H}로 늘려 저장합니다.")
                    warned_size = True
                frame = cv2.resize(frame, (FRAME_W, FRAME_H))

            # ---- 화면 표시용 사본 (저장 사진에는 글자가 들어가면 안 되므로 원본은 그대로 둔다) ----
            view = frame.copy()
            now = time.time()

            mode_cls, mode_label, mode_color = MODES[mode_key]
            # 모드를 헷갈려 잘못 찍지 않도록 화면 테두리를 모드 색(초록=일반, 빨강=긴급)으로 두른다.
            # (흑백 카메라라도 미리보기 창의 테두리·글자는 컬러로 보인다. 저장 사진에는 들어가지 않음)
            cv2.rectangle(view, (0, 0), (FRAME_W - 1, FRAME_H - 1), mode_color, 4)
            if now < flash_until:
                cv2.rectangle(view, (0, 0), (FRAME_W - 1, FRAME_H - 1), (255, 255, 255), 12)

            # 클래스별 미저장/저장 장수 (예: "일반차량 3/120  긴급차량 0/40")
            counts = "   ".join(
                f"{label} {sum(1 for n, _ in pending if n.startswith(cls + '_'))}/{saved[cls]}"
                for cls, label, _ in MODES.values())
            items = [
                (15, 10, f"[{mode_label} 모드]  파일 이름 {mode_cls}_...", mode_color, FONT_BIG),
                (15, 62, f"카메라 {cam_index}번  |  미저장/저장됨: {counts}", (0, 255, 255), FONT),
                # 모드 키 안내는 MODES에서 자동으로 만든다(모드를 추가해도 여기를 고칠 필요 없음)
                (15, FRAME_H - 72, "   ".join(f"{chr(k)}: {label}" for k, (_, label, _) in MODES.items()),
                 (255, 255, 255), FONT),
                (15, FRAME_H - 40, "space: 촬영   ctrl+z: 취소   ctrl+s: 저장   q: 종료",
                 (255, 255, 255), FONT),
            ]
            if now < message_until:
                items.append((15, 97, message, (0, 255, 0), FONT))

            if confirm_quit:
                # 반투명 어두운 상자 위에 확인 문구
                overlay = view.copy()
                cv2.rectangle(overlay, (240, 240), (1040, 480), (0, 0, 0), -1)
                view = cv2.addWeighted(overlay, 0.75, view, 0.25, 0)
                items += [
                    (420, 270, "저장하시겠습니까?", (0, 255, 255), FONT_BIG),
                    (400, 340, f"저장하지 않은 사진 {len(pending)}장", (255, 255, 255), FONT),
                    (300, 400, "Enter: 저장 후 종료      Esc: 계속 촬영", (255, 255, 255), FONT),
                ]
            view = draw_texts(view, items)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF

            # 창의 X 버튼을 눌렀을 때도 q와 똑같이 처리
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                if not pending:
                    break
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)   # 확인 창을 띄우려고 다시 연다
                confirm_quit = True
                continue

            if key == 255:          # 아무 키도 안 눌림
                continue

            # ---- 확인 창이 떠 있을 때는 Enter / Esc만 받는다 ----
            if confirm_quit:
                if key == KEY_ENTER:
                    save_pending(pending, args.out)
                    pending.clear()
                    break
                if key == KEY_ESC:
                    confirm_quit = False
                    say("계속 촬영합니다.")
                continue

            # ---- 평상시 키 ----
            if key in MODES:
                # 모드만 바뀐다. 이미 찍어 둔 사진의 이름(접두어)은 그대로 유지된다.
                if key != mode_key:
                    mode_key = key
                    say(f"{MODES[key][1]} 모드로 전환 (파일 이름 {MODES[key][0]}_...)")

            elif key == KEY_SPACE:
                # 꾹 누르면 OS 키 반복으로 space가 계속 들어온다 → 간격만 지켜서 연속 촬영
                if now - last_capture >= CAPTURE_INTERVAL and fail_count == 0:
                    ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    if ok_enc:
                        # 예: car_20261215_142301_123.jpg / ambulance_20261215_142301_456.jpg
                        name = (MODES[mode_key][0] + "_"
                                + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg")
                        pending.append((name, buf.tobytes()))
                        last_capture = now
                        flash_until = now + 0.08
                        message, message_until = f"촬영: {name} (미저장 {len(pending)}장)", now + 1.0

            elif key == KEY_CTRL_Z:
                if now - last_undo >= UNDO_INTERVAL:
                    last_undo = now
                    if pending:
                        name, _ = pending.pop()
                        message, message_until = f"취소: {name} (남은 미저장 {len(pending)}장)", now + 1.0
                    else:
                        message, message_until = "취소할 미저장 사진이 없습니다 (저장된 사진은 폴더에서 지우세요)", now + 1.5

            elif key == KEY_CTRL_S:
                if pending:
                    n = save_pending(pending, args.out)
                    # 저장 후 클래스별 개수는 폴더를 다시 세서 맞춘다(일부 저장 실패해도 정확)
                    saved = {cls: count_saved(args.out, cls + "_") for cls in saved}
                    pending.clear()
                    say(f"{n}장 저장 완료 → {args.out}", 2.0)
                else:
                    say("저장할 사진이 없습니다.")

            elif key in (ord("q"), ord("Q")):
                if pending:
                    confirm_quit = True
                else:
                    break

    except KeyboardInterrupt:
        # 터미널에서 Ctrl+C로 끊은 경우: 찍은 사진을 잃지 않도록 저장한다
        if pending:
            print("\n[중단] Ctrl+C 감지 → 미저장 사진을 저장합니다.")
            save_pending(pending, args.out)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    summary = ", ".join(f"{cls} {count_saved(args.out, cls + '_')}장" for cls, _, _ in MODES.values())
    print(f"[종료] 폴더의 사진 수: {summary} ({args.out})")


if __name__ == "__main__":
    sys.exit(main())
