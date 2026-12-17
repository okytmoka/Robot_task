"""
ゴミ箱の「緑の線」を越えたゴミを検出して警告するプログラム

考え方:
  カメラはゴミ箱を真上から撮る。ゴミが緑テープの高さを越えると、
  上から見たときに緑のリングがゴミで「隠れる」。
  → 緑リングのうち何%が見えなくなったか（遮蔽率）で判定する。

使い方:
  # 画像で判定（結果画像は out/ に保存）
  python trash_line_detector.py --image IMG_4808.jpg IMG_4810.jpg IMG_4811.jpg

  # Webカメラでリアルタイム判定（Raspberry Pi / PC 共通）
  python trash_line_detector.py --camera 0
    - 起動するとまず登録画面が出るので、空のゴミ箱の緑の線の上を4点以上クリックして
      Enter で決定する。位置は ring_calib.json に保存され、以後は固定
      カメラを斜めにした場合は、登録画面で f キーを押して奥側（top など）を選ぶ
    - 判定中: c キーでクリック登録をやり直す / q キーで終了

  # 前回クリックした位置をそのまま使う（起動時のクリックを省略）
  python trash_line_detector.py --camera 0 --use-calib

  # 画像を使ってリング位置をクリック登録する場合
  python trash_line_detector.py --calib IMG_4808.jpg

  # 警告音のテスト（Raspberry Pi で音が出るか確認）
  python trash_line_detector.py --test-sound
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

# ===================== パラメータ =====================
PROC_WIDTH = 640                 # 処理用に縮小する幅（Raspberry Pi でも軽い）
GREEN_LOW = (35, 50, 20)         # HSV 下限（影の暗い緑・ゴミ袋越しの薄い緑も拾う）
GREEN_HIGH = (90, 255, 255)      # HSV 上限
LOOSE_LOW = (30, 30, 30)         # 見え方チェック用のゆるい下限（薄い・黄緑っぽい緑も拾う）
N_BINS = 36                      # リングを何分割して見え方を調べるか（10°ずつ）
BAND = 0.12                      # リングの前後何割を調べるか
BIN_VISIBLE = 0.08               # 区間内の緑画素率がこれ以上なら「見えている」
WARN_OCCLUDED = 0.50             # 遮蔽率がこれ以上で「警告」（赤い画面＋警告音）
OCCLUDED_THRESHOLD = 0.25        # 遮蔽率がこれ以上で「注意」（黄色い表示のみ・音なし）
MAX_GAP_DEG = 30                 # 連続してこの角度以上隠れていても「注意」
CONSEC_FRAMES = 5                # カメラ時: 連続この回数越えたら警告（誤報防止）
CALIB_FILE = "ring_calib.json"
BEEP_FREQ = 2000                 # 警告音の高さ（Hz）
BEEP_ONCE = True                 # True: 越えた瞬間に1回だけ鳴らす / False: 越えている間ずっと鳴らす
JUDGE_SIDE = "all"               # 判定に使う側の初期値: all / top / right / bottom / left
SOUND_DEVICE = None              # Raspberry Pi の音の出力先。例: "plughw:0,0"（aplay -l で番号を確認）


# ===================== 画像の読み書き =====================
# cv2.imread / imwrite は Windows で日本語を含むパスを扱えないため、この2つを使う
def imread(path):
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".jpg", img)
    if ok:
        buf.tofile(path)
    return ok


# ===================== 検出処理 =====================
def resize(img, width=PROC_WIDTH):
    h, w = img.shape[:2]
    s = width / w
    return cv2.resize(img, (width, int(h * s))), s


def green_mask(bgr):
    bgr = cv2.medianBlur(bgr, 5)     # Webカメラのざらざらしたノイズを消す
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, GREEN_LOW, GREEN_HIGH)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def visible_mask(bgr, strict):
    """リングが「見えているか」を調べる用のマスク。
    位置探し用(strict)に加えて、ゴミ袋越し・オレンジの上などで薄く黄緑っぽく
    写ったテープも拾う。リングの帯の中しか見ないので、ゆるくしても誤検出しにくい"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.bitwise_or(strict, cv2.inRange(hsv, LOOSE_LOW, GREEN_HIGH))


def ellipse_dists(pts, ellipse):
    """各点が楕円からどれだけ離れているか（1.0 = ちょうど楕円上）"""
    (ex, ey), (ma, mi), ang = ellipse
    t = np.radians(ang)
    p = pts.astype(np.float64) - (ex, ey)
    u = p[:, 0] * np.cos(t) + p[:, 1] * np.sin(t)
    v = -p[:, 0] * np.sin(t) + p[:, 1] * np.cos(t)
    return np.sqrt((u / (ma / 2)) ** 2 + (v / (mi / 2)) ** 2)


def ring_score(pts, e, tol, keep):
    """楕円が「一周にわたって、まんべんなく緑で埋まっているか」の点数（最大 36）
    点の数だけで比べると大きな楕円ほどノイズを拾って有利になるので、
    36区間それぞれの緑の密度（上限1）を足し合わせる"""
    (ex, ey), (ma, mi), _ = e
    inl = pts[np.abs(ellipse_dists(pts, e) - 1) < tol]
    th = np.arctan2(inl[:, 1] - ey, inl[:, 0] - ex)
    cnt = np.bincount(((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36, minlength=36)
    r = (ma + mi) / 4                               # 平均半径
    band_area = (2 * np.pi * r / 36) * (2 * r * tol)  # 1区間の帯の面積
    return float(np.minimum(cnt / keep / band_area, 1).sum())


def find_ring(mask, iters=400, tol=0.08):
    """緑画素にリングの楕円を当てはめる（RANSAC）。見つからなければ None

    緑画素からランダムに数点選んで楕円を作り、ring_score が一番高いものを選ぶ。
    ゴミ箱の壁に映った緑やノイズがあっても、本物のリングに当てはまりやすい。"""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 300:
        return None
    pts = np.column_stack([xs, ys])
    rng = np.random.default_rng(0)                 # 毎回同じ結果になるよう固定
    n = len(pts)
    if n > 4000:                                   # 速度のため間引く
        pts = pts[rng.choice(n, 4000, replace=False)]
    keep = len(pts) / n                            # 間引いた割合

    best, best_score = None, 0
    for _ in range(iters):
        sample = pts[rng.choice(len(pts), 6, replace=False)].astype(np.float32)
        try:
            e = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        (ex, ey), (ma, mi), _ = e
        a, b = max(ma, mi), min(ma, mi)
        # ほぼ真上から見たリングだけ: 横長すぎない・小さすぎない・大きすぎない
        if not (b / max(a, 1e-6) > 0.6 and 0.15 * w < a < 1.3 * max(w, h)):
            continue
        if not (0 <= ex < w and 0 <= ey < h):
            continue
        score = ring_score(pts, e, tol, keep)
        if score > best_score:
            best, best_score = e, score
    if best is None:
        return None

    # 仕上げ: 選んだ楕円の近くの緑画素だけで当てはめ直す（2回）
    for band in (0.12, 0.08):
        near = pts[np.abs(ellipse_dists(pts, best) - 1) < band]
        if len(near) < 50:
            break
        best = cv2.fitEllipse(near.astype(np.float32))
    (ex, ey), (ma, mi), ang = best
    return {"center": [ex, ey], "axes": [ma, mi], "angle": ang}


def ring_bins(mask, ring):
    """リングを N_BINS 個の区間に分け、各区間の緑画素率を返す"""
    h, w = mask.shape
    (cx, cy), (ma, mi), ang = ring["center"], ring["axes"], ring["angle"]
    band = np.zeros((h, w), np.uint8)
    outer = ((cx, cy), (ma * (1 + BAND), mi * (1 + BAND)), ang)
    inner = ((cx, cy), (ma * (1 - BAND), mi * (1 - BAND)), ang)
    cv2.ellipse(band, outer, 255, -1)
    cv2.ellipse(band, inner, 0, -1)

    ys, xs = np.nonzero(band)
    theta = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360) % 360
    idx = (theta / (360 / N_BINS)).astype(int) % N_BINS
    is_green = mask[ys, xs] > 0
    total = np.bincount(idx, minlength=N_BINS).astype(float)
    green = np.bincount(idx, weights=is_green, minlength=N_BINS)
    return green / np.maximum(total, 1)


def judge(bgr, ref=None):
    """1枚のフレームを判定する。画像でもカメラでも同じ関数を使う"""
    small, scale = resize(bgr)
    mask = green_mask(small)                 # リングの位置探し用（厳しめ）
    vmask = visible_mask(small, mask)        # 見えているかの確認用（ゆるめ）

    if ref is not None:                      # 登録済みリングを使う（カメラ固定時）
        ring = ref["ring"]
        ratio = ring_bins(vmask, ring)
        base = np.array(ref["bins"])
        visible = ratio >= np.maximum(base * 0.4, 0.05)
        valid = base >= BIN_VISIBLE          # もともと見えていた区間だけ評価
        valid &= side_mask(ref.get("side", "all"))  # 斜めカメラ: 奥側だけで判定
    else:                                    # 毎回その画像からリングを探す
        ring = find_ring(mask)
        if ring is None:
            return {"over": True, "caution": True, "occluded": 1.0, "gap": 360, "ring": None,
                    "small": small, "mask": mask, "visible": None,
                    "msg": "green line not found"}
        ratio = ring_bins(vmask, ring)
        visible = ratio >= BIN_VISIBLE
        valid = np.ones(N_BINS, bool)

    # 判定1: リング全体のうち隠れている割合
    occluded = 1.0 - visible[valid].sum() / max(valid.sum(), 1)
    # 判定2: 連続して隠れている一番長い区間（ゴミが一部にだけかかった場合に効く）
    gap = longest_gap(visible | ~valid) * 360 / N_BINS
    over = occluded >= WARN_OCCLUDED                                   # 警告（音あり）
    caution = over or occluded >= OCCLUDED_THRESHOLD or gap >= MAX_GAP_DEG  # 注意（線にかかり始め）
    return {"over": over, "caution": caution, "occluded": float(occluded), "gap": gap,
            "ring": ring, "small": small, "mask": mask, "visible": visible,
            "valid": valid, "msg": ""}


SIDES = ["all", "top", "right", "bottom", "left"]


def side_mask(side):
    """リングのうち判定に使う区間（画面のどちら側の半分か）
    カメラを斜めにしたときは、奥側（ゴミが線を越えると隠れる側）だけを使う"""
    c = np.radians((np.arange(N_BINS) + 0.5) * 360 / N_BINS)   # 各区間の真ん中の角度
    return {"all": np.ones(N_BINS, bool), "top": np.sin(c) < 0, "bottom": np.sin(c) > 0,
            "right": np.cos(c) > 0, "left": np.cos(c) < 0}[side]


def longest_gap(visible):
    """リング上で連続して見えない区間の最大長（区間数）。リングは一周つながっている"""
    if not visible.any():
        return len(visible)
    hidden = np.roll(~visible, -int(np.argmax(visible)))  # 見える区間から数え始める
    best = cur = 0
    for h in hidden:
        cur = cur + 1 if h else 0
        best = max(best, cur)
    return best


# ===================== 表示・警告 =====================
def draw(res, blink=True):
    img = res["small"].copy()
    ring = res["ring"]
    if ring is not None:
        (cx, cy), (ma, mi), ang = ring["center"], ring["axes"], ring["angle"]
        for i, vis in enumerate(res["visible"]):
            a0, a1 = i * 360 / N_BINS - ang, (i + 1) * 360 / N_BINS - ang
            if not res["valid"][i]:
                col = (128, 128, 128)        # 登録時から見えない区間（判定に使わない）
            else:
                col = (0, 255, 0) if vis else (0, 0, 255)
            cv2.ellipse(img, (int(cx), int(cy)), (int(ma / 2), int(mi / 2)),
                        ang, a0, a1, col, 4)
    txt = f"occluded {res['occluded'] * 100:.0f}%  gap {res['gap']:.0f}deg"
    if res["over"]:
        if blink:
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (img.shape[1], img.shape[0]), (0, 0, 255), -1)
            img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 12)
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 0, 200), -1)
        cv2.putText(img, "WARNING: TRASH OVER LINE!", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    elif res["caution"]:
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 200, 255), -1)
        cv2.putText(img, "CAUTION: NEAR THE LINE", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    else:
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), (0, 140, 0), -1)
        cv2.putText(img, "OK", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(img, txt + ("  " + res["msg"] if res["msg"] else ""), (15, img.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def make_beep_wav():
    """警告音（ピピピッ）の wav ファイルを作り、そのパスを返す"""
    import tempfile
    import wave
    path = os.path.join(tempfile.gettempdir(), "trash_beep.wav")
    if not os.path.exists(path):
        sr = 44100
        t = np.arange(int(sr * 0.2)) / sr
        tone = (np.sin(2 * np.pi * BEEP_FREQ * t) * 20000).astype(np.int16)
        gap = np.zeros(int(sr * 0.1), np.int16)
        data = np.concatenate([tone, gap] * 3)
        data = np.column_stack([data, data])        # ステレオ（HDMI 出力はステレオのみの機器が多い）
        with wave.open(path, "w") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(sr)
            f.writeframes(data.tobytes())
    return path


def play_beep():
    """警告音を1回鳴らす。鳴らせたら None、失敗したら理由の文字列を返す"""
    if sys.platform.startswith("win"):
        import winsound
        for _ in range(3):
            winsound.Beep(BEEP_FREQ, 200)
            time.sleep(0.1)
        return None

    # Raspberry Pi / Jetson（Linux）: 使える再生コマンドを順に試す
    import shutil
    import subprocess
    path = make_beep_wav()
    players = []
    if SOUND_DEVICE:                                  # 出力先を指定した場合
        players.append(["aplay", "-q", "-D", SOUND_DEVICE, path])
    players += [["aplay", "-q", path],               # ALSA（標準）
                ["pw-play", path],                   # PipeWire（最近の Raspberry Pi OS）
                ["paplay", path]]                    # PulseAudio
    errors = []
    for cmd in players:
        if shutil.which(cmd[0]) is None:
            errors.append(f"{cmd[0]}: コマンドがありません")
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return None
        errors.append(f"{' '.join(cmd[:-1])}: {r.stderr.strip() or '失敗'}")
    return "\n".join(errors)


class Beeper:
    """別スレッドで警告音を鳴らす（メインの画像処理を止めない）"""
    def __init__(self):
        self.busy = False
        self.reported = False

    def _play(self):
        try:
            err = play_beep()
            if err and not self.reported:            # 失敗の理由は1回だけ表示
                print("警告音を鳴らせませんでした:\n" + err)
                self.reported = True
        finally:
            self.busy = False

    def beep(self):
        if not self.busy:
            self.busy = True
            threading.Thread(target=self._play, daemon=True).start()


# ===================== キャリブレーション =====================
def calibrate(bgr):
    """画像1枚で、クリックしてリングを登録する"""
    data = manual_calibrate(lambda: bgr)
    if data is None:
        raise RuntimeError("登録をやめました")
    save_ref(data)
    print(f"リング位置を {CALIB_FILE} に保存しました")
    return data


def make_ref(bgr, ring=None):
    """今の画像からリングの位置と、各区間の見え方を記録する
    ring を渡したときはその位置を使う（手動で決めた場合）"""
    small, _ = resize(bgr)
    mask = green_mask(small)
    if ring is None:
        ring = find_ring(mask)
    if ring is None:
        return None
    return {"ring": ring, "bins": ring_bins(visible_mask(small, mask), ring).tolist()}


def ellipse_from_points(pts):
    """クリックした点を通る楕円を求める
    5点以上: 普通の楕円（傾きあり）を当てはめる
    4点    : 傾きなしの楕円 x² + B·y² + C·x + D·y + E = 0 を解く"""
    pts = np.asarray(pts, np.float64)
    if len(pts) >= 5:
        (ex, ey), (ma, mi), ang = cv2.fitEllipse(pts.astype(np.float32))
        return {"center": [ex, ey], "axes": [ma, mi], "angle": ang}
    if len(pts) != 4:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([y * y, x, y, np.ones(4)])
    try:
        B, C, D, E = np.linalg.solve(A, -x * x)
    except np.linalg.LinAlgError:
        return None
    if B <= 0:                                     # 楕円にならない点の並び
        return None
    cx, cy = -C / 2, -D / (2 * B)
    k = cx * cx + B * cy * cy - E                  # (x-cx)² + B(y-cy)² = k
    if k <= 0:
        return None
    rx, ry = math.sqrt(k), math.sqrt(k / B)
    return {"center": [cx, cy], "axes": [2 * rx, 2 * ry], "angle": 0.0}


def snap_to_green(small, ring):
    """クリックで決めた楕円を、近くの緑テープにぴったり合わせ直す。
    合わせ直した結果がクリック位置から大きくずれたら、クリックの楕円をそのまま使う"""
    mask = green_mask(small)
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return ring, False
    pts = np.column_stack([xs, ys])
    e = (tuple(ring["center"]), tuple(ring["axes"]), ring["angle"])
    for band in (0.12, 0.08):
        near = pts[np.abs(ellipse_dists(pts, e) - 1) < band]
        if len(near) < 50:
            return ring, False
        e = cv2.fitEllipse(near.astype(np.float32))
    (ex, ey), (ma, mi), ang = e
    r0 = sum(ring["axes"]) / 4
    moved = math.hypot(ex - ring["center"][0], ey - ring["center"][1])
    size = (ma + mi) / 4 / r0
    if moved > 0.1 * r0 or not 0.85 < size < 1.15:
        return ring, False
    return {"center": [ex, ey], "axes": [ma, mi], "angle": ang}, True


def manual_calibrate(get_frame, win="calibration"):
    """画面上で緑の線を4点以上クリックしてリングの位置を決める。
    get_frame: 呼ぶたびに画像を返す関数（カメラなら最新フレーム）
    戻り値: 登録データ（中止したら None）"""
    pts = []
    side = [JUDGE_SIDE]                              # 判定に使う側（f キーで切り替え）

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print("緑の線の上を、見えている範囲でなるべく広く散らして4点以上クリックしてください")
    print("  左クリック: 点を追加 / 右クリック or z: 1つ戻す / r: 全部消す")
    print("  f: 判定に使う側を切り替え（斜めカメラなら奥側を選ぶ）")
    print("  Enter or Space: 決定 / Esc: やめる")
    while True:
        frame = get_frame()
        if frame is None:
            return None
        small, _ = resize(frame)
        img = small.copy()
        ring = ellipse_from_points(pts) if len(pts) >= 4 else None
        snapped = False
        if ring is not None:
            ring, snapped = snap_to_green(small, ring)
            (cx, cy), (ma, mi), ang = ring["center"], ring["axes"], ring["angle"]
            cv2.ellipse(img, (int(cx), int(cy)), (int(ma / 2), int(mi / 2)), ang, 0, 360,
                        (0, 255, 255), 1)
            for i, use in enumerate(side_mask(side[0])):    # 判定に使う区間を太く
                if use:
                    a0 = i * 360 / N_BINS - ang
                    cv2.ellipse(img, (int(cx), int(cy)), (int(ma / 2), int(mi / 2)), ang,
                                a0, a0 + 360 / N_BINS, (0, 255, 255), 4)
        for p in pts:
            cv2.circle(img, p, 5, (0, 0, 255), -1)
            cv2.circle(img, p, 6, (255, 255, 255), 1)
        cv2.rectangle(img, (0, 0), (img.shape[1], 84), (50, 50, 50), -1)
        cv2.putText(img, f"Click 4+ points on the green line  ({len(pts)} points)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        sub = ("Enter: OK   z/right-click: undo   r: reset   Esc: cancel"
               if ring is not None else "z/right-click: undo   r: reset   Esc: cancel")
        if ring is not None:
            sub += "   (snapped)" if snapped else ""
        elif len(pts) >= 4:
            sub = "These points do not make a ring. Move them apart."
        cv2.putText(img, sub, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 255), 1)
        cv2.putText(img, f"f: judge side = {side[0]}  (tilted camera: choose the far side)",
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 255), 1)
        cv2.imshow(win, img)

        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, 32) and ring is not None:     # Enter / Space
            data = make_ref(frame, ring)
            data["side"] = side[0]
            cv2.destroyWindow(win)
            use = side_mask(side[0])
            bad = int(sum(b < BIN_VISIBLE for b, u in zip(data["bins"], use) if u))
            if bad > use.sum() // 4:
                print(f"注意: 判定に使う部分のうち {bad * 360 // N_BINS}° 分は緑が見えていません。"
                      "ゴミ箱を空にして、線の上をクリックしたか確認してください")
            print(f"判定に使う側: {side[0]}")
            return data
        if key in (ord("z"), 8) and pts:                 # z / Backspace
            pts.pop()
        if key == ord("r"):
            pts.clear()
        if key == ord("f"):
            side[0] = SIDES[(SIDES.index(side[0]) + 1) % len(SIDES)]
        if key == 27:                                    # Esc
            cv2.destroyWindow(win)
            return None


def save_ref(data):
    with open(CALIB_FILE, "w") as f:
        json.dump(data, f, indent=1)


def load_ref(use):
    if use and os.path.exists(CALIB_FILE):
        with open(CALIB_FILE) as f:
            return json.load(f)
    return None


# ===================== モード =====================
def run_images(paths, ref, show):
    os.makedirs("out", exist_ok=True)
    beeper = Beeper()
    for p in paths:
        img = imread(p)
        if img is None:
            print(f"{p}: 読み込めません"); continue
        res = judge(img, ref)
        state = ("警告（音あり）" if res["over"] else
                 "注意（線にかかり始め）" if res["caution"] else "OK")
        print(f"{p}: {state}  遮蔽率 {res['occluded'] * 100:.0f}%  "
              f"連続で隠れた区間 {res['gap']:.0f}° {res['msg']}")
        out = draw(res)
        imwrite(os.path.join("out", "result_" + os.path.basename(p)), out)
        if show:
            if res["over"]:
                beeper.beep()
            cv2.imshow("result", out)
            cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_camera(cam_id, ref):
    # Windows は標準の方式だと開くのに時間がかかる・止まることがあるので DirectShow を使う
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(cam_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("カメラが開けません"); return

    def read_frame():
        ok, f = cap.read()
        return f if ok else None

    def register():
        data = manual_calibrate(read_frame)
        if data is not None:
            save_ref(data)
            print(f"リング位置を {CALIB_FILE} に保存しました（以後は固定）")
        return data

    # 起動時: 保存済みの位置を使う指定がなければ、まず手動で登録する
    if ref is None:
        print("空のゴミ箱を映して、緑の線の位置を登録します")
        ref = register()
        if ref is None:
            print("登録をやめたので終了します")
            cap.release(); cv2.destroyAllWindows(); return
    else:
        print(f"{CALIB_FILE} のリング位置を使います（固定）")

    beeper = Beeper()
    count = 0          # 連続で「越えた」フレーム数
    clear = 0          # 連続で「越えていない」フレーム数
    alerted = False    # 今回の「越えた」で、もう音を鳴らしたか
    print("q: 終了   c: クリックでリングを登録し直す")
    while True:
        frame = read_frame()
        if frame is None:
            break
        res = judge(frame, ref)
        count = count + 1 if res["over"] else 0
        clear = 0 if res["over"] else clear + 1
        res["over"] = count >= CONSEC_FRAMES        # 連続で越えたときだけ警告
        if res["over"]:
            if not (BEEP_ONCE and alerted):
                beeper.beep()
                alerted = True
        elif clear >= CONSEC_FRAMES:
            alerted = False                          # ゴミが線の下に戻ったら、次に越えたときまた鳴らす
        blink = int(time.time() * 3) % 2 == 0
        cv2.imshow("trash monitor", draw(res, blink))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            count, clear, alerted = 0, 0, False
            ref = register() or ref                  # やめたときは前の位置のまま
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", help="判定する画像")
    ap.add_argument("--camera", type=int, help="カメラ番号（通常 0）")
    ap.add_argument("--calib", help="空のゴミ箱の画像で、クリックしてリングを登録")
    ap.add_argument("--use-calib", action="store_true",
                    help=f"{CALIB_FILE} の登録リングを使う（カメラ時は起動時のクリックを省略）")
    ap.add_argument("--no-show", action="store_true", help="画像モードでウィンドウを出さない")
    ap.add_argument("--test-sound", action="store_true", help="警告音を1回鳴らしてテストする")
    a = ap.parse_args()

    if a.test_sound:
        print("警告音を鳴らします...")
        err = play_beep()
        print("鳴らしました（聞こえなければ音の出力先を確認）" if err is None
              else "鳴らせませんでした:\n" + err)
        return
    if a.calib:
        calibrate(imread(a.calib))
    ref = load_ref(a.use_calib)
    if a.image:
        run_images(a.image, ref, not a.no_show)
    elif a.camera is not None:
        run_camera(a.camera, ref)
    elif not a.calib:
        ap.print_help()


if __name__ == "__main__":
    main()
