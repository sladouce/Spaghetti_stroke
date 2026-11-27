"""Reconstruct head and torso orientation from raw XDF inertial data.

Convention (stated explicitly, this is the point of the script):
  World frame at the standing baseline: Z up (anti-gravity), heading from the
  magnetometer. All angles are expressed RELATIVE to the participant's own
  standing baseline posture, so baseline = (0, 0, 0).
  pitch  positive = forward flexion  (nose / sternum toward the table)
  roll   positive = lateral tilt to the participant's RIGHT
  yaw    positive = axial rotation to the participant's RIGHT (clockwise from above)

Orientation: computed sample by sample from the low-pass filtered (0.8 Hz)
accelerometer and magnetometer (TRIAD / eCompass construction, see `ecompass`).
Gravity fixes pitch and roll and the magnetic field fixes yaw. The gyroscope is
not integrated (it is used only to check the standing baseline), so the
estimates do not drift and no detrending is applied.

Forward direction is not known a priori from the sensor axes, so it is estimated
per participant as the principal axis of trunk tilt excursions during the meal,
signed toward the larger excursions (leaning toward the plate); see
`forward_from_excursions`. The planarity of these excursions is recorded per
participant so the assumption can be checked.
"""
import numpy as np, pandas as pd, pyxdf, warnings, json, os
from scipy.spatial.transform import Rotation
from scipy.signal import butter, filtfilt
warnings.filterwarnings('ignore')

HEAD_HZ, TORSO_HZ = 100.0, 25.0
BASELINE_S = 8.0          # quiet standing window at the start of the recording
BASELINE_SKIP_S = 1.0     # discard the first second (sensor settling)


def _stream_map(path, names):
    st, _ = pyxdf.load_xdf(path, select_streams=[{'name': n} for n in names])
    return {s['info']['name'][0]: s for s in st}


def _triaxial(S, prefix):
    """Single-channel streams ACC_X/Y/Z -> (t, Nx3) on the X-channel time base."""
    t = np.asarray(S[prefix + 'X']['time_stamps'], float)
    cols = [np.interp(t, np.asarray(S[prefix + c]['time_stamps'], float),
                      np.asarray(S[prefix + c]['time_series'], float).ravel()) for c in 'XYZ']
    return t, np.column_stack(cols)


def _resample(t, v, grid):
    return np.column_stack([np.interp(grid, t, v[:, k]) for k in range(v.shape[1])])


def _lowpass(x, hz, fc=0.8):
    """Zero-phase low-pass. Removes linear acceleration and magnetic transients,
    keeping the slow postural component that defines orientation during a meal."""
    if fc >= hz / 2:
        return x
    b, a = butter(2, fc / (hz / 2), btype='low')
    return filtfilt(b, a, x, axis=0)


def ecompass(t_acc, acc, t_mag, mag, hz, t0, fc=0.8):
    """Per-sample sensor->world rotation from gravity and the magnetic field.

    World frame is East-North-Up (right-handed, Z up), shared by every sensor,
    so head and torso are
    directly comparable. This is algebraic (the TRIAD / eCompass construction):
    gravity fixes two rotational degrees of freedom and the magnetic field fixes
    the third. No filter state, no convergence, no gyroscope drift.
    """
    tmax = min(t_acc[-1], t_mag[-1]) - t0
    grid = np.arange(0.0, tmax, 1.0 / hz)
    a = _lowpass(_resample(t_acc - t0, acc, grid), hz, fc)
    m = _lowpass(_resample(t_mag - t0, mag, grid), hz, fc)
    U = a / np.linalg.norm(a, axis=1, keepdims=True)          # up, in sensor frame
    mh = m - (np.einsum('ij,ij->i', m, U))[:, None] * U       # horizontal field
    E = np.cross(mh, U)                                        # east
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    N = np.cross(U, E)                                         # north
    # rows are the world basis vectors expressed in sensor coordinates,
    # so this matrix maps sensor coordinates -> world coordinates
    # ENU is right-handed (E x N = U); NEU would not be
    R = np.stack([E, N, U], axis=1)
    return grid, R, a


def find_baseline_window(grid, tilt, gyro=None, search_s=60.0, thresh_deg=8.0,
                         min_s=2.0, max_s=12.0):
    """Standing baseline = the interval before the participant sits down.

    Participants did not all sit at the same moment, so the standing->seated
    transition is detected as the first sustained rise in torso tilt above
    `thresh_deg` relative to the opening of the recording. Returns
    (t_lo, t_hi, detected, quiet_gyro); `detected` is False when no transition is
    found, in which case a fixed opening window is used and should be treated as
    unverified.
    """
    # sit-down = the largest sustained step in torso tilt, not the first small one
    cands = np.arange(1.5, min(search_s, grid[-1] - 15.0), 0.5)
    best_t, best_step = np.nan, 0.0
    for t in cands:
        pre = (grid >= max(0.3, t - 10.0)) & (grid < t)
        post = (grid >= t) & (grid < t + 15.0)
        if pre.sum() < 10 or post.sum() < 10:
            continue
        s = abs(np.median(tilt[post]) - np.median(tilt[pre]))
        if s > best_step:
            best_step, best_t = s, t
    detected = best_step > thresh_deg
    t_hi = float(np.clip(best_t - 0.5, min_s + 0.3, max_s)) if detected else BASELINE_S
    t_lo = max(0.3, t_hi - max_s)

    q = np.nan
    if gyro is not None:
        gt, gv = gyro
        m = (gt >= t_lo) & (gt < t_hi)
        if m.sum() > 5:
            q = float(np.median(gv[m]))
    # a usable standing reference needs a long enough, genuinely still window
    ok = bool(detected and (t_hi - t_lo) >= 3.0 and np.isfinite(q) and q < 5.0)
    return t_lo, t_hi, ok, q


def native_imu(folder):
    """Head IMU as written by the eye tracker itself, on the recording's own clock."""
    t, a = [], []
    for line in open(os.path.join(folder, 'imudata.txt')):
        j = json.loads(line)
        d = j['data']
        if 'accelerometer' in d:
            t.append(j['timestamp'])
            a.append(d['accelerometer'])
    return np.array(t, float), np.array(a, float)


def native_sync_rising(folder):
    t = []
    for line in open(os.path.join(folder, 'eventdata.txt')):
        if '"syncport"' in line:
            j = json.loads(line)
            if j['data']['direction'] == 'out' and j['data']['value'] == 1:
                t.append(j['timestamp'])
    return np.array(t, float)


def native_gaze(folder, every=5):
    """Vertical gaze from the eye tracker's own file, subsampled; NaN when absent."""
    t, y = [], []
    with open(os.path.join(folder, 'gazedata.txt')) as fh:
        for i, line in enumerate(fh):
            if i % every:
                continue
            j = json.loads(line)
            g = j['data'].get('gaze2d')
            t.append(j['timestamp'])
            y.append(g[1] if g else np.nan)
    return np.array(t, float), np.array(y, float)


def _best_shift(grid, ref, cand_t, cand_v, lo=-60.0, hi=60.0, step=0.05):
    ref = ref - np.nanmean(ref)
    ref = np.nan_to_num(ref)
    best_r, best_L = -9.0, 0.0
    for L in np.arange(lo, hi, step):
        c = np.interp(grid + L, cand_t, cand_v)
        c = np.nan_to_num(c - np.nanmean(c))
        den = c.std() * ref.std()
        if den <= 0:
            continue
        r = float(np.dot(c, ref) / (len(grid) * den))
        if r > best_r:
            best_r, best_L = r, L
    return best_r, best_L


def clock_map(folder, xdf_path, S=None):
    """Map LSL time to the eye tracker's own recording clock.

    The sync port emits a 1 s pulse every 10 s, so matching pulse trains alone is
    ambiguous by whole multiples of 10 s.  The head IMU is recorded twice -- once
    by the eye tracker and once over LSL -- so cross-correlating those two copies
    of the same physical signal fixes which pulse is which; the pulse train then
    supplies millisecond precision.

    Returns (slope, intercept, resid_ms, coarse_offset_s, r_imu):
        native_time = slope * lsl_absolute_time + intercept
    """
    def _lsl(name):
        if S is not None and name in S:
            return S[name]
        try:
            s, _ = pyxdf.load_xdf(xdf_path, select_streams=[{'name': name}],
                                  dejitter_timestamps=False)
            return s[0]
        except ValueError:
            return None

    s = _lsl('Accelerometer')
    if s is not None:                       # head IMU, recorded by both systems
        nt, na = native_imu(folder)
        nv = np.linalg.norm(na, axis=1)
        lt = np.asarray(s['time_stamps'], float)
        lv = np.linalg.norm(np.asarray(s['time_series'], float), axis=1)
    else:                                   # no head sensor: use gaze, also recorded twice
        s = _lsl('Gaze2d')
        if s is None:
            raise ValueError('no stream common to LSL and the native recording')
        nt, nv = native_gaze(folder)
        lt = np.asarray(s['time_stamps'], float)
        lv = np.asarray(s['time_series'], float)[:, 1]

    grid = np.arange(0.0, min(nt[-1], lt[-1] - lt[0]) - 5.0, 0.05)
    best_r, best_L = _best_shift(grid, np.interp(grid, nt, nv), lt - lt[0], lv)
    start_native = -best_L                      # LSL t0 sits here on the native clock

    er = native_sync_rising(folder)
    sy = _lsl('SyncInOut')
    if sy is None:
        return 1.0, start_native - lt[0], np.nan, start_native, best_r, np.nan
    st = np.asarray(sy['time_stamps'], float)
    sv = np.asarray(sy['time_series'], float)
    lr = st[sv[:, 1] == 1]
    if len(lr) < 5 or len(er) < 5:
        return 1.0, start_native - lt[0], np.nan, start_native, best_r, np.nan

    # the first LSL pulse, predicted on the native clock, picks the pulse index
    pred = (lr[0] - lt[0]) + start_native
    k = int(np.argmin(np.abs(er - pred)))
    n = min(len(er) - k, len(lr))
    A = np.polyfit(lr[:n], er[k:k + n], 1)
    resid = er[k:k + n] - np.polyval(A, lr[:n])
    # the two anchors must agree, else the pulse index is off by a whole 10 s period
    disagree = float(np.polyval(A, lt[0]) - start_native)
    return (float(A[0]), float(A[1]), float(resid.std() * 1000), start_native,
            best_r, disagree)


def mean_rotation(R):
    """Orthonormalised average rotation (closest rotation to the arithmetic mean)."""
    U, _, Vt = np.linalg.svd(R.mean(axis=0))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M


def baseline_frame(grid, R, t_lo, t_hi):
    """Mean sensor->world rotation over the quiet standing window, re-orthonormalised."""
    b = (grid >= t_lo) & (grid < t_hi)
    if b.sum() < 10:
        b = grid < BASELINE_S
    U, _, Vt = np.linalg.svd(R[b].mean(axis=0))
    R0 = U @ Vt
    if np.linalg.det(R0) < 0:
        U[:, -1] *= -1
        R0 = U @ Vt
    return R0, b


def angles(grid, R, R0, Z=np.array([0.0, 0.0, 1.0]), F=None, seat_lo=BASELINE_S):
    """Baseline-relative pitch / roll / yaw in degrees.

    Rw = R @ R0.T is the rotation carrying the participant's baseline posture to
    the current one, expressed in world coordinates. It is decomposed about a
    body frame [forward, left, up]; `forward` is estimated as the horizontal
    direction in which the baseline-up axis leans during the seated period,
    i.e. the direction the participant inclines toward the table.
    """
    Rw = np.einsum('nij,kj->nik', R, R0)          # R @ R0.T

    v = np.einsum('nij,j->ni', Rw, Z)             # where the baseline-up axis now points
    seated = grid > seat_lo
    d = v[seated].mean(axis=0) if seated.sum() > 10 else v.mean(axis=0)
    dh = d - (d @ Z) * Z                          # horizontal component of the lean
    lean = float(np.linalg.norm(dh))
    if lean < 1e-3:                               # lean direction ill-determined
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(tmp @ Z) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        dh = tmp - (tmp @ Z) * Z
    if F is None:                                 # otherwise use the frame passed in
        F = dh / np.linalg.norm(dh)               # forward, horizontal
    L = np.cross(Z, F)                            # participant's left
    B = np.column_stack([F, L, Z])                # right-handed: x fwd, y left, z up

    M = np.einsum('ji,njk,kl->nil', B, Rw, B)     # B.T @ Rw @ B
    eul = Rotation.from_matrix(M).as_euler('zyx', degrees=True)
    yaw = -eul[:, 0]      # +psi rotates forward toward left, so rightward = -psi
    pitch = eul[:, 1]     # +theta tilts the forward axis downward = forward flexion
    roll = eul[:, 2]      # +phi tilts the left side up = lateral tilt to the right
    tilt = np.degrees(np.arccos(np.clip(v @ Z, -1, 1)))   # total tilt from baseline
    return dict(pitch=pitch, roll=roll, yaw=yaw, tilt=tilt, forward=F, lean=lean,
                Rw=Rw, B=B)


def forward_from_excursions(Rw, mask, Z=np.array([0.0, 0.0, 1.0])):
    """Sagittal plane from the geometry of tilt excursions, not from a standing lean.

    Over a meal the dominant trunk/head rotation is inclining toward the plate and
    back, so the principal axis of horizontal tilt variation is the sagittal axis.
    It is signed so that the largest excursions are forward (reaching to the plate),
    which makes the participant's left and right identifiable without a standing
    reference.
    """
    v = np.einsum('nij,j->ni', Rw[mask], Z)
    h = v - np.outer(v @ Z, Z)
    h = h[:, :2]
    h = h - h.mean(axis=0)
    if len(h) < 50 or not np.isfinite(h).all():
        return np.array([1.0, 0.0, 0.0]), np.nan
    C = np.cov(h.T)
    w, V = np.linalg.eigh(C)
    e = V[:, np.argmax(w)]
    p = h @ e
    if abs(np.percentile(p, 5)) > abs(np.percentile(p, 95)):
        e = -e                                    # point toward the larger excursions
    frac = float(np.max(w) / np.sum(w))           # how planar the motion is
    return np.array([e[0], e[1], 0.0]) / np.linalg.norm(e), frac


def decompose(M, B):
    """Euler decomposition of world-frame rotations M about the body frame B."""
    Mb = np.einsum('ji,njk,kl->nil', B, M, B)
    eul = Rotation.from_matrix(Mb).as_euler('zyx', degrees=True)
    return -eul[:, 0], eul[:, 1], eul[:, 2]      # yaw(+right), pitch(+flexion), roll(+right)


def tilt_from_gravity(grid, a, t_lo, t_hi):
    """Total tilt from the baseline posture using the accelerometer alone.

    Independent of the magnetometer, so it validates the reconstructed pitch/roll
    without sharing their heading assumption.
    """
    u = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = (grid >= t_lo) & (grid < t_hi)
    u0 = u[b].mean(axis=0)
    u0 /= np.linalg.norm(u0)
    return np.degrees(np.arccos(np.clip(u @ u0, -1, 1)))


def reconstruct(path):
    """Head and torso orientation in a single shared body frame.

    The forward direction is taken from the TORSO lean (sitting up to a table and
    inclining toward the plate is geometrically unambiguous) and then applied to
    both sensors, so head and torso angles are expressed in the same frame and
    head-relative-to-torso is meaningful.
    """
    names = ['Accelerometer', 'Magnetometer', 'Gyroscope',
             'ACC_X', 'ACC_Y', 'ACC_Z', 'MAG_X', 'MAG_Y', 'MAG_Z',
             'GYRO_X', 'GYRO_Y', 'GYRO_Z', 'Gaze2d']
    S = _stream_map(path, names)
    t0 = min(np.asarray(s['time_stamps'], float)[0] for s in S.values())
    out = {'lsl_t0': t0, 'streams': S}
    prep = {}

    gyro = None
    if 'GYRO_X' in S:
        tg, gc = _triaxial(S, 'GYRO_')
        gyro = (tg - t0, np.linalg.norm(gc, axis=1))
    elif 'Gyroscope' in S:
        gyro = (np.asarray(S['Gyroscope']['time_stamps'], float) - t0,
                np.linalg.norm(np.asarray(S['Gyroscope']['time_series'], float), axis=1))

    if all(k in S for k in ('Accelerometer', 'Magnetometer')):
        prep['head'] = ecompass(np.asarray(S['Accelerometer']['time_stamps'], float),
                                np.asarray(S['Accelerometer']['time_series'], float),
                                np.asarray(S['Magnetometer']['time_stamps'], float),
                                np.asarray(S['Magnetometer']['time_series'], float),
                                HEAD_HZ, t0)
    if all(k in S for k in ('ACC_X', 'MAG_X')):
        ta, ac = _triaxial(S, 'ACC_')
        tm, mc = _triaxial(S, 'MAG_')
        prep['torso'] = ecompass(ta, ac, tm, mc, TORSO_HZ, t0)

    # standing baseline, detected from torso tilt (falls back to head if no torso)
    src = 'torso' if 'torso' in prep else ('head' if 'head' in prep else None)
    if src is None:
        raise ValueError('no orientation-capable sensor in ' + path)
    g_, _, a_ = prep[src]
    b_lo, b_hi, b_det, b_q = find_baseline_window(
        g_, tilt_from_gravity(g_, a_, 0.3, 1.5), gyro)
    out['baseline_window'] = (b_lo, b_hi)
    out['baseline_detected'] = b_det
    out['baseline_gyro'] = b_q

    # meal window: everything after the participant has settled at the table
    settle = b_hi + 10.0
    out['meal_start_s'] = settle

    # PRIMARY reference = the participant's own average seated posture, which
    # exists for every recording; the standing reference does not.
    ref_seated, ref_standing = {}, {}
    for name, (grid, R, a) in prep.items():
        m = grid > settle
        if m.sum() < 100:
            m = grid > b_hi
        ref_seated[name] = (mean_rotation(R[m]), m)
        ref_standing[name] = baseline_frame(grid, R, b_lo, b_hi)[0]

    # sagittal plane from torso tilt excursions during the meal
    grid, R, _ = prep[src]
    m = ref_seated[src][1]
    Rw_src = np.einsum('nij,kj->nik', R, ref_seated[src][0])
    F, planar = forward_from_excursions(Rw_src, m)
    out['forward_from'] = src
    out['forward_planarity'] = planar

    keep = {}
    for name, (grid, R, a) in prep.items():
        R0m, m = ref_seated[name]
        A = angles(grid, R, R0m, F=F, seat_lo=settle)
        keep[name] = (grid, A, m)
        d = dict(t=grid, mask=m, pitch=A['pitch'], roll=A['roll'], yaw=A['yaw'],
                 tilt=A['tilt'], tilt_acc=tilt_from_gravity(grid, a, b_lo, b_hi))
        if b_det:   # standing-referenced posture, only where the baseline is usable
            As = angles(grid, R, ref_standing[name], F=F, seat_lo=settle)
            d.update(pitch_std=As['pitch'], roll_std=As['roll'], yaw_std=As['yaw'])
        out[name] = d

    # head relative to torso: the neck contribution, independent of trunk posture
    if 'head' in keep and 'torso' in keep:
        gh, Ah, _ = keep['head']
        gt, At, mt = keep['torso']
        idx = np.clip(np.searchsorted(gh, gt), 0, len(gh) - 1)
        Mrel = np.einsum('nij,nkj->nik', Ah['Rw'][idx], At['Rw'])   # Rw_head @ Rw_torso.T
        y, p, r = decompose(Mrel, Ah['B'])
        out['neck'] = dict(t=gt, mask=mt, pitch=p, roll=r, yaw=y)

    if 'Gaze2d' in S:
        x = np.asarray(S['Gaze2d']['time_series'], float)[:, 0]
        out['gaze_lsl'] = dict(t=np.asarray(S['Gaze2d']['time_stamps'], float) - t0, x=x)
    return out


def baseline_quality(path):
    """Is there really a quiet standing period at the start? Uses gyro magnitude."""
    S = _stream_map(path, ['Gyroscope'])
    t = np.asarray(S['Gyroscope']['time_stamps'], float)
    t = t - t[0]
    g = np.linalg.norm(np.asarray(S['Gyroscope']['time_series'], float), axis=1)
    b = (t >= BASELINE_SKIP_S) & (t < BASELINE_S)
    return dict(baseline_gyro_median=float(np.median(g[b])),
                rest_gyro_median=float(np.median(g[t > BASELINE_S])))


def estimate_lag(gaze_lsl_t, gaze_lsl_x, exp_t, exp_x, lo=-150.0, hi=60.0, step=0.05):
    """Lag between the LSL gaze stream and the internally-stored (exported) gaze.
    Returns (best_lag_s, peak_r, second_best_r) -- the last as a peak-uniqueness check."""
    ok = np.isfinite(exp_t) & np.isfinite(exp_x)
    exp_t, exp_x = exp_t[ok], exp_x[ok]
    okl = np.isfinite(gaze_lsl_t) & np.isfinite(gaze_lsl_x)
    gaze_lsl_t, gaze_lsl_x = gaze_lsl_t[okl], gaze_lsl_x[okl]
    if len(exp_t) < 100 or len(gaze_lsl_t) < 100:
        return np.nan, np.nan, np.nan
    grid = np.arange(exp_t.min(), exp_t.max(), 0.02)
    ref = np.interp(grid, exp_t, exp_x)
    ref = ref - ref.mean()
    lags = np.arange(lo, hi, step)
    rs = np.empty(len(lags))
    for i, L in enumerate(lags):
        cand = np.interp(grid + L, gaze_lsl_t, gaze_lsl_x)
        cand = cand - cand.mean()
        d = cand.std() * ref.std()
        rs[i] = np.dot(cand, ref) / (len(grid) * d) if d > 1e-12 else 0.0
    k = int(np.argmax(np.abs(rs)))
    far = np.abs(lags - lags[k]) > 1.0
    return float(lags[k]), float(rs[k]), float(np.abs(rs[far]).max() if far.any() else np.nan)
