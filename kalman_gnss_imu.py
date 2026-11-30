"""GNSS and gyroscope fusion on smartphone data with a linear Kalman filter and an EKF."""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymap3d as pm

DATA_DIR = "data"
DRIVE_A = os.path.join(DATA_DIR, "Drive A")
DRIVE_B = os.path.join(DATA_DIR, "Drive B")
FIG_DIR = "figures"

GATE = 13.8
MAX_SKIPS = 3
SIGMA_B = 1e-4
OUTAGE_LEN = 20
OUTAGE_EVERY = 50


def load_drive(folder):
    gnss = pd.read_csv(os.path.join(folder, "device_gnss.csv"))
    truth = pd.read_csv(glob.glob(os.path.join(folder, "ground_truth*.csv"))[0])
    imu = pd.read_csv(os.path.join(folder, "device_imu.csv"))

    wls = ["WlsPositionXEcefMeters", "WlsPositionYEcefMeters", "WlsPositionZEcefMeters"]
    base = gnss.groupby("utcTimeMillis")[wls].first().reset_index().dropna()
    truth = truth.dropna(subset=["UnixTimeMillis", "LatitudeDegrees"])
    base["utcTimeMillis"] = base["utcTimeMillis"].astype("int64")
    truth["UnixTimeMillis"] = truth["UnixTimeMillis"].astype("int64")
    df = pd.merge_asof(base.sort_values("utcTimeMillis"), truth.sort_values("UnixTimeMillis"),
                       left_on="utcTimeMillis", right_on="UnixTimeMillis",
                       direction="nearest", tolerance=500)
    df = df.dropna(subset=["LatitudeDegrees"]).reset_index(drop=True)

    lat0, lon0, h0 = df.loc[0, ["LatitudeDegrees", "LongitudeDegrees", "AltitudeMeters"]]
    bE, bN, _ = pm.ecef2enu(df[wls[0]], df[wls[1]], df[wls[2]], lat0, lon0, h0)
    tE, tN, _ = pm.geodetic2enu(df["LatitudeDegrees"], df["LongitudeDegrees"],
                                df["AltitudeMeters"], lat0, lon0, h0)
    t_ms = df["utcTimeMillis"].values

    acc = imu[imu["MessageType"] == "UncalAccel"][["MeasurementX", "MeasurementY", "MeasurementZ"]].values
    up = acc.mean(axis=0) / np.linalg.norm(acc.mean(axis=0))
    gyr = imu[imu["MessageType"] == "UncalGyro"]
    w_up = gyr[["MeasurementX", "MeasurementY", "MeasurementZ"]].values @ up

    return dict(t=(t_ms - t_ms[0]) / 1000.0, t_ms=t_ms,
                z=np.column_stack([bE, bN]), truth=np.column_stack([tE, tN]),
                truth_heading=np.radians(df["BearingDegrees"].values),
                truth_speed=df["SpeedMps"].values,
                w_up=w_up, t_gyro=gyr["utcTimeMillis"].values)


def gyro_per_interval(d):
    rate = np.zeros(len(d["t_ms"]))
    for k in range(1, len(d["t_ms"])):
        m = (d["t_gyro"] > d["t_ms"][k - 1]) & (d["t_gyro"] <= d["t_ms"][k])
        rate[k] = d["w_up"][m].mean() if m.any() else 0.0
    return rate


def estimate_R(z, truth):
    err = z - truth
    return np.diag(err.var(axis=0)), err.mean(axis=0)


def make_H(n_states):
    H = np.zeros((2, n_states))
    H[0, 0] = 1
    H[1, 1] = 1
    return H


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def gnss_update(x, P, zk, R, H, skips):
    y = zk - H @ x
    S = H @ P @ H.T + R
    nis = y @ np.linalg.solve(S, y)
    if nis < GATE or skips >= MAX_SKIPS:
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        I_KH = np.eye(len(x)) - K @ H
        P = I_KH @ P @ I_KH.T + K @ R @ K.T
        skips = 0
    else:
        skips += 1
    return x, P, skips, nis


def linear_kf(d, R, sigma_a, use_gnss):
    t, z = d["t"], d["z"]
    n = len(z)
    H = make_H(4)
    x = np.array([z[0, 0], z[0, 1], 0.0, 0.0])
    P = np.diag([R[0, 0], R[1, 1], 100.0, 100.0])
    xp, Pp, xf, Pf, Fs = (np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4)),
                          np.zeros((n, 4, 4)), np.zeros((n, 4, 4)))
    nis_all, skips = np.full(n, np.nan), 0
    for k in range(n):
        dt = t[k] - t[k - 1] if k > 0 else 0.0
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = sigma_a**2 * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = q
        Q[np.ix_([1, 3], [1, 3])] = q
        x, P = F @ x, F @ P @ F.T + Q
        xp[k], Pp[k], Fs[k] = x, P, F
        if use_gnss[k]:
            x, P, skips, nis_all[k] = gnss_update(x, P, z[k], R, H, skips)
        xf[k], Pf[k] = x, P
    return xf, Pf, xp, Pp, Fs, nis_all


def ekf(d, rate, R, sigma_a, sigma_g, sigma_b, use_gnss, k0):
    t, z = d["t"], d["z"]
    n = len(z)
    H = make_H(5)
    dE, dN = z[k0 + 5] - z[k0]
    v0 = np.hypot(dE, dN) / (t[k0 + 5] - t[k0])
    psi0 = np.arctan2(dE, dN)
    b0 = rate[1:k0].mean() if k0 > 1 else 0.0
    x = np.array([z[k0, 0], z[k0, 1], v0, psi0, b0])
    P = np.diag([R[0, 0], R[1, 1], 4.0, 1.0, 0.01**2])
    xp, Pp, xf, Pf, Fs = (np.zeros((n, 5)), np.zeros((n, 5, 5)), np.zeros((n, 5)),
                          np.zeros((n, 5, 5)), np.zeros((n, 5, 5)))
    xf[:k0, :2] = z[:k0]
    nis_all, skips = np.full(n, np.nan), 0
    for k in range(k0, n):
        dt = t[k] - t[k - 1] if k > k0 else 0.0
        E, N, v, psi, b = x
        w = rate[k] - b
        x = np.array([E + v * np.sin(psi) * dt,
                      N + v * np.cos(psi) * dt,
                      v,
                      psi - w * dt,
                      b])
        F = np.array([[1, 0, np.sin(psi) * dt,  v * np.cos(psi) * dt, 0],
                      [0, 1, np.cos(psi) * dt, -v * np.sin(psi) * dt, 0],
                      [0, 0, 1, 0, 0],
                      [0, 0, 0, 1, dt],
                      [0, 0, 0, 0, 1]], float)
        Q = np.diag([(0.5 * sigma_a * dt**2)**2, (0.5 * sigma_a * dt**2)**2,
                     (sigma_a * dt)**2, (sigma_g * dt)**2, sigma_b**2 * dt])
        P = F @ P @ F.T + Q
        xp[k], Pp[k], Fs[k] = x, P, F
        if use_gnss[k]:
            x, P, skips, nis_all[k] = gnss_update(x, P, z[k], R, H, skips)
        x[3] = wrap(x[3])
        xf[k], Pf[k] = x, P
    return xf, Pf, xp, Pp, Fs, nis_all


def rts(xf, Pf, xp, Pp, Fs, k0=0, heading_idx=None):
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(len(xf) - 2, k0 - 1, -1):
        C = Pf[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        diff = xs[k + 1] - xp[k + 1]
        if heading_idx is not None:
            diff[heading_idx] = wrap(diff[heading_idx])
        xs[k] = xf[k] + C @ diff
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return xs


def rmse(est, truth, idx):
    return np.sqrt(np.mean(np.sum((est[idx, :2] - truth[idx]) ** 2, axis=1)))


def heading_rmse_deg(heading, d, idx):
    m = idx[d["truth_speed"][idx] > 5]
    e = wrap(heading[m] - d["truth_heading"][m])
    return np.degrees(np.sqrt(np.mean(e**2)))


def along_cross(est, d, idx):
    u = np.column_stack([np.sin(d["truth_heading"][idx]), np.cos(d["truth_heading"][idx])])
    e = est[idx, :2] - d["truth"][idx]
    along = np.sum(e * u, axis=1)
    cross = e[:, 0] * u[:, 1] - e[:, 1] * u[:, 0]
    return np.sqrt(np.mean(along**2)), np.sqrt(np.mean(cross**2))


def first_moving_step(z, window=5, min_dist=15.0):
    moved = np.linalg.norm(z[window:] - z[:-window], axis=1)
    return int(np.argmax(moved > min_dist))


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    A = load_drive(DRIVE_A)
    rateA = gyro_per_interval(A)
    R, biasA = estimate_R(A["z"], A["truth"])
    print("Drive A GNSS bias E,N (m):", biasA.round(2), "  R (m^2):", np.diag(R).round(2))
    allA = np.ones(len(A["z"]), bool)
    k0A = first_moving_step(A["z"])
    idxA = np.arange(k0A, len(A["z"]))

    best_lin = min((rmse(linear_kf(A, R, sa, allA)[0], A["truth"], idxA), sa)
                   for sa in [0.5, 1, 2, 3, 5])
    sa_lin = best_lin[1]
    print(f"Linear KF  : best sigma_a={sa_lin}  (Drive A RMSE {best_lin[0]:.2f} m)")

    grid = [(rmse(ekf(A, rateA, R, sa, sg, SIGMA_B, allA, k0A)[0], A["truth"], idxA), sa, sg)
            for sa in [0.5, 1, 2, 3] for sg in [0.005, 0.01, 0.02, 0.05]]
    best = min(grid)
    sa_ekf, sg_ekf = best[1], best[2]
    print(f"EKF        : best sigma_a={sa_ekf}, sigma_g={sg_ekf}  (Drive A RMSE {best[0]:.2f} m)")

    B = load_drive(DRIVE_B)
    rateB = gyro_per_interval(B)
    allB = np.ones(len(B["z"]), bool)
    k0B = first_moving_step(B["z"])
    idxB = np.arange(k0B, len(B["z"]))

    lin = linear_kf(B, R, sa_lin, allB)
    lin_s = rts(*lin[:5])
    ek = ekf(B, rateB, R, sa_ekf, sg_ekf, SIGMA_B, allB, k0B)
    ek_s = rts(*ek[:5], k0=k0B, heading_idx=3)

    print("\nDrive B (test) position RMSE:")
    print(f"  Phone baseline      : {rmse(B['z'], B['truth'], idxB):.2f} m")
    print(f"  Linear KF           : {rmse(lin[0], B['truth'], idxB):.2f} m")
    print(f"  Linear KF + RTS     : {rmse(lin_s, B['truth'], idxB):.2f} m")
    print(f"  EKF (GNSS + gyro)   : {rmse(ek[0], B['truth'], idxB):.2f} m")
    print(f"  EKF + RTS           : {rmse(ek_s, B['truth'], idxB):.2f} m")
    print(f"  EKF heading error   : {heading_rmse_deg(ek[0][:, 3], B, idxB):.2f} deg (speed > 5 m/s)")
    print(f"  EKF mean NIS        : {np.nanmean(ek[5][k0B:]):.2f}")

    results = []
    for s in range(k0B + OUTAGE_EVERY, len(B["z"]) - OUTAGE_LEN - 10, OUTAGE_EVERY):
        flags = allB.copy()
        flags[s:s + OUTAGE_LEN] = False
        idx_o = np.arange(s, s + OUTAGE_LEN)
        lin_o = linear_kf(B, R, sa_lin, flags)[0]
        ek_o = ekf(B, rateB, R, sa_ekf, sg_ekf, SIGMA_B, flags, k0B)[0]
        results.append([rmse(lin_o, B["truth"], idx_o), rmse(ek_o, B["truth"], idx_o),
                        *along_cross(lin_o, B, idx_o), *along_cross(ek_o, B, idx_o)])
    o = np.array(results)
    print(f"\nGNSS outage test: {len(o)} outages of {OUTAGE_LEN} s on Drive B (mean RMSE during outage)")
    print(f"  Total       : Linear KF {o[:, 0].mean():.1f} m   EKF {o[:, 1].mean():.1f} m")
    print(f"  Along-track : Linear KF {o[:, 2].mean():.1f} m   EKF {o[:, 4].mean():.1f} m")
    print(f"  Cross-track : Linear KF {o[:, 3].mean():.1f} m   EKF {o[:, 5].mean():.1f} m")
    print(f"  EKF better in {100 * (o[:, 1] < o[:, 0]).mean():.0f}% of outages")

    plt.figure(figsize=(10, 4))
    plt.plot(B["t"][idxB], np.linalg.norm(B["z"][idxB] - B["truth"][idxB], axis=1),
             color="lightgray", label="Phone")
    plt.plot(B["t"][idxB], np.linalg.norm(lin[0][idxB, :2] - B["truth"][idxB], axis=1),
             "b-", lw=0.8, label="Linear KF")
    plt.plot(B["t"][idxB], np.linalg.norm(ek[0][idxB, :2] - B["truth"][idxB], axis=1),
             "r-", lw=0.8, label="EKF (GNSS + gyro)")
    plt.xlabel("Time (s)")
    plt.ylabel("Horizontal error (m)")
    plt.legend()
    plt.title("Drive B: error over time")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "error_over_time.png"), dpi=150)
    plt.show()

    labels = ["Along-track", "Cross-track"]
    pos = np.arange(len(labels))
    plt.figure(figsize=(6, 4))
    plt.bar(pos - 0.2, [o[:, 2].mean(), o[:, 3].mean()], 0.4, color="tab:blue", label="Linear KF")
    plt.bar(pos + 0.2, [o[:, 4].mean(), o[:, 5].mean()], 0.4, color="tab:red", label="EKF")
    plt.xticks(pos, labels)
    plt.ylabel("Mean RMSE during outage (m)")
    plt.legend()
    plt.title(f"Drive B: {len(o)} GNSS outages of {OUTAGE_LEN} s")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "outage.png"), dpi=150)
    plt.show()

    plt.figure(figsize=(10, 3.5))
    plt.plot(B["t"][idxB], np.degrees(B["truth_heading"][idxB]) % 360, "g.", ms=2, label="Truth")
    plt.plot(B["t"][idxB], np.degrees(ek[0][idxB, 3]) % 360, "r.", ms=2, label="EKF")
    plt.xlabel("Time (s)")
    plt.ylabel("Heading (deg)")
    plt.legend()
    plt.title("Drive B: heading")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "heading.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
