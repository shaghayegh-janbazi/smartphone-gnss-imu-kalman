# Smartphone GNSS and Gyroscope Fusion with Kalman Filters

Linear Kalman filter and extended Kalman filter (EKF) for estimating the position and heading of a car from smartphone sensors. The linear filter uses GNSS positions only. The EKF adds the phone's gyroscope to track turns and estimate the gyroscope bias. Both filters include an RTS smoother. Parameters are tuned on one drive and evaluated on a second, independent drive.

## Data

Two training drives from the [Google Smartphone Decimeter Challenge 2023-2024](https://www.kaggle.com/competitions/smartphone-decimeter-2023/data) are used. The data is not included in this repository because of its license (CC BY-NC-SA 3.0 IGO).

| Drive | Purpose | Length |
|---|---|---|
| A: `2020-06-25-00-34-us-ca-mtv-sb-101` | tuning | 22 min |
| B: `2020-08-04-00-19-us-ca-sb-mtv-101` | testing | 28 min |

Files used for each drive:

- `device_gnss.csv`: phone position (WLS), used as the measurement
- `device_imu.csv`: gyroscope, used as the EKF input; the accelerometer is used only to find the phone's vertical axis
- `ground_truth.csv`: reference position and bearing from a NovAtel SPAN receiver, used only for tuning (Drive A) and evaluation (Drive B)

All positions are converted to local east/north coordinates (m).

## Method

### Linear Kalman filter (GNSS only)

State: $\mathbf{x} = [E,\ N,\ v_E,\ v_N]^\top$, with a constant-velocity model:

$$
\mathbf{x}_k = F\,\mathbf{x}_{k-1}, \qquad
F = \begin{bmatrix} 1 & 0 & \Delta t & 0\\ 0 & 1 & 0 & \Delta t\\ 0 & 0 & 1 & 0\\ 0 & 0 & 0 & 1 \end{bmatrix}
$$

### Extended Kalman filter (GNSS + gyroscope)

State: $\mathbf{x} = [E,\ N,\ v,\ \psi,\ b]^\top$, where $v$ is speed, $\psi$ is heading (clockwise from north) and $b$ is the gyroscope bias. The input $\omega$ is the gyroscope turn rate around the vertical axis.

$$
\mathbf{x}_k = f(\mathbf{x}_{k-1},\omega_k) =
\begin{bmatrix}
E + v\sin\psi\,\Delta t\\
N + v\cos\psi\,\Delta t\\
v\\
\psi - (\omega_k - b)\,\Delta t\\
b
\end{bmatrix}
$$

$$
F_k = \frac{\partial f}{\partial \mathbf{x}} =
\begin{bmatrix}
1 & 0 & \sin\psi\,\Delta t & v\cos\psi\,\Delta t & 0\\
0 & 1 & \cos\psi\,\Delta t & -v\sin\psi\,\Delta t & 0\\
0 & 0 & 1 & 0 & 0\\
0 & 0 & 0 & 1 & \Delta t\\
0 & 0 & 0 & 0 & 1
\end{bmatrix}
$$

### Prediction and update

$$
P_k^- = F_k P_{k-1} F_k^\top + Q
$$

$$
\mathbf{y}_k = \mathbf{z}_k - H\mathbf{x}_k^-, \qquad
S_k = H P_k^- H^\top + R, \qquad
K_k = P_k^- H^\top S_k^{-1}
$$

$$
\mathbf{x}_k = \mathbf{x}_k^- + K_k\mathbf{y}_k, \qquad
P_k = (I - K_kH)\,P_k^-\,(I - K_kH)^\top + K_kRK_k^\top
$$

$H$ selects the east and north positions. A GNSS reading is rejected when $\mathbf{y}_k^\top S_k^{-1}\mathbf{y}_k > 13.8$ (99.9% for 2 degrees of freedom), with at most three rejections in a row. After filtering, an RTS smoother runs backward over the drive.

### Tuning on Drive A

- **R** is computed from the GNSS errors $\mathbf{e} = \mathbf{z} - \mathbf{z}_{\text{true}}$: mean error (bias) of 0.50 m east and 1.21 m north, and $R = \mathrm{diag}(2.32,\ 1.47)\ \text{m}^2$ from the error variances.
- **Q** is selected by grid search on position RMSE: $\sigma_a = 2\ \text{m/s}^2$ for both filters, and $\sigma_g = 0.005$ rad/s and $\sigma_b = 10^{-4}$ rad/s for the EKF.

The same values are applied to Drive B without change.

## Results on Drive B

| Method | Position RMSE |
|---|---|
| Phone (WLS) | 2.71 m |
| Linear KF | 2.71 m |
| Linear KF + RTS | 2.56 m |
| EKF | 2.64 m |
| EKF + RTS | 2.53 m |

<img width="841" height="393" alt="error_over_time" src="https://github.com/user-attachments/assets/00ae8ec0-34e2-4e71-84c6-6a886e0f2508" />


*Horizontal position error on Drive B for the phone, the linear KF and the EKF.*

EKF heading RMSE: 1.6° (speed > 5 m/s).

<img width="850" height="355" alt="heading" src="https://github.com/user-attachments/assets/91267897-eb1a-4515-b574-4137e31b97c7" />


*EKF heading compared with the reference bearing. Jumps between 0° and 360° are the same direction.*

GNSS outage test: GNSS is removed for 20 s at 31 points along Drive B, and the error is measured during each gap.

| Mean RMSE during outage | Linear KF | EKF |
|---|---|---|
| Total | 42.2 m | 27.4 m |
| Along the road | 31.2 m | 25.9 m |
| Sideways | 21.5 m | 6.8 m |

The EKF has a lower error in 84% of the outages.

<img width="561" height="547" alt="outage" src="https://github.com/user-attachments/assets/ba28a774-9c02-4072-9f36-14942dd431d9" />


*Mean along-track and cross-track error over 31 GNSS outages of 20 s.*

## Findings

- With GNSS available, the improvement over the phone position is small. Most of the remaining error is a constant bias of about 1–2 m, which a Kalman filter cannot remove.
- The gyroscope keeps the heading accurate and reduces sideways drift during GNSS outages by about 3×.
- Along-track error remains large during outages, since the gyroscope measures turning but not acceleration or braking. Adding the accelerometer is the next step.
- The mean NIS on Drive B is 0.58, below the expected value of 2. The filter is slightly conservative, and Q and R can be tuned further.

## How to run

```
pip install -r requirements.txt
python kalman_gnss_imu.py
```

Download the three files for each drive from Kaggle and place them as follows:

```
data/
  Drive A/  device_gnss.csv  device_imu.csv  ground_truth.csv
  Drive B/  device_gnss.csv  device_imu.csv  ground_truth.csv
```

The script prints the results and saves the plots to `figures/`.
