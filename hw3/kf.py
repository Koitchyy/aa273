import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm

from drone_traj import Drone

class KalmanFilter(Drone):
    def __init__(self, A, B, C, Q, R):
        super().__init__(A, B, C, Q, R) 
        self.A = A
        self.B = B
        self.C = C
        self.Q = Q
        self.R = R

    def predict(self, mu_tm1_tm1, u_tm1, cov_tm1_tm1):
        A = self.A
        B = self.B
        Q_tilda = np.block([[np.zeros((2,2)), np.zeros((2,2))],
                            [np.zeros((2,2)), self.Q]])  # (4,4)
        mu_t_tm1 = A @ mu_tm1_tm1 + B @ u_tm1            # (4,1)
        cov_t_tm1 = A @ cov_tm1_tm1 @ A.T + Q_tilda      # (4,4)
        return mu_t_tm1, cov_t_tm1

    def update(self, mu_t_tm1, y_t, cov_t_tm1):
        C = self.C
        R = self.R
        K = cov_t_tm1 @ C.T @ np.linalg.inv(C @ cov_t_tm1 @ C.T + R)
        mu_t_t = mu_t_tm1 + K @ (y_t - C @ mu_t_tm1)
        cov_t_t = cov_t_tm1 - K @ C @ cov_t_tm1
        return mu_t_t, cov_t_t

    def est_traj(self,t_vec, mu_0, cov_0, x_true):
        N = len(t_vec)
        updates_mu  = np.zeros((N, 4))
        updates_cov = np.zeros((N, 4, 4))
        
        updates_mu[0] = mu_0
        updates_cov[0] = cov_0

        for i in range(1, N):
            # Predict
            mu_pred, cov_pred = self.predict(updates_mu[i-1], self.u(t_vec[i]), updates_cov[i-1])
            # get GPS measurement from ground truth position
            y_t = self.y_next(x_true[i]) 
            # Update
            updates_mu[i], updates_cov[i] = self.update(mu_pred, y_t, cov_pred)

        return updates_mu, updates_cov

    def error_ellipse(self, mu, cov, p=0.95):
        R = np.sqrt(-2*np.log(1-p))

        # make circle
        theta = np.linspace(0, 2*np.pi, 100)   
        w = R * np.array([ np.cos(theta), np.sin(theta)]) # shape (2, 100)

        ellipse_pts = mu + (sqrtm(cov) @ w).T

        return ellipse_pts
    
    def plot_kf_est_pos(self, true_traj, updates_mu, updates_cov):
        fig, ax = plt.subplots()
        ax.plot(true_traj[:,0], true_traj[:,1], label='True Trajectory', color='r')
        steps = len(updates_cov)
        for i in range(1, steps, 2):
            mu_pos = updates_mu[i, 0:2]
            cov_pos = updates_cov[i, 0:2, 0:2]
            ellipse_pts = self.error_ellipse(mu_pos, cov_pos, 0.95) # <- adjust confidence lvl here

            lbl = '95% Confidence (from velocity sensor)' if i == 1 else None
            ax.plot(ellipse_pts[:, 0], ellipse_pts[:, 1], 'k', alpha=0.5, label=lbl)
        ax.set_xlabel('x-position [m]')
        ax.set_ylabel('y-position [m]')
        ax.set_title(f'Drone Trajectory with KF 95% error ellipses of position')
        ax.legend()
        ax.set_aspect('equal')
        plt.show()   

    def plot_kf_est_vel(self, true_traj, updates_mu, updates_cov):
        fig, ax = plt.subplots()
        ax.plot(true_traj[:,0], true_traj[:,1], label='True Trajectory', color='r')
        dt_scale = 6.7
        steps = len(updates_cov)
        for i in range(1, steps, 5):
            pos_anchor = true_traj[i, 0:2]

            vel_est = updates_mu[i, 2:4]
            cov_vel = updates_cov[i, 2:4, 2:4]

            vec_tip = pos_anchor + (dt_scale * vel_est)
            vel_lbl = "Estimated velocity from velocity sensor" if i == 1 else None
            ax.quiver(pos_anchor[0], pos_anchor[1], 
                      vel_est[0] * dt_scale, vel_est[1] * dt_scale, 
                      angles='xy', scale_units='xy', scale=1,
                      label=vel_lbl, color='k', width=0.003)            
            ellipse_pts = self.error_ellipse(vec_tip, cov_vel, 0.95) # <- adjust confidence lvl here

            lbl = '95% Confidence' if i == 1 else None
            ax.plot(ellipse_pts[:, 0], ellipse_pts[:, 1], 'k', alpha=0.5, label=lbl)
        ax.set_xlabel('x-position [m]')
        ax.set_ylabel('y-position [m]')
        ax.set_title(f'Drone Trajectory with KF 95% error ellipses of position')
        ax.legend()
        ax.set_aspect('equal')
        plt.show()  

def main():
    # parameters
    delta_t = 1 #s
    A = np.block([
        [np.eye(2),       delta_t*np.eye(2)],
        [np.zeros((2,2)), np.eye(2)        ]
    ])
    B = np.block([
        [np.zeros((2,2))],
        [delta_t*np.eye(2)]
    ])
    C = np.block([np.zeros((2,2)), np.eye(2)])
    Q = np.eye(2)
    R = 9 * np.eye(2)

    # initial conditions
    p0 = np.array([1000, 0]) # m
    v0 = np.array([0, 50])   # m/s

    mu0 = np.array([1000, 0, 0, 50]) # m/s
    cov0 = np.block([[np.eye(2), np.zeros((2,2))],
                    [np.zeros((2,2)), np.eye(2)]])   
    delta_t = 1              # s
    t_end   = 60             # s
    t_vec = np.arange(0, t_end, delta_t)

    # Run Kalman Filter class
    drone_kf = KalmanFilter(A, B, C, Q, R)
    traj, gps = drone_kf.traj_gps(t_vec, p0, v0)
    updates_mu, updates_cov = drone_kf.est_traj(t_vec, mu0, cov0, traj)
    # drone_kf.plot_kf_est_pos(traj, updates_mu, updates_cov) # <- toggle for position
    drone_kf.plot_kf_est_vel(traj, updates_mu, updates_cov)   # <- toggle for velocity


if __name__ == "__main__":
    main()


