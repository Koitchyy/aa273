import numpy as np
import matplotlib.pyplot as plt

class Drone:
    def __init__(self, A, B, C, Q, R):
        self.A = A
        self.B = B
        self.C = C
        self.Q = Q
        self.R = R
        self.rng = np.random.default_rng()

    def u(self, t):
        return -2.5 * np.array([np.cos(0.05*t), np.sin(0.05*t)])

    def x_next(self, t, x_t):
        w = self.rng.multivariate_normal(np.zeros(2), self.Q) # (2, 1)
        process_noise = np.concatenate([np.zeros(2), w]) # (4, 1)
        return self.A @ x_t  + self.B @ self.u(t) + process_noise

    def y_next(self, x_t):
        v = self.rng.multivariate_normal(np.zeros(2), self.R) # (2, 1)
        return self.C @ x_t + v

    def traj_gps(self, t_vec, p0, v0):
        traj = np.zeros((len(t_vec), 4)) # (N, 4)
        gps = np.zeros((len(t_vec), 2))  # (N, 2)

        traj[0,:] = np.concatenate((p0, v0))
        gps[0,:]  = self.y_next(np.concatenate((p0, [0, 0])))

        for i in range(len(t_vec)):
            if i == 0:
                continue
            x_next = self.x_next(t_vec[i-1], traj[i-1,:])
            traj[i,:] = x_next

            y_next = self.y_next(traj[i-1,:])
            gps[i,:] = y_next
        return traj, gps

    def plot_traj(self, traj, gps):
        fig, ax = plt.subplots()
        ax.plot(traj[:,0], traj[:,1], label='Trajectory', color='k')
        ax.scatter(gps[:,0], gps[:,1], label='GPS Measurements', color='b')
        ax.set_xlabel('x-position [m]')
        ax.set_ylabel('y-position [m]')
        ax.set_title(f'Trajectory of drone with GPS Measurements (noise added)')
        ax.legend()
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
    C = np.block([np.eye(2), np.zeros((2,2))])
    Q = np.eye(2)
    R = 9 * np.eye(2)

    # initial conditions
    p0 = np.array([1000, 0]) # m
    v0 = np.array([0, 50])   # m/s
    delta_t = 1              # s
    t_end   = 60             # 
    t_vec = np.arange(0, t_end, delta_t)

    # Run drone class
    drone = Drone(A, B, C, Q, R)
    traj, gps = drone.traj_gps(t_vec, p0, v0)

    drone.plot_traj(traj, gps)

if __name__ == "__main__":
    main()
