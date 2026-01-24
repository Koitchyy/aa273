import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm

def in_ellipse(x, mu, cov, p=0.95):
    return (x - mu).T @ np.linalg.inv(cov) @ (x - mu) <= -2 * np.log(1 - p)

def samples(mu, cov):
    rng = np.random.default_rng()
    return rng.multivariate_normal(mu, cov, size=1000)

def plot_error_ellipse(mu, cov, p=0.95):
    R = np.sqrt(-2*np.log(1-p))

    # make circle
    theta = np.linspace(0, 2*np.pi, 100)   
    w = R * np.array([ np.cos(theta), np.sin(theta)]) # shape (2, 100)

    ellipse_pts = mu + (sqrtm(cov) @ w).T

    samples_data = samples(mu, cov)
    num_in = 0
    for sample in samples_data:
        if in_ellipse(sample, mu, cov, p):
            num_in += 1
            
    fig, ax = plt.subplots()
    ax.plot(ellipse_pts[:, 0], ellipse_pts[:, 1], label=f'{int(p*100)}% Ellipse', color='k')
    ax.scatter(samples_data[:, 0], samples_data[:, 1], label='Samples', color='b', s=5)
    ax.scatter(mu[0], mu[1], color='r', label='Mean ($\mu$)', marker='x', s=10)
    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.set_title(f'2D Error Ellipse (Proportion in ellipse: {num_in/1000})')
    ax.legend()
    plt.show()   

def main():
    # Error Ellipse 1
    mu_1 = [1, 2]
    cov_1 = [[3, 0], [0, 2]]
    plot_error_ellipse(mu_1, cov_1)

    # Error Ellipse 2
    mu_2 = [4, -3]
    cov_2 = [[1, 0.5], [0.5, 1]]
    plot_error_ellipse(mu_2, cov_2)

    # Error Ellipse 3
    mu_3 = [1, 2]
    cov_3 = [[9, 0], [0, 2]]
    plot_error_ellipse(mu_3, cov_3)


if __name__ == '__main__':
    main()