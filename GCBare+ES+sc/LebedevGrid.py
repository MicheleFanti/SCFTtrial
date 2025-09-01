import numpy as np
import matplotlib.pyplot as plt

def lebedev_grid(sh_degree):
    """
    Generate a Lebedev grid using qc-grid for a given spherical harmonic degree.
    Returns:
        u: (N_points, 3) Cartesian coordinates of the grid points
        w: (N_points,) corresponding weights
    """
    try:
        from grid.angular import AngularGrid
        grid = AngularGrid(degree=sh_degree)
        u = np.array(grid.points)  # Cartesian coordinates
        w = np.array(grid.weights)  # Quadrature weights
        return u, w
    except ImportError:
        print("Using fallback grid")
        # Fallback: spherical Fibonacci spiral
        N_ang = 150  # rough estimate of needed points
        i = np.arange(0, N_ang)
        phi = 2.0 * np.pi * i / ((1 + np.sqrt(5)) / 2.0)
        z = 1.0 - (2.0*i + 1.0)/N_ang
        r = np.sqrt(1.0 - z*z)
        u = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)
        w = np.ones(N_ang) * (4*np.pi / N_ang)
        return u, w

# Example usage and plotting
if __name__ == "__main__":
    sh_degree = 16
    u, w = lebedev_grid(sh_degree)
    print(u.shape)
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(u[:,0], u[:,1], u[:,2], c='r', s=50)
    
    # Sphere for reference
    u_sphere = np.linspace(0, 2*np.pi, 100)
    v_sphere = np.linspace(0, np.pi, 100)
    x_s = np.outer(np.cos(u_sphere), np.sin(v_sphere))
    y_s = np.outer(np.sin(u_sphere), np.sin(v_sphere))
    z_s = np.outer(np.ones_like(u_sphere), np.cos(v_sphere))
    ax.plot_surface(x_s, y_s, z_s, color='c', alpha=0.1)
    
    ax.set_box_aspect([1,1,1])
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    plt.show()
