import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

# Simulation units
width = 1.0
acceleration = 1.0
true_viscosity = 1.0
x = np.linspace(-width / 2, width / 2, 201)
dx = x[1] - x[0]


def solve_profile(viscosity, tau_mr, slip_length=0.0):
    """Solve -nu*u'' + u/tau_mr = a with the same slip length at both walls."""
    diffusion = viscosity / dx**2
    size = x.size
    matrix = diags(
        [
            np.full(size - 1, -diffusion),
            np.full(size, 2 * diffusion + 1 / tau_mr),
            np.full(size - 1, -diffusion),
        ],
        offsets=[-1, 0, 1],
        format="lil",
    )
    rhs = np.full(size, acceleration)

    # At each wall, u = slip_length * derivative pointing into the strip.
    # A second-order one-sided derivative uses the wall and two interior points.
    # Setting slip_length = 0 reduces both rows to u = 0.
    slip_factor = slip_length / (2 * dx)
    wall_row = [1 + 3 * slip_factor, -4 * slip_factor, slip_factor]
    matrix[0, :3] = wall_row
    matrix[-1, -3:] = wall_row[::-1]
    rhs[[0, -1]] = 0.0

    return spsolve(matrix.tocsr(), rhs)


# Part 1: Compare the shapes and magnitudes of three no-slip profiles.
fig, (ax_shape, ax_speed) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

for tau_mr in (100.0, 0.1, 0.001):
    u = solve_profile(true_viscosity, tau_mr)
    label = rf"$\tau_{{\rm mr}} = {tau_mr:g}$"
    ax_shape.plot(x / width, u / u.max(), label=label)
    ax_speed.plot(x / width, u, label=label)

    # Integrate the unnormalized profile. At fixed carrier density,
    # this is proportional to the magnitude of the total current.
    integrated_speed = np.sum((u[:-1] + u[1:]) * dx / 2)
    print(f"tau_mr = {tau_mr:g}   Integral of u dx = {integrated_speed:.6g}")

ax_shape.set(title="Compare profile shapes", xlabel="$x/W$", ylabel="$u/u_{\\max}$")
ax_speed.set(title="Compare drift speeds", xlabel="$x/W$", ylabel="$u$")
ax_shape.legend()
ax_speed.legend()

# Part 2: Generate partial-slip data and fit it with a no-slip model.
fit_tau_mr = 0.1
true_slip_length = 0.1 * width
synthetic = solve_profile(true_viscosity, fit_tau_mr, true_slip_length)

# Sample every tenth grid point and omit the walls. This tests what you
# can infer from measurements inside the strip.
sample = slice(10, -1, 10)


def residual(log_viscosity):
    # Fitting log(nu) keeps the trial viscosity positive.
    viscosity = np.exp(log_viscosity[0])
    model = solve_profile(viscosity, fit_tau_mr)
    return (model[sample] - synthetic[sample]) / synthetic.max()


fit = least_squares(residual, x0=[np.log(true_viscosity)])
if not fit.success:
    raise RuntimeError(f"Viscosity fit failed: {fit.message}")

fitted_viscosity = np.exp(fit.x[0])
fitted_profile = solve_profile(fitted_viscosity, fit_tau_mr)
bias = 100 * (fitted_viscosity / true_viscosity - 1)

print(f"\nTrue viscosity:    {true_viscosity:.4f}")
print(f"Fitted viscosity:  {fitted_viscosity:.4f}")
print(f"Percentage bias:   {bias:+.1f}%")

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.plot(x / width, synthetic, label="Partial-slip profile")
ax.scatter(
    x[sample] / width,
    synthetic[sample],
    s=20,
    color="black",
    zorder=3,
    label="Synthetic measurements",
)
ax.plot(
    x / width,
    fitted_profile,
    "--",
    label=f"No-slip fit ($\\nu = {fitted_viscosity:.3f}$)",
)
ax.set(title="Inferring viscosity with a no-slip model", xlabel="$x/W$", ylabel="$u$")
ax.legend()

plt.show()