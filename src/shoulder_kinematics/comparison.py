"""Plot expected and estimated arm elevation for a synthetic arm raise."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from shoulder_kinematics.kinematics import calculate_elevation
from shoulder_kinematics.rotations import relative_rotation
from shoulder_kinematics.sensor_fusion import estimate_sensor_rotations


def simulate_arm_raise():
    """Return time, expected elevation, and estimated elevation in degrees."""
    timestamps = np.linspace(0.0, 5.0, 1001)
    progress = timestamps / timestamps[-1]
    expected = 180.0 * progress**2 * (3.0 - 2.0 * progress)
    torso = np.eye(3)
    # Forward elevation is a negative rotation about the torso's +Y axis.
    truth = Rotation.from_euler("y", -expected[:, None], degrees=True)
    gyro = np.zeros((timestamps.size, 3))
    gyro[1:, 1] = np.diff(np.deg2rad(-expected)) / np.diff(timestamps)
    acceleration = truth.inv().apply([0.0, 0.0, 9.81])
    arm = estimate_sensor_rotations(timestamps, gyro, acceleration, torso)
    estimated = np.array([
        calculate_elevation(relative_rotation(torso, pose)) for pose in arm
    ])
    return timestamps, expected, estimated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Save the plot to this image path.")
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    timestamps, expected, estimated = simulate_arm_raise()
    max_difference = np.max(np.abs(estimated - expected))

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.23, top=0.79)
    fig.suptitle("Synthetic arm elevation", x=0.12, y=0.96, ha="left",
                 fontsize=23, fontweight="bold")
    fig.text(0.12, 0.85, "Five-second arm raise from neutral to overhead with torso fixed",
             fontsize=12, color="#44546a")

    ax.plot(timestamps, estimated, color="#1266a0", lw=3, label="Model estimate")
    ax.plot(timestamps, expected, color="#142a3e", lw=1.2, linestyle="--",
            label="Expected elevation")
    ax.set(xlabel="Time (s)", ylabel="Arm elevation relative to torso (°)",
           xlim=(timestamps[0], timestamps[-1]), ylim=(-4, 184),
           yticks=[0, 45, 90, 135, 180])
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", color="#dbe3ea")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.text(0.12, 0.09, "Simulated accelerometer and gyro data processed through Mahony and the shoulder model.",
             fontsize=9, color="#44546a")
    fig.text(0.12, 0.045, f"Maximum difference in this simulation: {max_difference:.2f}°.",
             fontsize=10, color="#44546a", fontweight="bold")
    if args.save:
        fig.savefig(args.save, dpi=300)
    else:
        plt.show()


if __name__ == "__main__":
    main()
