# -*- coding: utf-8 -*-
"""
一个用于生成模拟人类鼠标移动轨迹的模块。

该脚本的核心功能是 `generate_human_like_path` 函数，它使用三次贝塞尔曲线
和柏林噪声来创建一条从起点到终点的、自然的、带有随机性的路径。

当作为主程序直接运行时，此脚本会根据一个固定的画布尺寸（2560x1440），
模拟一次从屏幕中心到随机目标点的鼠标移动，并进行可视化展示。
"""

import numpy as np
from perlin_noise import PerlinNoise
import matplotlib.pyplot as plt
from typing import Tuple

# 为 NumPy 数组定义类型别名，使类型注释更清晰、易读
# np.ndarray 的第一个类型参数代表形状，第二个代表数据类型
Point = np.ndarray  # 代表一个二维坐标点, 形状: (2,), 例如 np.array([x, y])
Path = (
    np.ndarray
)  # 代表一条路径, 形状: (n, 2), 例如 np.array([[x1, y1], [x2, y2], ...])


def generate_human_like_path(
    start_point: Tuple[float, float],
    end_point: Tuple[float, float],
    jitter: float,
    randomness: float,
    num_points: int = 100,
) -> Tuple[Path, Path, Point, Point]:
    """生成一条模拟人类鼠标移动的轨迹。

    该函数通过计算一条以“中点偏移”和“终点减速”为原则的贝塞尔曲线作为
    基础路径，然后为其叠加柏林噪声，以模拟人类手臂的自然抖动。

    Args:
        start_point (Tuple[float, float]): 轨迹的起始点坐标 (x, y)。
        end_point (Tuple[float, float]): 轨迹的终点坐标 (x, y)。
        jitter (float): 抖动幅度。控制最终轨迹的微小、高频抖动强度。
                        数值越大，“手抖”得越厉害。
        randomness (float): 随机性。控制基础贝塞尔曲线的整体弧度和不可预测性。
                           数值越大，轨迹曲线越弯曲、越随机。
        num_points (int, optional): 最终路径由多少个离散点组成。默认为 100。

    Returns:
        Tuple[Path, Path, Point, Point]:
            一个包含四个元素的元组:
            - humanized_path (np.ndarray): 带抖动的最终“人性化”路径, 形状为 (num_points, 2)。
            - base_curve (np.ndarray): 完美的贝塞尔曲线基础路径, 形状为 (num_points, 2)。
            - control_point1 (np.ndarray): 计算出的第一个控制点坐标, 形状为 (2,)。
            - control_point2 (np.ndarray): 计算出的第二个控制点坐标, 形状为 (2,)。
    """
    start_p = np.array(start_point, dtype=float)
    end_p = np.array(end_point, dtype=float)

    # --- 1. 计算贝塞尔曲线的控制点 ---
    total_vector = end_p - start_p
    total_distance = np.linalg.norm(total_vector)

    if total_distance < 1.0:
        path = np.array([end_p for _ in range(num_points)])
        return path, path, start_p, end_p

    perpendicular_vector = (
        np.array([-total_vector[1], total_vector[0]]) / total_distance
    )

    mid_point = start_p + total_vector / 2
    offset_p1_magnitude = total_distance * randomness * np.random.uniform(0.5, 0.9)
    side = 1 if np.random.rand() > 0.5 else -1
    control_point1 = mid_point + perpendicular_vector * offset_p1_magnitude * side

    dist_p2 = total_distance * np.random.uniform(0.1, 0.3)
    offset_p2_magnitude = total_distance * randomness * 0.2
    side = 1 if np.random.rand() > 0.5 else -1
    control_point2 = (
        end_p
        - (total_vector / total_distance) * dist_p2
        + perpendicular_vector * offset_p2_magnitude * side
    )

    # --- 2. 计算贝塞尔曲线的基础路径 ---
    t = np.linspace(0, 1, num_points)
    bernstein_p0 = np.outer((1 - t) ** 3, start_p)
    bernstein_p1 = np.outer(3 * (1 - t) ** 2 * t, control_point1)
    bernstein_p2 = np.outer(3 * (1 - t) * t**2, control_point2)
    bernstein_p3 = np.outer(t**3, end_p)
    base_curve = bernstein_p0 + bernstein_p1 + bernstein_p2 + bernstein_p3

    # --- 3. 应用柏林噪声以模拟抖动 ---
    noise = PerlinNoise(octaves=4, seed=np.random.randint(0, 1000))
    noise_scale = 0.1

    humanized_path = np.zeros_like(base_curve)
    for i in range(num_points):
        noise_val_x = noise([i * noise_scale, 0.1]) * jitter
        noise_val_y = noise([i * noise_scale, 0.8]) * jitter
        humanized_path[i] = base_curve[i] + np.array([noise_val_x, noise_val_y])

    return humanized_path, base_curve, control_point1, control_point2


def main() -> None:
    """
    主函数。
    根据预设的画布大小，演示从屏幕中心到随机点的鼠标轨迹生成，并进行可视化。
    """
    # --- 1. 定义画布大小 (模拟屏幕分辨率) ---
    CANVAS_WIDTH: int = 2560
    CANVAS_HEIGHT: int = 1440

    # --- 2. 设定固定的中心起点和随机的终点 ---
    start: Tuple[float, float] = (CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2)
    end: Tuple[int, int] = (
        np.random.randint(0, CANVAS_WIDTH),
        np.random.randint(0, CANVAS_HEIGHT),
    )

    print(f"画布尺寸: {CANVAS_WIDTH}x{CANVAS_HEIGHT}")
    print(f"起始点 (中心): {start}")
    print(f"随机生成的终点: {end}")

    # --- 3. 设定轨迹参数 ---
    JITTER_AMOUNT: float = 15
    RANDOMNESS_AMOUNT: float = 0.1

    # --- 4. 调用核心函数生成轨迹 ---
    final_path, ideal_curve, cp1, cp2 = generate_human_like_path(
        start_point=start,
        end_point=end,
        jitter=JITTER_AMOUNT,
        randomness=RANDOMNESS_AMOUNT,
    )

    # --- 5. 可视化结果 ---
    print("正在生成轨迹可视化图表...")
    fig, ax = plt.subplots(figsize=(16, 9))

    ax.plot(
        ideal_curve[:, 0],
        ideal_curve[:, 1],
        "b--",
        label="Perfect Bézier Curve (Baseline)",
    )
    ax.plot(final_path[:, 0], final_path[:, 1], "r-", label="Humanized Path")
    ax.plot(*start, "go", label="Start (Center)", markersize=10)
    ax.plot(*end, "ro", label="End (Random)", markersize=10)
    ax.plot(*cp1, "c+", label="Control Point 1", markersize=15, mew=2.5)
    ax.plot(*cp2, "m+", label="Control Point 2", markersize=15, mew=2.5)

    ax.set_title("Simulating Mouse Movement from Center to a Random Point")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    ax.set_xlim(0, CANVAS_WIDTH)
    ax.set_ylim(0, CANVAS_HEIGHT)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()

    ax.legend()
    ax.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
