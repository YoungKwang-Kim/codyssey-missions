"""Codyssey Day 1: NumPy 배열의 shape와 연산을 직접 확인한다."""

import time

import numpy as np


# AI 초안 기반: 배열 생성과 연산 구성을 작성하고 로컬 Python/NumPy 실행으로 확인했다.
# 과제에서 이름을 지정한 배열과 점수는 모두 모듈의 전역 변수로 둔다.
theta = np.linspace(0, 2 * np.pi, 100)
x_coords = np.arange(5)
y_coords = np.arange(3)
grid_x, grid_y = np.meshgrid(x_coords, y_coords)

rng = np.random.default_rng(42)
table = rng.integers(0, 10, size=(4, 3))

cross_pattern = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
cross_filter = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
x_filter = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]])
score_cross = np.sum(cross_pattern * cross_filter)
score_x = np.sum(cross_pattern * x_filter)

right_3x2 = np.ones((3, 2), dtype=int)
right_4x2 = np.ones((4, 2), dtype=int)

table_float = table.astype(float)
column_means = table_float.mean(axis=0)
centered = table_float - column_means
row_means = table_float.mean(axis=1)
row_centered = table_float - row_means[:, None]

cube = np.random.default_rng(42).integers(0, 10, size=(4, 3, 2))

benchmark_rng = np.random.default_rng(7)
binary_a = benchmark_rng.integers(0, 2, size=(25, 25))
binary_b = benchmark_rng.integers(0, 2, size=(25, 25))
repetitions = 1000
loop_score = 0
array_score = 0


def show_array_info(name, array):
    """이름과 배열의 기본 속성을 한 줄에 출력한다."""
    print(f"{name}: shape={array.shape}, ndim={array.ndim}, dtype={array.dtype}")


def main():
    global loop_score, array_score

    print("[1] 배열 만들기와 속성")
    for name, array in (
        ("theta", theta),
        ("grid_x", grid_x),
        ("grid_y", grid_y),
        ("table", table),
        ("cross_pattern", cross_pattern),
    ):
        show_array_info(name, array)
    print("table =\n", table)

    print("\n[2] shape 바꾸기와 선택")
    shape_cases = (
        ("table.reshape(2, 6)", lambda: table.reshape(2, 6)),
        ("table.reshape(-1)", lambda: table.reshape(-1)),
        ("table.T", lambda: table.T),
        ("table[:, 1]", lambda: table[:, 1]),
        ("table[::2, ::2]", lambda: table[::2, ::2]),
        ("table[:, 1].T", lambda: table[:, 1].T),
    )
    for label, operation in shape_cases:
        result = operation()
        print(f"{label}: shape={result.shape}\n{result}")

    print("\n[3] 요소별 곱과 행렬 곱")
    left = np.array([[1, 2], [3, 4]])
    right = np.array([[5, 6], [7, 8]])
    print("left * right =\n", left * right)
    print("left @ right =\n", left @ right)
    print(f"score_cross={score_cross}, score_x={score_x}")
    for label, right_matrix in (
        ("table @ right_3x2", right_3x2),
        ("table @ right_4x2", right_4x2),
    ):
        try:
            result = table @ right_matrix
            print(f"{label}: shape={result.shape}\n{result}")
        except ValueError as exc:
            print(f"{label}: {type(exc).__name__}: {exc}")

    print("\n[4] 브로드캐스팅 6쌍")
    broadcast_shapes = (
        ((4, 3), (4,)),
        ((4, 3), (4, 1)),
        ((4,), (4, 1)),
        ((4, 3), (3,)),
        ((3, 1), (1, 4)),
        ((2, 3), (4, 1)),
    )
    for left_shape, right_shape in broadcast_shapes:
        label = f"{left_shape} + {right_shape}"
        try:
            result = np.ones(left_shape, dtype=int) + np.ones(right_shape, dtype=int)
            print(f"{label}: shape={result.shape}")
        except ValueError as exc:
            print(f"{label}: {type(exc).__name__}: {exc}")

    print("\n[5] 축 방향 평균과 shape 맞추기")
    print(f"column_means: shape={column_means.shape}, values={column_means}")
    print(f"centered: shape={centered.shape}\n{centered}")
    print(f"centered의 각 열 평균={centered.mean(axis=0)}")
    print(f"각 열 평균이 0인가? {np.allclose(centered.mean(axis=0), 0)}")
    print(f"row_means: shape={row_means.shape}, values={row_means}")
    try:
        table_float - row_means
    except ValueError as exc:
        print(f"table_float - row_means: {type(exc).__name__}: {exc}")
    print(f"row_means[:, None]: shape={row_means[:, None].shape}")
    print(f"row_centered: shape={row_centered.shape}\n{row_centered}")

    print("\n[6] 반복문과 배열 연산 비교")
    # AI 초안 기반: loop_score의 두 반복문은 직접 작성하고 두 결과를 실행해 대조했다.
    start = time.perf_counter()
    for _ in range(repetitions):
        loop_score = 0
        for row in range(binary_a.shape[0]):
            for column in range(binary_a.shape[1]):
                loop_score += int(binary_a[row, column]) * int(binary_b[row, column])
    loop_ms = (time.perf_counter() - start) * 1000 / repetitions

    start = time.perf_counter()
    for _ in range(repetitions):
        array_score = int(np.sum(binary_a * binary_b))
    array_ms = (time.perf_counter() - start) * 1000 / repetitions
    print(f"loop_score={loop_score}, array_score={array_score}, 같음={loop_score == array_score}")
    print(f"25x25, {repetitions}회 평균: loop={loop_ms:.4f} ms, array={array_ms:.4f} ms")

    print("\n[보너스] 3차원 배열의 축별 평균")
    show_array_info("cube", cube)
    for axis in (0, 1, 2):
        means = cube.mean(axis=axis)
        print(f"cube.mean(axis={axis}): shape={means.shape}\n{means}")


if __name__ == "__main__":
    main()
