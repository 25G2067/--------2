import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os

# Excelファイル
file_path = "12高祖50腕.xlsx"

# データ読み込み
acc = pd.read_excel(file_path, sheet_name="Accelerometer")
gyro = pd.read_excel(file_path, sheet_name="Gyroscope")
ori = pd.read_excel(file_path, sheet_name="Orientation")

# --------------------------------
# ① 角速度から投球タイミングを検出
# --------------------------------

gyro["Magnitude"] = np.sqrt(
    gyro["X (rad/s)"]**2 +
    gyro["Y (rad/s)"]**2 +
    gyro["Z (rad/s)"]**2
)

smooth = gyro["Magnitude"].rolling(
    window=10,
    center=True,
    min_periods=1
).mean()

peaks, properties = find_peaks(
    smooth,
    distance=400,
    prominence=1.5
)

# 成功した投球回数
success_trials = [3, 6, 8, 9, 12, 22, 23, 24, 25, 30, 31, 36, 40, 42, 43, 45, 49, 50]

# --------------------------------
# ② データの名前を変更
# --------------------------------

acc = acc.rename(columns={
    "Time (s)": "time",
    "X (m/s^2)": "acc_x",
    "Y (m/s^2)": "acc_y",
    "Z (m/s^2)": "acc_z"
})

gyro = gyro.rename(columns={
    "Time (s)": "time",
    "X (rad/s)": "gyro_x",
    "Y (rad/s)": "gyro_y",
    "Z (rad/s)": "gyro_z"
})

ori = ori.rename(columns={
    "Time (s)": "time",
    "Yaw (°)": "yaw",
    "Pitch (°)": "pitch",
    "Roll (°)": "roll"
})

# --------------------------------
# ③ 3種類のデータを時間で結合
# --------------------------------

data = gyro[
    ["time", "gyro_x", "gyro_y", "gyro_z"]
].sort_values("time")

data = pd.merge_asof(
    data,
    acc[
        ["time", "acc_x", "acc_y", "acc_z"]
    ].sort_values("time"),
    on="time",
    direction="nearest",
    tolerance=0.03
)

data = pd.merge_asof(
    data,
    ori[
        ["time", "yaw", "pitch", "roll"]
    ].sort_values("time"),
    on="time",
    direction="nearest",
    tolerance=0.03
)

# --------------------------------
# ④ 手首の動きの大きさを計算
# --------------------------------

data["gyro_magnitude"] = np.sqrt(
    data["gyro_x"]**2 +
    data["gyro_y"]**2 +
    data["gyro_z"]**2
)

data["gyro_smooth"] = data["gyro_magnitude"].rolling(
    window=10,
    center=True,
    min_periods=1
).mean()

# 判定の閾値（仮の数値）
threshold = 0.5

# 0=動きが小さい、1=動きが大きい
data["MotionClass"] = np.where(
    data["gyro_smooth"] >= threshold,
    1,
    0
)

# --------------------------------
# ⑤ 投球ごとにデータを切り出す
# --------------------------------

segments = []

for i, peak in enumerate(peaks):

    center = gyro["time"].iloc[peak]

    start = center - 1.5
    end = center + 1.5

    segment = data[
        (data["time"] >= start) &
        (data["time"] <= end)
    ].copy()

    # 投球番号
    segment["Trial"] = i + 1

    # 成功・失敗
    segment["SuccessClass"] = (
        1 if i + 1 in success_trials else 0
    )

    segments.append(segment)

# --------------------------------
# ⑥ 全投球データを結合
# --------------------------------

result = pd.concat(segments, ignore_index=True)

# --------------------------------
# ⑦ CSV出力
# --------------------------------

save_path = os.path.join(
    os.getcwd(),
    "投球データ_Class付き.csv"
)

result.to_csv(
    save_path,
    index=False,
    encoding="utf-8-sig"
)

print("CSVの作成が完了しました！")
print(result.groupby(
    ["Trial", "SuccessClass", "MotionClass"]
).size())

print("保存先:", save_path)






# 投球ごとの動きの割合を計算
summary = result.groupby(
    ["Trial", "SuccessClass"]
)["MotionClass"].mean() * 100

print("\n投球ごとの手首の動きの割合")

print(summary)


# --------------------------------
# ⑨ 成功・失敗ごとの平均割合を計算
# --------------------------------

average = result.groupby(
    "SuccessClass"
)["MotionClass"].mean() * 100

# --------------------------------
# ⑩ 棒グラフを作成
# --------------------------------

labels = ["Failure", "Success"]

values = [
    average.loc[0],
    average.loc[1]
]

plt.figure(figsize=(8, 6))

bars = plt.bar(
    labels,
    values,
    width=0.5
)

# 棒の上に数値を表示
for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{value:.2f}%",
        ha="center",
        fontsize=12
    )

plt.xlabel("Result")
plt.ylabel("Large wrist movement (%)")
plt.title("Comparison of Wrist Movement")
plt.ylim(0, max(values) + 10)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

# グラフを保存
plt.savefig(
    "成功失敗_手首の動き比較.png",
    dpi=300
)

plt.show()

print("比較グラフの作成が完了しました！")

# --------------------------------
# ⑧ グラフ表示
# --------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    data["time"],
    data["gyro_smooth"],
    label="Angular velocity"
)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Threshold"
)

plt.xlabel("Time (s)")
plt.ylabel("Angular velocity (rad/s)")
plt.title("Wrist Motion Detection")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("motion_detection.png")
plt.show()