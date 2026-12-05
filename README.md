# 项目 2 · 分类器可视化（个人实现）

课程模板只给了数据与模型流程（`main.py`），四个绘图函数是空的。这个仓库里是我补完的版本：四个必需函数在 `tasks.py`，另加一个“训练回放”扩展到 `mytask4.py`，以及实验报告 `report.tex`。模型都是拟合好的，只画图，不重新训练。

## 快速开始

```bash
python -m pip install -r requirements.txt
python main.py --completed     # 六张核心图 → outputs/
python mytask4.py              # 训练回放 → outputs/task4_learning.gif
```

`--completed` 在仍有函数抛 `NotImplementedError` 时以非零码退出，可当自检开关。终端会打印两个模型的验证准确率和每张图的保存记录。

环境：Python 3.13.14、scikit-learn 1.9.1、matplotlib 3.11.2、numpy 2.5.5。

## 目录

```
tasks.py        四个必需函数（我写的）
mytask4.py      扩展：把 301 组权重回放成 GIF（我写的）
main.py         数据、划分、拟合、统一出图（课程提供，未改）
data/           learning_states.npz、learning_history.csv
outputs/        所有结果图与 GIF
report.tex      实验报告源码（XeLaTeX 编译）
```

## 实现

| 函数 | 做法 |
|---|---|
| `plot_regions` | `contourf(levels=[-0.5,0.5,1.5,2.5])` 铺三块预测区域，按类别分三次 `scatter` 画点并挂图例，标轴与单位 |
| `plot_probabilities` | 循环三张子图，`probabilities[:,:,k]` 取第 k 类概率面，共用 `levels=np.linspace(0,1,11)` 与 `vmin/vmax=0/1`，`colorbar` 接 `contourf` 返回值 |
| `plot_boundary_3d` | 由 `coef_`、`intercept_` 解 $x_4=-(b+w_1x_2+w_2x_3)/w_3$，`plot_surface` 画面，两类样本分色 |
| `plot_probability_3d` | 11×15×11 探针，`meshgrid(indexing="ij")`，取 `predict_proba(...)[:,1]`，`coolwarm` 固定 0–1，色条 `pad=0.14` |
| `draw_frame` + `mytask4.py` | `(grid @ w + b).argmax(1)` 算每帧区域，`ax.clear()` 后重画；`FuncAnimation` 播 44 帧，fps=5 |

## 结果

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `logistic_regions.png` / `forest_regions.png` | 二维决策区域 + 150 朵样本 | 41/45、43/45 |
| `*_probabilities.png` | 三物种概率面板，共用 0–1 色标 | 0.4–0.6 带占 16.1% |
| `boundary_3d.png` | 100 朵二分类样本 + $P=0.5$ 平面 | 平面沿 $x_4$ 跨 −0.86~4.06 |
| `probability_3d.png` | 1815 探针按 virginica 概率着色 | 固定 0–1 |
| `task4_learning.gif` | 301 轮权重回放 | 44 帧 / 8.8 秒 |

所有结果图、过程截图与回放 GIF 统一放在提交的「结果图片」文件夹中（仓库内：结果图与 GIF 在 `outputs/`，过程截图为根目录的 `code_*.png`、`run_output.png`）。

## 已知限制

概率面板缺轴标签；1815 个探针前后遮挡，只能看趋势；3D 平面未裁到数据范围，超出点云那段是方程延伸。
