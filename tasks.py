"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
from matplotlib import pyplot as plt


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.

    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#f9d7b8", "#bfe3c8", "#bfcdf0"])#模型预测值铺色
    #  ”f9d7b8“:浅橙  "#bfe3c8":浅绿,  "bfcdf0":"浅蓝"

    ax.scatter(X[:,0],X[:,1],c=y,cmap="Set1",edgecolor="k", zorder=3,s=25)  #描150朵花，颜色根据品种来定



# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    raise NotImplementedError("TODO B: class probability maps")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    raise NotImplementedError("TODO C: 3D decision boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    raise NotImplementedError("TODO D: 3D probability view")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
