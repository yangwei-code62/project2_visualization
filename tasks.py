"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
from matplotlib import pyplot as plt
import numpy as np
Region_style=dict(levels=[-0.5,0.5,1.5,2.5],colors=["#f9d7b8", "#bfe3c8", "#bfcdf0"],alpha=.8,zorder=1)
Point_style=dict(s=25,edgecolor="k",linewidth=0.35,zorder=3)
col=["#c8863c","#4a9c6d","#5b7fc7"]
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.

    ax.contourf(xx, yy, region,**Region_style)


    ax.scatter(X[:,0],X[:,1],c=[col[k]  for k in y],**Point_style)  #描150朵花，颜色根据品种来定,选择与contourf阶段相近的颜色，方便比较


    #添加坐标轴范围标签
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel("x$_3$ · petal length(cm)")
    ax.set_ylabel("x$_4$ · petal width(cm)")

m=dict(levels=np.linspace(0,1,11),cmap="viridis",vmin=0,vmax=1)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):

    for k,ax in enumerate(axes):
        p_k=probabilities[:,:,k]
        cf=ax.contourf(xx, yy, p_k,**m)
        ax.set_title(class_names[k])
        ax.figure.colorbar(cf, ax=ax,label="Probability")








# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):

    w=model.coef_[0]
    b=model.intercept_[0]
    x2=np.linspace(X[:,0].min(),X[:,0].max(),10)
    x3=np.linspace(X[:,1].min(),X[:,1].max(),10)
    x2g,x3g=np.meshgrid(x2,x3)
    x4g=-(w[0]*x2g+w[1]*x3g+b)/w[2]
    ax.plot_surface(x2g,x3g,x4g,color="#9aa5b1",alpha=0.35,linewidth=0.4,edgecolor="#6b7785")

    ax.scatter(X[:,0],X[:,1],X[:,2],**Point_style,c=[col[k] for k in y ])
    ax.set_xlabel("x$_2$ · sepal width(cm)")
    ax.set_ylabel("x$_3$ · petal length(cm)")
    ax.set_zlabel("x$_4$ · petal width(cm)")

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    raise NotImplementedError("TODO D: 3D probability view")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
