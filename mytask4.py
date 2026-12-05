import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame
st=np.load("data/learning_states.npz")


iris=load_iris()
X=iris.data[:,2:4]
y=iris.target

train,_=train_test_split(np.arange(len(y)),test_size=0.3,stratify=y,random_state=42)

scaler=StandardScaler().fit(X[train])
w,b=st["weights"],st["biases"]  #w  [301,2,3]  b [301,3]

xx,yy=np.meshgrid(np.linspace(.6,7.3,160),np.linspace(-.1,2.8,120))
grid=scaler.transform(np.c_[np.ravel(xx),np.ravel(yy)])
region=(grid @ w[0]+b[0]).argmax(1).reshape(xx.shape)


fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
frames = list(range(0, 15)) + list(range(15, 301, 10))   # 前段密、后段疏，共 44 帧
anim = FuncAnimation(fig,
                     lambda e: draw_frame(ax, (w[e], b[e], e), grid, xx.shape, X, y),
                     frames=frames)
anim.save("outputs/task4_learning.gif", writer=PillowWriter(fps=5), dpi=90)
plt.close(fig)
print("saved", len(frames), "frames")






