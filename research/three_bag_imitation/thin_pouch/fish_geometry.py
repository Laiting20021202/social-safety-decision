"""Closed retail pouch exterior, in metres. Negative local X is the printed front."""
import numpy as np


SIZE = np.array([.034, .118, .168])
PHOTO = "cod_snack_reference.jpg"


def shell(ny=32, nz=44):
    u, v = np.meshgrid(np.linspace(0, 1, ny+1), np.linspace(0, 1, nz+1))
    rim = np.minimum.reduce((u, 1-u, v, 1-v))
    # Thin heat-sealed flanges surround a thicker, unevenly filled centre.
    seal = np.clip(rim/.050, 0, 1)
    seal = seal**2 * (3 - 2*seal)
    width = SIZE[1]*(.985 + .015*np.cos(2*np.pi*v) - .022*np.exp(-((v-.87)/.10)**2))
    y = width*(.5-u) + .0009*np.sin(2*np.pi*v)
    z = SIZE[2]*(v-.5)
    fill = np.clip(np.sin(np.pi*u)*np.sin(np.pi*v), 0, 1)**.56
    creases = (.0014*np.sin(23*u+10*v) + .0008*np.cos(37*u-17*v))*fill
    dx = seal*(.0009 + (SIZE[0]/2-.0009)*fill*(1.08-.22*v) + creases)
    mid = .0009*np.sin(5*v+2*u)*fill
    front = np.stack((mid-dx, y, z), -1)
    back = np.stack((mid+dx + .0012*seal*np.exp(-((u-.52)/.035)**2), y, z), -1)
    points = list(front.reshape(-1, 3))
    idx = np.arange(u.size).reshape(u.shape)
    other = idx.copy()
    inner = (rim > 0)
    other[inner] = len(points) + np.arange(inner.sum())
    points.extend(back[inner])
    def faces(i):
        a, b, c, d = i[:-1,:-1], i[:-1,1:], i[1:,1:], i[1:,:-1]
        paired=np.stack((np.stack((a,b,c),-1),np.stack((a,c,d),-1)),axis=-2)
        # At these two corners the ordinary diagonal would join two welded
        # boundary vertices and put four triangles on the same interior edge.
        for j,k in ((0,ny-1),(nz-1,0)):
            paired[j,k]=[[a[j,k],b[j,k],d[j,k]],[b[j,k],c[j,k],d[j,k]]]
        return paired.reshape(-1,3)
    printed = faces(idx)
    reverse = faces(other)[:, ::-1]
    # Original 1000-square photograph has white studio margins.
    uv = np.stack((.198+.610*u, .039+.923*v), -1)
    return (np.asarray(points, dtype=np.float32), np.concatenate([printed, reverse]), len(printed),
            uv.reshape(-1,2)[printed].reshape(-1,2), front, back)
