"""Compare the raw overdraw, pooled face fluence and an independent JOREK XY histogram."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.path import Path as PolygonPath
from matplotlib.transforms import Bbox
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

from prepare import AMU, C, geometry, read_wall

def polygon_area(xy):
    return .5*abs(np.sum(xy[...,0]*np.roll(xy[...,1],-1,axis=-1) -
                         xy[...,1]*np.roll(xy[...,0],-1,axis=-1),axis=-1))


def main(run, wall_path, particle_path):
    g = np.load(run/'geometry.npz')
    wall = read_wall(wall_path)
    _,faces,_,raw_area,_ = geometry(wall)
    original = vtk_to_numpy(wall.GetCellData().GetArray('eload'))/1e6
    pos3 = (faces-g['translation'])@g['rotation']
    polys = pos3[:,:,:2]
    first = g['representative_id']
    hit = g['count']>0
    # All hit polygons are triangles. Quadrilaterals are excluded from all plots.
    xy = polys[first[hit]]
    projected = polygon_area(xy)
    pooled = g['incident_J'][hit]/projected/1e6
    with h5py.File(particle_path) as f:
        pos = f['particles/position'][:,:2]
        momentum = f['particles/momentum'][:]
        w = f['particles/weight'][:].astype(float)
    rest = .000548579909*AMU*C**2
    kinetic = w*(np.hypot(np.linalg.norm(momentum,axis=1)*C,rest)-rest)
    np.testing.assert_allclose(kinetic.sum(),g['incident_J'].sum(),rtol=1e-13)
    # Same local view as the user's contour. Bins sum the raw weighted kinetic
    # energies directly. No geometry, normal, strike ID, or deposition map enters.
    x = np.arange(-50,451,10)/1000
    y = np.arange(0,801,10)/1000
    bins = np.histogram2d(*pos.T,bins=(x,y),weights=kinetic)[0]
    density = bins/np.diff(x)[:,None]/np.diff(y)[None,:]/1e6

    roi = Bbox.from_extents(.055,.27,.25,.4)
    inside = ((pos>=roi.min)&(pos<roi.max)).all(axis=1)
    overlap = ((xy.max(axis=1)>roi.min)&(xy.min(axis=1)<roi.max)).all(axis=1)
    # Clip each face against the ROI. This integral assumes constant fluence
    # within each thermal column, exactly as the mesh map does.
    pooled_roi = 0.
    for face, fl in zip(xy[overlap],pooled[overlap]):
        clipped = PolygonPath(np.vstack((face,face[:1])),closed=True).clip_to_bbox(roi)
        pooled_roi += polygon_area(clipped.vertices)*fl*1e6
    # Specific dark/light pair inside the hot footprint.
    i = 14664
    row = int(np.flatnonzero(first==i)[0])
    j = int(g['paired_id'][row])
    from scipy.spatial import ConvexHull
    # Candidate vertices of the exact intersection of two convex triangles.
    a,b = polys[i],polys[j]
    cross = lambda a,b: a[0]*b[1]-a[1]*b[0]
    vertices = [v for poly,other in [(a,b),(b,a)] for v in poly
                if PolygonPath(np.vstack((other,other[:1])),closed=True).contains_point(v)]
    for a0,a1 in zip(a,np.roll(a,-1,axis=0)):
        for b0,b1 in zip(b,np.roll(b,-1,axis=0)):
            da,db=a1-a0,b1-b0
            det=cross(da,db)
            if abs(det)<1e-20:
                continue
            t,u=cross(b0-a0,db)/det,cross(b0-a0,da)/det
            if 0<=t<=1 and 0<=u<=1:
                vertices.append(a0+t*da)
    intersection = ConvexHull(vertices).volume
    info = dict(bin_width_mm=10,roi_xy_bounds_m=roi.extents.tolist(), direct_roi_J=kinetic[inside].sum(),
                pooled_roi_J=pooled_roi,roi_relative_difference=pooled_roi/kinetic[inside].sum()-1,
                direct_max_bin_MJ_m2=density.max(),example_pair=[i,j],
                overlap_fraction_of_second=intersection/polygon_area(b),
                example_original_vtk_MJ_m2=[original[i],original[j]],
                example_pooled_MJ_m2=g['incident_J'][row]/g['area'][row]/1e6)
    (run/'footprint_check.json').write_text(json.dumps(info,indent=2)+'\n')

    fig, axs = plt.subplots(1,3,figsize=(11.8,6.1),layout='constrained',sharex=True,sharey=True)
    scale=Normalize(vmin=0,vmax=140)
    # Recreate the historical draw order, with a matched linear scale.
    raw = original>0
    raw_projected = original[raw]*raw_area[raw]/polygon_area(polys[raw])
    for ax,tri,values in [(axs[0],polys[raw],raw_projected),(axs[1],xy,pooled)]:
        ax.add_collection(PolyCollection(tri*1000,array=values,cmap='inferno',norm=scale,
                                         edgecolors='none',antialiaseds=False))
    im=axs[2].pcolormesh(x*1000,y*1000,density.T,cmap='inferno',norm=scale,shading='flat')
    for ax,title in zip(axs,['Original VTK draw order','Paired faces · one column each','JOREK particles · 10 mm bins']):
        ax.set(xlim=(-50,450),ylim=(0,800),aspect='equal',xlabel='Local x (mm)',title=title)
        ax.set_facecolor(im.cmap(0.))
    axs[0].set_ylabel('Local y (mm)')
    fig.colorbar(im,ax=axs,location='bottom',shrink=.72,pad=.04,label='Incident kinetic energy per projected area (MJ/m²)')
    fig.suptitle('The DEMO strike footprint in the local XY plane')
    fig.savefig(run/'footprint_comparison.png',dpi=180)
    plt.close(fig)
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vtk", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    main(args.out, args.vtk, args.input)
