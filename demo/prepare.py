"""Register this DEMO strike cloud to the VTK wall and write FIREWALL inputs."""
import argparse
import itertools
import json
from pathlib import Path

from face_pairs import reconcile

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import vtk
from vtk.util.numpy_support import vtk_to_numpy

AMU = 1.66053906660e-27   # kg per u, as in FIREWALL/include/PhysConst.h
C = 299792458.
J_PER_MEV = 1.602176634e-13


def read_wall(filename):
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(str(filename))
    reader.ReadAllFieldsOn()
    reader.ReadAllScalarsOn()
    reader.Update()
    grid = reader.GetOutput()
    if grid.GetNumberOfCells() == 0:
        raise ValueError(f'Empty VTK grid in {filename}')
    return grid


def geometry(grid):
    points = vtk_to_numpy(grid.GetPoints().GetData())
    cells = grid.GetCells()
    conn = vtk_to_numpy(cells.GetConnectivityArray())
    offsets = vtk_to_numpy(cells.GetOffsetsArray())[:-1]
    types = vtk_to_numpy(grid.GetCellTypesArray())
    if not np.isin(types, [vtk.VTK_TRIANGLE, vtk.VTK_QUAD]).all():
        raise ValueError('Expected triangles and quadrilaterals')
    faces = np.stack([points[conn[offsets+j]] for j in range(3)], axis=1)
    cross = np.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0])
    area = np.linalg.norm(cross, axis=1)/2
    normals = cross/(2*area[:,None])
    centers = faces.mean(axis=1)
    quad = types == vtk.VTK_QUAD
    a, _, b = faces[quad].transpose(1,0,2)
    d = points[conn[offsets[quad]+3]]
    area2 = np.linalg.norm(np.cross(b-a,d-a), axis=1)/2
    centers[quad] = (centers[quad]*area[quad,None] + (a+b+d)/3*area2[:,None])/(area[quad]+area2)[:,None]
    area[quad] += area2
    return types, faces, normals, area, centers


def closest(locator, points):
    cell, sub, dist = vtk.reference(0), vtk.reference(0), vtk.reference(0.)
    projection = [0., 0., 0.]
    ids = np.empty(len(points), dtype=np.int32)
    distance = np.empty(len(points))
    for i, point in enumerate(points):
        locator.FindClosestPoint(point, projection, cell, sub, dist)
        ids[i], distance[i] = int(cell), float(dist)
    return ids, np.sqrt(distance)


def principal_axes(points, weights):
    mean = np.average(points, weights=weights, axis=0)
    centered = points-mean
    _, vec = np.linalg.eigh((centered.T*weights)@centered/weights.sum())
    return mean, vec


def register(pos, weights, centers, cell_weights, normals, locator):
    # Rigid initialization from particle-weighted spatial moments. Select the
    # right-handed orientation giving the smallest median point-to-mesh distance.
    local, a = principal_axes(pos, weights)
    global_center, b = principal_axes(centers, cell_weights)
    sample = pos[::150]
    candidates = []
    for signs in itertools.product((-1, 1), repeat=3):
        rot = b @ np.diag(signs) @ a.T
        if np.linalg.det(rot) > 0:
            _, dist = closest(locator, (sample[::4]-local)@rot.T + global_center)
            candidates.append((np.median(dist), rot))
    _, rot = min(candidates, key=lambda pair: pair[0])
    shift = global_center - rot@local
    # Trim the largest residuals while the nearest cells can still change.
    for _ in range(15):
        x = sample@rot.T + shift
        ids, dist = closest(locator, x)
        n = normals[ids]
        design = np.column_stack((np.cross(x-global_center,n), n))
        residual = np.einsum('ij,ij->i', x-centers[ids], n)
        select = dist <= np.quantile(dist,.85) + 1e-14
        step = np.linalg.lstsq(design[select], -residual[select], rcond=None)[0]
        delta = Rotation.from_rotvec(step[:3]).as_matrix()
        rot = delta@rot
        shift = delta@(shift-global_center) + global_center + step[3:]
        if np.linalg.norm(step) < 1e-12:
            break
    return rot, shift


def prepare(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.input) as f:
        pos, p, w, t = [f['particles/'+k][:].astype(float) for k in
                        ('position','momentum','weight','t_loss')]
    assert pos.shape == p.shape == (len(w),3) and t.shape == w.shape
    assert all(np.isfinite(a).all() for a in (pos,p,w,t)) and (w>0).all()
    grid = read_wall(args.vtk)
    types, faces, normal, area, center = geometry(grid)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(grid)
    locator.BuildLocator()
    fields = grid.GetCellData()
    pload = vtk_to_numpy(fields.GetArray('pload'))
    eload = vtk_to_numpy(fields.GetArray('eload'))
    rot, shift = register(pos, w, center, pload*area, normal, locator)
    ids, dist = closest(locator, pos@rot.T+shift)
    p = p@rot.T
    count = np.bincount(ids, minlength=len(area))
    hit = np.flatnonzero(count)
    observed = np.bincount(ids, weights=w, minlength=len(area))
    # Independent checks across *all* cells before writing a solver input.
    assert dist.max()<1e-8 and len(ids)==count.sum()
    assert np.allclose(observed, pload*area, rtol=1e-6, atol=0)
    assert (types[hit]==vtk.VTK_TRIANGLE).all()
    magnitude = np.linalg.norm(p, axis=1)
    assert (magnitude>0).all()
    rest = .000548579909*AMU*C**2
    energy = np.hypot(magnitude*C,rest)-rest
    original_weight_error = np.max(abs(observed[hit]/(pload*area)[hit]-1))
    first,second,ids,count,incident,vtk_kinetic,pair_info = reconcile(
        out, grid, types, normal, area, center, ids, w, energy, pload, eload)
    area, center, faces, normal, types = (a[first] for a in (area,center,faces,normal,types))
    hit = np.flatnonzero(count)
    angle = np.degrees(np.arcsin(np.clip(abs(np.einsum('ij,ij->i', p, normal[ids]))/magnitude,0,1)))
    native = np.searchsorted(hit,ids)+1
    with h5py.File(out/'wall.h5','w') as f:
        # The C++ reader drops ID zero and uses positive wall_id as a direct offset.
        f['nodes'] = np.concatenate((np.zeros((1,3,3)),faces[hit])).ravel()
        f['ntriangle'] = [len(hit)+1]
        f['vtk_cell_id'] = np.r_[-1,first[hit]]
        f['physical_cell_id'] = np.r_[-1,hit]
    with h5py.File(out/'particles.h5','w') as f:
        g = f.create_group('groups/001')
        g['i_elm'] = -native.astype(np.int32)
        g['v'] = p/AMU
        g['v'].attrs['units'] = 'u m/s (momentum)'
        g['t_loss'], g['weight'] = t, w
    np.savez(out/'geometry.npz', count=count, area=area, center=center, incident_J=incident,
             loaded_vtk_ids=first[hit], representative_id=first, paired_id=second, rotation=rot, translation=shift)
    top = int(np.argmax(incident/area))
    mev = energy/J_PER_MEV
    outside = (mev<.5)|(mev>50)

    info = dict(marker_count=len(t), cells=len(area), triangles=int((types==5).sum()),
                quads=int((types==9).sum()), struck_cells=len(hit), total_electrons=w.sum(),
                incident_J=incident.sum(), first_s=t.min(), last_s=t.max(),
                energy_range_MeV=[mev.min(),mev.max()], below_0p5_MeV=int((mev<.5).sum()),
                above_50_MeV=int((mev>50).sum()), outside_energy_table_incident_fraction=(w*energy)[outside].sum()/incident.sum(),
                below_1_degree=int((angle<1).sum()), below_1_degree_incident_fraction=(w*energy)[angle<1].sum()/incident.sum(),
                max_mesh_distance_m=dist.max(), max_rel_pload_error=original_weight_error,
                vtk_integrated_eload_J=vtk_kinetic.sum(),
                relative_L1_eload_difference=np.abs(incident-vtk_kinetic).sum()/vtk_kinetic.sum(),
                top_fluence_vtk_id=int(first[top]), top_fluence_firewall_id=int(np.searchsorted(hit,top)+1),
                top_fluence_J_m2=(incident/area).max(), rotation_local_to_vtk=rot.tolist(),
                translation_m=shift.tolist(), face_pairs=pair_info)
    (out/'input_summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('wall_load_data_1e7.h5'))
    parser.add_argument('--vtk',type=Path,default=Path('tile-1e7.vtk'))
    parser.add_argument('--out',type=Path,default=Path('demo_case/run'))
    prepare(parser.parse_args())
