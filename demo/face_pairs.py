"""Identify and audit the two representations of every face in tile-1e7.vtk."""
import csv

import numpy as np
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


def pair_faces(grid, types, centers, normals):
    ids = np.arange(len(types))
    distance, neighbors = cKDTree(centers).query(centers, k=3)
    other = neighbors[:,1]
    if not (np.array_equal(neighbors[:,0],ids) and np.array_equal(other[other],ids)
            and np.array_equal(types,types[other]) and (distance[:,1]<0.0001).all()
            and (distance[:,2]>20*distance[:,1]).all()
            and (np.sum(normals*normals[other],axis=1)>.999).all()):
        raise ValueError('Mesh does not have isolated, one-to-one, same-facing facet pairs')
    first = ids[ids<other]
    second = other[first]
    points = vtk_to_numpy(grid.GetPoints().GetData())
    conn = vtk_to_numpy(grid.GetCells().GetConnectivityArray())
    offset = vtk_to_numpy(grid.GetCells().GetOffsetsArray())
    # Check a one-to-one cyclic correspondence of all 3 or 4 corners, including
    # winding, so nearby faces with unrelated footprints cannot qualify.
    error = np.empty(len(first))
    for sides, cell_type in [(3,vtk.VTK_TRIANGLE),(4,vtk.VTK_QUAD)]:
        take = types[first]==cell_type
        def vertices(indices):
            return points[conn[offset[indices,None]+np.arange(sides)]]
        a, b = vertices(first[take]), vertices(second[take])
        error[take] = np.min([np.linalg.norm(a-np.roll(b,i,axis=1),axis=2).max(axis=1)
                              for i in range(sides)],axis=0)
    if error.max()>0.00025:
        raise ValueError('Paired corners are more than 0.25 mm apart')
    return first, second, distance[first,1], error


def save_mesh(out, grid, first, second, pload, eload):
    extract = vtk.vtkExtractCells()
    extract.SetInputData(grid)
    selected = vtk.vtkIdList()
    selected.SetNumberOfIds(len(first))
    for i,face in enumerate(first):
        selected.SetId(i,int(face))
    extract.SetCellList(selected)
    extract.Update()
    physical = extract.GetOutput()
    cell_data = physical.GetCellData()
    if not np.array_equal(vtk_to_numpy(cell_data.GetArray('vtkOriginalCellIds')),first):
        raise ValueError('Unexpected extracted cell order')
    cell_data.Initialize()
    for name,values in [('representative_vtk_id',first),('paired_vtk_id',second),
                        ('paired_vtk_pload_m2',pload),('paired_vtk_eload_J_m2',eload)]:
        array = numpy_to_vtk(np.ascontiguousarray(values),deep=True)
        array.SetName(name)
        cell_data.AddArray(array)
    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(str(out/'physical_wall.vtk'))
    writer.SetInputData(physical)
    writer.SetFileTypeToBinary()
    if not writer.Write():
        raise IOError('Could not export reconciled mesh')


def reconcile(out, grid, types, normal, area, center, original_ids, weight, kinetic, pload, eload):
    first, second, separation, corner_error = pair_faces(grid,types,center,normal)
    physical_id = np.empty(len(types),dtype=int)
    physical_id[first] = physical_id[second] = np.arange(len(first))
    original_count = np.bincount(original_ids,minlength=len(types))
    original_energy = np.bincount(original_ids,weights=weight*kinetic,minlength=len(types))
    paired = original_count[first]+original_count[second]
    incident = original_energy[first]+original_energy[second]
    vtk_energy = eload*area
    vtk_weight = pload*area
    vtk_pair = vtk_energy[first]+vtk_energy[second]
    native_area = area[first]
    save_mesh(out,grid,first,second,(vtk_weight[first]+vtk_weight[second])/native_area,vtk_pair/native_area)
    with (out/'face_pairs.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['physical_cell_id','representative_vtk_id','paired_vtk_id','center_separation_m',
                         'max_corner_separation_m','representative_markers','paired_markers',
                         'representative_incident_J','paired_incident_J','pooled_fluence_MJ_m2'])
        writer.writerows(zip(np.arange(len(first)),first,second,separation,corner_error,
                             original_count[first],original_count[second],original_energy[first],
                             original_energy[second],incident/native_area/1e6))
    info=dict(original_cells=len(types),physical_cells=len(first),both_copies_struck=int(np.sum(
              (original_count[first]>0)&(original_count[second]>0))),
              secondary_only_struck=int(np.sum((original_count[first]==0)&(original_count[second]>0))),
              max_center_separation_m=separation.max(),
              max_corner_separation_struck_pairs_m=corner_error[paired>0].max(),
              max_corner_separation_all_m=corner_error.max(),secondary_incident_J=original_energy[second].sum())
    ids = physical_id[original_ids]
    np.testing.assert_array_equal(np.bincount(ids,minlength=len(first)),paired)
    np.testing.assert_allclose(incident.sum(),np.sum(weight*kinetic),rtol=1e-13)
    return first,second,ids,paired,incident,vtk_pair,info
