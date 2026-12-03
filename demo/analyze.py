"""Export threshold crossings and thermal histories in original VTK cell order."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator

from prepare import AMU, C, geometry, read_wall

TM = 3695.


def deposition_budget(out, depths, faces, mapping, first_crossing, times, left, right, duration, layered=False):
    """Integrate native deposition profiles and cross-check FIREWALL energy_fraction."""
    with h5py.File(out/'particles.h5') as f:
        g = f['groups/001']
        cell = mapping[-g['i_elm'][:]]
        momentum, weight, loss = g['v'][:], g['weight'][:], g['t_loss'][:]
    normal = np.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0])
    normal /= np.linalg.norm(normal, axis=1)[:,None]
    mag = np.linalg.norm(momentum,axis=1)
    angle = abs(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',momentum,normal[cell])/mag,-1,1)))-90)
    rest = .000548579909*C*C
    energy = (np.hypot(mag*C,rest)-rest)*AMU*6.24150907e12
    with h5py.File(out/'interpolation.h5') as f:
        en, ang, z, profiles = [f[k][:] for k in ('energies','angles','depths','profiles')]
    # Integration and bilinear interpolation commute. Integrate the 100 basis
    # profiles once on the very same depth nodes used by the production solver.
    profiles_grid = np.array([[np.interp(depths*1000,z,profile) for profile in slab] for slab in profiles])
    table = trapezoid(profiles_grid, x=depths, axis=2)*1.602176634e-10
    samples = np.column_stack((np.clip(energy,en[0],en[-1]), np.clip(angle,ang[0],ang[-1])))
    per_marker = weight*RegularGridInterpolator((en,ang),table)(samples)
    n = len(first_crossing)
    total = np.bincount(cell,weights=per_marker,minlength=n)
    before = loss <= first_crossing[cell]
    prior = np.bincount(cell[before],weights=per_marker[before],minlength=n)
    selected = np.isfinite(first_crossing)
    ratio = np.ones(n)
    ratio[selected] = prior[selected]/total[selected]
    # Include only the steps of each marker pulse actually applied through
    # the native, end-of-step threshold sample. Use the same right-endpoint
    # activity mask as Solver::solve, including both ends of the pulse.
    crossing_idx = np.searchsorted(times, first_crossing[cell])
    stop = np.clip(crossing_idx + 1, left, right)
    elapsed = times[stop-1]-times[left-1]
    active_duration = times[right-1]-times[left-1]
    if layered:
        elapsed = np.clip(np.nan_to_num(first_crossing[cell]-loss, nan=0.), 0., duration)
        active_duration = np.clip(np.minimum(times[-1], loss+duration)-np.maximum(times[0],loss),0.,duration)
    deposited_by_melt = np.bincount(cell,weights=per_marker*(elapsed/duration),minlength=n)
    full_applied = np.bincount(cell,weights=per_marker*(active_duration/duration),minlength=n)
    kinetic = (np.hypot(mag*C,rest)-rest)*AMU*weight
    kinetic_total = np.bincount(cell,weights=kinetic,minlength=n)
    kinetic_arrived = np.bincount(cell[before],weights=kinetic[before],minlength=n)
    incident_pct, applied_pct, native_pct = (np.full(n,np.nan) for _ in range(3))
    incident_pct[selected] = 100*kinetic_arrived[selected]/kinetic_total[selected]
    applied_pct[selected] = 100*deposited_by_melt[selected]/full_applied[selected]
    native_pct[selected] = 100*ratio[selected]
    assert np.all(applied_pct[selected] <= native_pct[selected]+1e-7)
    for percentage in (incident_pct,applied_pct,native_pct):
        assert np.all((percentage[selected]>=0)&(percentage[selected]<=100+1e-7))
    # Directly replay the C++ right-endpoint source mask for a few faces.
    ranked = np.flatnonzero(selected)
    ranked = ranked[np.argsort(first_crossing[ranked])]
    for face in np.unique(ranked[[0,len(ranked)//2,-1]]) if len(ranked) else []:
        on_face = cell==face
        arrivals = loss[on_face]
        end = arrivals+duration
        steps = times[1:,None]
        active = (steps>=arrivals)&(steps<=end)
        if layered:
            overlaps = np.maximum(0., np.minimum(steps,end)-np.maximum(times[:-1,None],arrivals))
            released = (overlaps @ per_marker[on_face])/duration
        else:
            released = np.diff(times)*(active @ per_marker[on_face])/duration
        replay = 100*released[times[1:]<=first_crossing[face]].sum()/released.sum()
        np.testing.assert_allclose(replay,applied_pct[face],atol=1e-9)
    percentages = dict(incident_energy_at_melt_pct=incident_pct, applied_deposition_at_melt_pct=applied_pct)
    percentages['profile_energy_arrived_at_melt_pct' if layered else 'firewall_arrival_at_melt_pct'] = native_pct
    if layered:
        ratio[selected] = applied_pct[selected]/100
    return total, ratio, kinetic_total, percentages


def add_sensitivity_fields(data, checks):
    index = {int(v): i for i, v in enumerate(data['vtk_cell_id'])}
    n = len(data['vtk_cell_id'])
    tested = np.zeros(n, dtype=np.int32)
    refined = np.full(n, np.nan)
    with (checks/'resolution.csv').open() as f:
        for row in csv.DictReader(f):
            i = index[int(row['vtk_cell_id'])]
            tested[i] = 1
            refined[i] = float(row['refined_first_melt_s'] or 'nan')
    omitted = np.zeros(n, dtype=np.int32)
    revised = data['first_melt_s'].copy()
    with (checks/'low_energy_cells.csv').open() as f:
        for row in csv.DictReader(f):
            i = index[int(row['vtk_cell_id'])]
            omitted[i] = int(row['excluded_markers'])
            revised[i] = float(row['first_melt_s_excluding_below_0p5_MeV'] or 'nan')
    data.update(refinement_tested=tested, refined_first_melt_s=refined,
                markers_below_0p5_MeV=omitted, first_melt_s_excluding_below_0p5_MeV=revised)


def plot(out, polygons, fluence, first_us, areas, time_us, surface, timeline, ids, earliest, label=None):
    melted = np.isfinite(first_us)
    fig = plt.figure(figsize=(12.7, 6.2), layout='constrained')
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.45])
    maps = [fig.add_subplot(grid[:, j]) for j in range(2)]
    def paint(ax, polys, values, **style):
        coll = PolyCollection(polys, array=values, edgecolors='none', rasterized=True, **style)
        ax.add_collection(coll)
        return coll
    energy = paint(maps[0], polygons, fluence, cmap='inferno', norm=LogNorm(vmin=.01, vmax=max(fluence)))
    for ax in maps:
        ax.autoscale_view()
        ax.set_aspect('equal')
        ax.set_xlabel('Local x (m)')
        ax.set_ylabel('Local y (m)')
    maps[0].set_title('Incident kinetic energy')
    fig.colorbar(energy, ax=maps[0], location='bottom', label='Fluence (MJ/m²) · log scale', shrink=.85)
    maps[1].add_collection(PolyCollection(polygons, facecolor='#d6dbe0', edgecolor='none'))
    if melted.any():
        melt = paint(maps[1], polygons[melted], first_us[melted], cmap='viridis')
        fig.colorbar(melt, ax=maps[1], location='bottom', label='µs after first recorded strike', shrink=.85)
    maps[1].set(xlim=maps[0].get_xlim(), ylim=maps[0].get_ylim(), title='Surface reaches 3,695 K')
    ax = fig.add_subplot(grid[0, 2])
    first = int(np.flatnonzero(timeline[earliest])[0]) if melted.any() else np.argmax(surface[earliest])
    end = min(first+1,len(time_us))
    ax.plot(time_us[:end], surface[earliest,:end], lw=2, color='#b33632')
    ax.axhline(TM, color='#535e6b', linestyle='--', lw=1)
    ax.set(title=f'First crossing · VTK cell {ids[earliest]}', xlabel='Time since first strike (µs)', ylabel='Surface temperature (K)')
    ax = fig.add_subplot(grid[1, 2])
    if melted.any():
        order = np.argsort(first_us[melted])
        t = np.r_[0,first_us[melted][order]]
        a = np.r_[0,np.cumsum(areas[melted][order])]
        ax.step(t, a, where='post', lw=2, color='#006960')
    ax.set(title='Area that has reached 3,695 K', xlabel='Time since first strike (µs)', ylabel='Cumulative area (m²)')
    fig.suptitle(label or 'DEMO tungsten tile  |  JOREK strikes and FIREWALL surface response', fontsize=15)
    fig.savefig(out/'wall_load_and_melt.png', dpi=190)
    plt.close(fig)


def plot_loading(out, polygons, ids, fields, first_us, label=None):
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch
    reached = np.isfinite(first_us)
    fig, axes = plt.subplots(1,3,figsize=(12,6.6),layout='constrained',sharex=True,sharey=True)
    titles = ['Incident kinetic energy arrived','Deposition applied by solver','FIREWALL arrival diagnostic']
    keys = ['incident_energy_at_melt_pct','applied_deposition_at_melt_pct','firewall_arrival_at_melt_pct']
    if 'profile_energy_arrived_at_melt_pct' in fields:
        keys[-1] = 'profile_energy_arrived_at_melt_pct'
        titles[-1] = 'Profile energy of arrived markers'
    for ax, title, key in zip(axes,titles,keys):
        collection = PolyCollection(polygons[reached]*1000, array=fields[key][ids[reached]],
                                    cmap='viridis',norm=Normalize(0,100),edgecolors='none',antialiaseds=False)
        ax.add_collection(PolyCollection(polygons[~reached]*1000,facecolor='#dedede',edgecolors='none',
                                         antialiaseds=False))
        ax.add_collection(collection)
        ax.autoscale_view()
        ax.set(aspect='equal',xlabel='Local x (mm)',title=title)
    axes[0].set_ylabel('Local y (mm)')
    axes[0].legend(handles=[Patch(facecolor='#dedede',label='Struck, below melt')],loc='upper left',
                   fontsize=8,frameon=False)
    fig.colorbar(collection,ax=axes,location='bottom',shrink=.72,pad=.04,
                 label='Percentage of that triangle’s own full-event energy budget')
    fig.suptitle((label + '\n' if label else '') + 'Loading at the first surface sample reaching 3,695 K')
    fig.savefig(out/'loading_at_melt.png',dpi=200)
    plt.close(fig)


def main(args):
    out = args.out
    g = np.load(out/'geometry.npz')
    info = json.loads((out/'input_summary.json').read_text())
    count, area, center = (g[k] for k in ['count','area','center'])
    with h5py.File(out/'wall.h5') as f:
        mapping = f['physical_cell_id'][:]
    with h5py.File(out/'results.h5') as f:
        layered = 'w_thickness_m' in f
        if layered:
            thickness = f['w_thickness_m'][:]
            assert np.all(thickness==thickness[0])
            over_limit = f['eurofer_over_873K_time_s'][:]
        native = f['wall_ids'][:].astype(int)
        ids = mapping[native]
        times = f['times'][:]
        surface = f['surf_temp'][:]
        fraction = f['energy_fraction'][:]
        full_id = int(info['top_fluence_firewall_id'])
        depths = f['full_profiles/depths'][:]
        h = f['full_profiles/'+str(full_id)]
        profile = h[:]
        tungsten_profile = profile[:,depths <= thickness[0]] if layered else profile
        in_depth = (tungsten_profile>=TM).any(axis=1)
        first_depth_index = np.flatnonzero(in_depth)
        depth_event = None
        if len(first_depth_index):
            k = first_depth_index[0]
            depth_event = dict(vtk_cell_id=int(g['representative_id'][mapping[full_id]]), first_any_depth_s=times[k],
                               hottest_depth_at_first_crossing_mm=1000*depths[tungsten_profile[k].argmax()])
        np.testing.assert_allclose(profile[:,0], surface[native==full_id][0], rtol=0, atol=0)
    assert np.array_equal(ids,np.flatnonzero(count)) and np.isfinite(surface).all()
    params = dict(line.split('#')[0].strip().split(': ') for line in args.config.read_text().splitlines()
                  if line.split('#')[0].strip())
    duration = float(params['t_dep'])
    assert (np.diff(times)>0).all() and times[0]<info['first_s'] and times[-1]>info['last_s']+duration
    assert np.all(surface[:,0]==surface[0,0]) and np.isfinite(fraction).all()
    # Check the native endpoint mask integrates every marker's one-microsecond pulse.
    with h5py.File(out/'particles.h5') as f:
        t_loss = f['groups/001/t_loss'][:]
    left = np.searchsorted(times,t_loss,'left')
    right = np.searchsorted(times,t_loss+duration,'right')
    n_active = right-left
    pulse_error = np.max(abs((times[right-1]-times[left-1])/duration-1))
    if layered:
        left = np.searchsorted(times,t_loss,'right')
        right = np.searchsorted(times,t_loss+duration,'left')+1
        n_active = right-left
        pulse_error = np.max(np.abs((np.minimum(t_loss+duration,times[-1])-np.maximum(t_loss,times[0]))/duration-1))
        assert thickness[0] == float(params['w_thickness_m'])
    if pulse_error > 1e-6:
        raise ValueError(f'Time grid represents some marker pulse energies inaccurately (max relative error {pulse_error:g})')
    threshold = surface>=TM
    reached = threshold.any(axis=1)
    which = np.flatnonzero(reached)
    step = threshold[which].argmax(axis=1)
    assert (step>0).all()
    high = times[step]
    low = times[step-1]
    elapsed = (high-info['first_s'])*1e6
    early = which[high.argmin()] if len(which) else surface.max(axis=1).argmax()
    previous = surface[which, step-1]
    interp = low+(high-low)*(TM-previous)/(surface[which,step]-previous)
    grid = read_wall(out/'physical_wall.vtk')
    _, triangles, _, _, _ = geometry(grid)
    n = len(area)
    def fill(index, values, default=np.nan):
        a = np.full(n,default,dtype=float)
        a[index]=values
        return a
    vtk_ids = g['representative_id']
    fluence = g['incident_J']/area/1e6
    data = dict(vtk_cell_id=vtk_ids, paired_vtk_id=g['paired_id'], physical_cell_id=np.arange(n), firewall_id=fill(ids,native,-1).astype(int),
                marker_count=count, area_m2=area, center_x_m=center[:,0],
                center_y_m=center[:,1],center_z_m=center[:,2],incident_J=g['incident_J'],
                incident_fluence_MJ_m2=fluence,
                surface_reached_3695K=fill(ids,reached,0).astype(int),
                last_below_s=fill(ids[which],low), first_melt_s=fill(ids[which],high),
                first_melt_us_since_first_strike=fill(ids[which],elapsed),
                linear_melt_estimate_s=fill(ids[which],interp),
                peak_surface_K=fill(ids,surface.max(axis=1),surface[0,0]),
                final_surface_K=fill(ids,surface[:,-1],surface[0,0]),
                energy_fraction=fill(ids,fraction))
    budget, ratio, kinetic_check, pct = deposition_budget(
        out, depths, triangles, mapping, data['first_melt_s'], times,left,right,duration,layered)
    np.testing.assert_allclose(kinetic_check,g['incident_J'],rtol=1e-10,atol=1e-11)
    data.update(pct)
    np.testing.assert_allclose(ratio[ids],fraction,rtol=1e-8,atol=1e-9)
    data['profile_deposited_J'] = budget
    label = None
    if layered:
        label = f'DEMO limiter · {thickness[0]*1000:g} mm W on EUROFER97'
        data['eurofer_over_873K_time_s'] = fill(ids,over_limit)
        data['w_thickness_m'] = np.full(n,thickness[0])
    elif args.checks is not None:
        add_sensitivity_fields(data, args.checks)
    with (out/'element_results.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(data.keys())
        for row in zip(*data.values()):
            writer.writerow(['' if np.isnan(v) else v for v in row])
    for key, values in data.items():
        array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName(key)
        grid.GetCellData().AddArray(array)
    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileTypeToBinary()
    writer.SetFileName(str(out/'tile_firewall.vtk'))
    writer.SetInputData(grid)
    assert writer.Write()==1
    saved = read_wall(out/'tile_firewall.vtk')
    assert saved.GetNumberOfCells()==len(count)
    for key, values in data.items():
        np.testing.assert_array_equal(vtk_to_numpy(saved.GetCellData().GetArray(key)), values)
    local_faces = (triangles[ids]-g['translation'])@g['rotation']
    plot_loading(out,local_faces[:,:,:2],ids,pct,data['first_melt_us_since_first_strike'][ids],label)
    plot(out, local_faces[:,:,:2], fluence[ids], data['first_melt_us_since_first_strike'][ids],
         area[ids], (times-info['first_s'])*1e6, surface, threshold, vtk_ids[ids], early,label)
    summary=dict(hit_cells=len(ids), no_strikes=int((count==0).sum()), crossed=len(which),
                 hit_below_threshold=int((~reached).sum()), crossed_area_m2=area[ids[which]].sum(),
                 hit_area_m2=area[ids].sum(),mesh_area_m2=area.sum(),initial_K=surface[0,0],
                 profile_deposited_J=budget.sum(),max_energy_fraction_check_error=np.max(abs(ratio[ids]-fraction)),
                 example_depth_profile=depth_event, time_steps=len(times)-1,run_end_s=times[-1],pulse_steps_range=[int(n_active.min()),int(n_active.max())],max_relative_pulse_duration_error=pulse_error,
                 last_first_crossing_s=float(high.max()) if len(high) else None,
                 earliest_vtk_id=int(vtk_ids[ids[early]]) if len(which) else None,
                 earliest_s=float(high.min()) if len(high) else None,
                 earliest_us=float(elapsed.min()) if len(high) else None,
                 earliest_bracket_s=[float(low.min()),float(high.min())] if len(high) else None,
                 earliest_vtk_centroid_m=center[ids[early]].tolist() if len(which) else None,
                 earliest_firewall_id=int(native[early]) if len(which) else None,
                 first_crossings_after_last_pulse=int((high>info['last_s']+duration).sum()),
                 max_fluence_cell_crossing_s=float(data['first_melt_s'][np.argmax(fluence)]),
                 at_melt_percentiles={k: dict(zip(('min','q25','median','q75','max'),
                     np.nanpercentile(v,[0,25,50,75,100]).tolist())) for k,v in pct.items()})
    if layered:
        summary.update(w_thickness_m=float(thickness[0]), eurofer_over_873K_count=int(np.isfinite(over_limit).sum()),
                       eurofer_over_873K_before_or_at_W_melt_count=int(np.sum(over_limit<=np.where(reached, data['first_melt_s'][ids], np.inf))))
    (out/'thermal_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--checks',type=Path,help='Optional historical homogeneous-W sensitivity results')
    parser.add_argument('--config',type=Path,required=True)
    main(parser.parse_args())
