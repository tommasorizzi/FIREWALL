"""Build the two-layer DEMO report from the two completed, paired-face runs."""
import argparse
from pathlib import Path
import json
import textwrap

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from prepare import geometry, read_wall
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path, help="Directory holding the two run folders")
ROOT = parser.parse_args().out
dirs = [ROOT/'run_EUROFER_W_0p5', ROOT/'run_EUROFER_W_2']
names = ['0.5 mm W', '2 mm W']
summaries = [json.loads((d/'thermal_summary.json').read_text()) for d in dirs]
inputs = json.loads((dirs[0]/'input_summary.json').read_text())
tables = [pd.read_csv(d/'element_results.csv') for d in dirs]
for col in ['physical_cell_id', 'vtk_cell_id', 'paired_vtk_id', 'marker_count', 'incident_J',
            'area_m2','profile_deposited_J']:
    np.testing.assert_array_equal(tables[0][col],tables[1][col])
assert len(tables[0]) == inputs['cells'] and tables[0].marker_count.sum() == inputs['marker_count']
assert np.isclose(tables[0].incident_J.sum(), inputs['incident_J'])

def page(title, subtitle=''):
    fig = plt.figure(figsize=(12,8.5),facecolor='white')
    fig.text(.055,.94,title,fontsize=23,color='#173646',weight='bold',va='top')
    fig.text(.055,.878,subtitle,fontsize=12,color='#426370',va='top')
    return fig

def paragraph(fig,y,words):
    fig.text(.055,y,textwrap.fill(words,114),fontsize=12,linespacing=1.48,va='top')

def illustration(pdf, title, subtitle, path, caption):
    fig = page(title,subtitle)
    ax = fig.add_axes([.035,.13,.93,.68])
    ax.imshow(plt.imread(path)); ax.axis('off')
    fig.text(.055,.082,textwrap.fill(caption,140),fontsize=10.6,va='top')
    pdf.savefig(fig); plt.close(fig)

masks = [t.surface_reached_3695K.astype(bool) for t in tables]
common = masks[0]&masks[1]
delta = (tables[0].first_melt_s-tables[1].first_melt_s)[common]*1e6
with PdfPages(ROOT/'DEMO_W_EUROFER_results.pdf') as pdf:
    fig = page('DEMO limiter surface melting', 'Paired JOREK impacts · FIREWALL layered heat solver · W armour on EUROFER97')
    paragraph(fig,.815, f"The paired mesh has {inputs['cells']:,} physical faces. The same {inputs['marker_count']:,} JOREK strikes land on {inputs['struck_cells']:,} triangles in each run, delivering {inputs['incident_J']/1e6:.4f} MJ of incident kinetic energy. Both runs use the same depth-dependent deposition source.")
    rows = [('Struck area (m²)',[f"{s['hit_area_m2']:.5f}" for s in summaries]),
            ('Surface reached 3695 K (triangles)',[f"{s['crossed']:,}" for s in summaries]),
            ('Area reaching onset (m²)',[f"{s['crossed_area_m2']:.5f}" for s in summaries]),
            ('Fraction of struck area reaching onset',[f"{100*s['crossed_area_m2']/s['hit_area_m2']:.2f}%" for s in summaries]),
            ('First onset after first strike (µs)',[f"{s['earliest_us']:.2f}" for s in summaries]),
            ('Earliest representative VTK ID',[str(s['earliest_vtk_id']) for s in summaries]),
            ('Full profile deposition (MJ)',[f"{s['profile_deposited_J']/1e6:.4f}" for s in summaries]),
            ('Median deposited load applied at onset',[f"{s['at_melt_percentiles']['applied_deposition_at_melt_pct']['median']:.2f}%" for s in summaries])]
    ax=fig.add_axes([.055,.305,.89,.38]); ax.axis('off')
    tab=ax.table(cellText=[[label,*vals] for label,vals in rows],colLabels=['Quantity',*names],cellLoc='left',colLoc='left',colWidths=[.56,.22,.22],bbox=[0,0,1,1])
    tab.auto_set_font_size(False); tab.set_fontsize(11)
    for (i,j),c in tab.get_celld().items():
        c.set_edgecolor('white'); c.set_facecolor('#dcebf0' if i==0 else '#f1f5f6' if i%2 else 'white')
    paragraph(fig,.24,f"{common.sum():,} triangles reach threshold in both runs. {int((masks[0]&~masks[1]).sum())} reach it only with 0.5 mm W and {int((masks[1]&~masks[0]).sum())} only with 2 mm W. On shared crossings the median time difference (thin minus thick) is {np.median(delta):+.2f} µs, with a maximum absolute difference of {np.abs(delta).max():.2f} µs.")
    pdf.savefig(fig);plt.close(fig)

    illustration(pdf,'Incident loading on the paired mesh','Common input for both thicknesses',dirs[0]/'footprint_comparison.png',
                 'The two entries in a verified pair carry parts of the same physical-face load. Pooling their markers removes the alternating low-fluence artefact. The XY histogram provides an independent projected-area check.')
    for d,name in zip(dirs,names):
        illustration(pdf,f'{name} on EUROFER97 · surface response','Time is measured from the first recorded JOREK strike on the tile.',d/'wall_load_and_melt.png',
                     'The grey struck triangles stay below threshold. White is outside the struck set. The cumulative area counts each triangle once, at its first surface sample reaching 3695 K.')
        illustration(pdf,f'{name} on EUROFER97 · loading at melt onset','Each percentage uses the full-event loading of that individual triangle.',d/'loading_at_melt.png',
                     'Left: incident kinetic energy carried by markers that have arrived. Centre: deposited energy applied through the first threshold sample, including partial marker pulses. Right: full profile energy assigned to markers that have arrived.')
    fig=page('Temperature at the W–EUROFER bond','Highest bond temperature through the first W surface melt sample, or through the end of the run if the surface stays solid.')
    geometry_data=np.load(dirs[0]/'geometry.npz')
    _,triangles,_,_,_=geometry(read_wall(dirs[0]/'physical_wall.vtk'))
    hit=tables[0].marker_count.to_numpy()>0
    xy=((triangles[hit]-geometry_data['translation'])@geometry_data['rotation'])[:,:,:2]*1000
    peak_bonds=[]
    for d,table in zip(dirs,tables):
        with h5py.File(d/'results.h5') as f:
            np.testing.assert_array_equal(f['wall_ids'][:],table.firewall_id.to_numpy()[hit])
            stop=table.first_melt_s.to_numpy()[hit]
            valid=f['times'][:][None,:]<=np.nan_to_num(stop,nan=np.inf)[:,None]
            peak_bonds.append(np.max(np.where(valid,f['interface_temperature_K'][:],-np.inf),axis=1))
    norm=Normalize(300,100*np.ceil(np.max(peak_bonds)/100))
    for j,(name,peaks) in enumerate(zip(names,peak_bonds)):
        ax=fig.add_axes([.08+.48*j,.27,.39,.51])
        tiles=PolyCollection(xy,array=peaks,norm=norm,cmap='inferno',edgecolors='none',rasterized=True)
        ax.add_collection(tiles); ax.autoscale_view()
        ax.set(aspect='equal',title=f'{name} · maximum {peaks.max():,.0f} K',xlabel='Local x (mm)',ylabel='Local y (mm)')
    fig.colorbar(tiles,cax=fig.add_axes([.29,.17,.42,.023]),orientation='horizontal',label='Peak bond temperature (K)')
    fig.text(.055,.06,'The bond temperature is reconstructed between the two depth nodes that bracket the material interface.',fontsize=11)
    pdf.savefig(fig);plt.close(fig)

    fig=page('Thermal model and interpretation','Boundary conditions, source assumptions and numerical checks')
    blocks=[
        ('Wall and boundary conditions','The 24 mm column starts at 300 K with insulated ends. The W thickness is uniform within each run. Each depth column exchanges heat across a perfect W–EUROFER97 bond and evolves independently of its neighbours.'),
        ('Grid and timing','Nominal depth spacing is 5 µm over the first 0.4 mm and 100 µm deeper in the wall. The calculation uses 0.5 µs steps during the impacts and 50 µs steps during cooling, with a shortened final step. Each marker delivers a rectangular 1 µs pulse from its arrival. The end time is 0.277600 s.'),
        ('Deposition source','Both cases use the released tungsten GEANT4 deposition lookup throughout the column. This comparison therefore isolates the thermal effect of W thickness. Layer-specific electron transport would require deposition profiles calculated for the actual W–EUROFER stack. Energies and angles outside the lookup are clipped to its endpoints.'),
        ('Melting and material limits',f'Surface onset is the first saved sample at or above 3695 K. FIREWALL omits latent heat and melt motion, so post-onset temperatures are numerical diagnostics. EUROFER conductivity and heat capacity are held at their 873.15 K table endpoints above that temperature. Through the first W onset sample, or through the end for non-crossing faces, {summaries[0]["eurofer_over_873K_before_or_at_W_melt_count"]} and {summaries[1]["eurofer_over_873K_before_or_at_W_melt_count"]} triangles exceed that limit for 0.5 and 2 mm W, respectively.'),
        ('Independent checks','Both cases preserve the same marker counts, per-face incident energy and deposited-energy budget. The marker-pulse reconstruction is checked against the native applied fraction. The layered solver includes a floating-point roundoff allowance in its temperature convergence check.')]
    y=.81
    for heading,body in blocks:
        fig.text(.055,y,heading,color='#245f71',fontsize=14,weight='bold',va='top')
        lines=textwrap.wrap(body,128)
        fig.text(.055,y-.036,'\n'.join(lines),fontsize=10.8,va='top',linespacing=1.35)
        y-=.053+.024*len(lines)
    pdf.savefig(fig);plt.close(fig)
