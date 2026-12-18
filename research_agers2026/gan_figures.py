"""Static, reproducible training/QC diagnostics; no outer-test score selection."""
import argparse
import os
from pathlib import Path
from src.artifacts import ROOT, read_json
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'tmp/cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import gan
from .run import directory


def make(run, case):
    folder = run / case
    gan.check_files(folder, read_json(folder / 'quality.json'))
    history = pd.read_csv(folder / 'history.csv')
    distances = pd.read_csv(folder / 'feature_distances.csv')
    quality = read_json(folder / 'quality.json')
    output = ROOT / 'docs/paper/agers_gan_revision_20261023/figures'
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 220, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={'width_ratios':[1.2,1]})
    palette = ['#2463a6','#d77625','#218a69','#8654a6']
    for key, color in zip(['amplitude','roughness','correlation','spectrum'], palette):
        axes[0].plot(history.epoch, history[f'fidelity_{key}'], label=key.capitalize(),color=color,lw=1.6)
    axes[0].set(xlabel='Completed training epoch',ylabel='Fidelity loss',title='(a) Fixed 100-epoch GAN training')
    axes[0].grid(axis='y',alpha=.2); axes[0].legend(frameon=False,fontsize=8)
    families = ['amplitude','roughness','correlation','spectrum','limb_residual']
    matrix = np.array([[1-distances[(distances.label==c)&(distances.family==f)].passed.mean()
                        for f in families] for c in range(3)])
    threshold = gan.recipe()['quality_gate']['max_failed_feature_fraction_per_family_and_class']
    colors = np.where(matrix<=threshold, '#e1f0e9','#f8d9d8')
    for c in range(3):
        for j in range(5):
            axes[1].add_patch(plt.Rectangle((j-.5,c-.5),1,1,fc=colors[c,j],ec='white',lw=2))
            axes[1].text(j,c,f'{matrix[c,j]:.0%}',ha='center',va='center',fontsize=10)
    axes[1].set(xlim=(-.5,4.5),ylim=(2.5,-.5),title='(b) Individual feature failure fractions')
    axes[1].set_xticks(range(5),['Amplitude','Roughness','Correlation','Spectrum','Limb\nrelations'],rotation=35,ha='right')
    axes[1].set_yticks(range(3),['LVOT','RVOT cusp','RVOT other'])
    axes[1].tick_params(length=0)
    for spine in axes[1].spines.values(): spine.set_visible(False)
    state = 'PASS' if quality['passed'] else 'FAIL'
    parts = case.split('/')
    outer = parts[0].split('_')[-1]
    scope = ('inner training partition ' + parts[-1].split('_')[-1]) if parts[-1].startswith('inner_') else 'outer training refit'
    fig.suptitle(f'Outer fold {outer}, {scope}: engineering quality screen {state}',fontsize=11,fontweight='bold',y=1.01)
    fig.text(.5,-.05,f'Family gate: at most {threshold:.0%} failed features per condition. '
             'Fit/reference patients are training-partition-only; clinical validity is not established.',
             ha='center',fontsize=8)
    fig.tight_layout(w_pad=2)
    target = output / (case.replace('/','_') + '_quality.png')
    fig.savefig(target,bbox_inches='tight'); plt.close(fig)
    print(target)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default=gan.DEFAULT)
    parser.add_argument('--case',default='outer_1/gan/inner_1')
    args=parser.parse_args();make(directory(args.run_id),args.case)
