"""Static scientific figures from completed revision experiments."""
import argparse
from pathlib import Path
import os

_PROJECT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(_PROJECT / 'tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(_PROJECT / 'tmp/cache'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.artifacts import ROOT
from .run import DEFAULT, directory, verify

OUT = ROOT / 'docs/paper/agers_revision_20261022/figures'
BENCH = ROOT / 'results/agers_revision/20261022_historical_repeated_latency_v1'
CHUNKS = ROOT / 'results/agers_revision/20261022_cpu_window_chunks_v1'
BLUE, GREEN = '#1660a5', '#177c57'


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelsize': 8, 'axes.titlesize': 9,
                         'legend.fontsize': 7, 'savefig.dpi': 300})
    OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def latency():
    if not (BENCH / 'complete.json').exists() or not (CHUNKS / 'complete.json').exists():
        raise RuntimeError('Latency figures require both complete experiments')
    frame = pd.read_csv(BENCH / 'measurements.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.45), sharey=True)
    for ax, threads in zip(axes, [1, 4]):
        for name, color, label in [('cnn_pipeline_ms', BLUE, 'CNN ensemble'), ('rf_pipeline_ms', GREEN, 'RF ensemble')]:
            values = np.sort(frame[frame.cnn_threads.eq(threads)][name])
            ax.step(values, np.arange(1, len(values)+1)/len(values), where='post', color=color, label=label, lw=1.5)
        ax.axhline(.95, color='#777777', ls=':', lw=.8)
        ax.set(xscale='log', xlabel='Pipeline time per record (ms)', title=f'CNN: {threads} thread'+('' if threads==1 else 's'))
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Cumulative fraction')
    axes[1].legend(loc='lower right', frameon=False)
    fig.suptitle('Historical deployment: 59 records, 10 repetitions per record; RF: one job', fontsize=8)
    fig.tight_layout()
    save(fig, 'historical_repeated_latency.png')

    frame = pd.read_csv(CHUNKS / 'measurements.csv')
    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    for chunk, color, ls in [(4, BLUE, '-'), (8, GREEN, '--'), (16, '#b45519', '-.')]:
        values = np.sort(frame[frame.chunk.eq(chunk)].pipeline_ms)
        ax.step(values, np.arange(1, len(values)+1)/len(values), where='post',
                label=f'{chunk} windows/chunk', color=color, ls=ls, lw=1.3)
    ax.axhline(.95, color='#777777', ls=':', lw=.8)
    ax.set(xscale='log', xlabel='CNN pipeline time per record (ms)', ylabel='Cumulative fraction',
           title='Inference chunk experiment, frozen CNNs')
    ax.legend(loc='lower right', frameon=False); ax.grid(alpha=.15)
    fig.tight_layout(); save(fig, 'historical_chunk_latency.png')


def nested(run):
    verify(run)
    if not (run / 'reports/complete.json').exists():
        raise RuntimeError('Nested figures are locked until all outer folds complete')
    frame = pd.read_csv(run / 'reports/outer_oof.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, family, title in zip(axes, ['cnn', 'rf'], ['1D CNN ensemble', 'Random Forest ensemble']):
        cm = confusion_matrix(frame.true_label, frame[f'{family}_probability_RVOT']>.5, labels=[0,1])
        fractions = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(fractions, vmin=0, vmax=1, cmap='Blues' if family=='cnn' else 'Greens')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i,j]}\n({100*fractions[i,j]:.1f}%)', ha='center', va='center',
                        color='white' if fractions[i,j]>.6 else '#111111')
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=['LVOT','RVOT'], yticklabels=['LVOT','RVOT'],
               xlabel='Predicted origin', ylabel='Source origin', title=title)
        ax.spines[['top','right','bottom','left']].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle('Nested outer OOF predictions: one ensemble prediction per patient', fontsize=9)
    fig.tight_layout(); save(fig, 'nested_oof_confusion.png')

    folds = pd.read_csv(run / 'reports/fold_metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65))
    for ax, metric, title in zip(axes, ['macro_f1','sensitivity_LVOT'], ['Macro-F1','LVOT sensitivity']):
        pivot = folds.pivot(index='outer_fold', columns='model', values=metric)
        for f, row in pivot.iterrows():
            ax.plot([0,1], [row.rf,row.cnn], '-', color='#9daab7', lw=.8, alpha=.8)
        ax.scatter(np.zeros(len(pivot)),pivot.rf,color=GREEN,s=22,label='RF')
        ax.scatter(np.ones(len(pivot)),pivot.cnn,color=BLUE,s=22,label='CNN')
        ax.set(xticks=[0,1],xticklabels=['RF','CNN'],ylabel=title,xlim=(-.3,1.3),ylim=(0,1.04))
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('Matched outer folds; lines connect the same held-out patients',fontsize=9)
    fig.tight_layout(); save(fig, 'nested_fold_pairs.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latency-only', action='store_true')
    parser.add_argument('--run-id', default=DEFAULT)
    args = parser.parse_args(); style(); latency()
    if not args.latency_only:
        nested(directory(args.run_id))
    print(f'Figures saved in {OUT}', flush=True)


if __name__ == '__main__':
    main()
