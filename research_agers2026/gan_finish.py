"""Monitor the already-running frozen experiment and audit/report its actual exit.

No training, model selection, retries, external messages, or website changes.
"""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
import pandas as pd
from src.artifacts import ROOT, read_json, write_json
from . import gan
from .run import directory


def now(): return datetime.now(ZoneInfo('Asia/Jakarta')).isoformat(timespec='seconds')


def snapshot(run):
    quality = list(run.glob('outer_*/gan/*/quality.json'))
    cnn = list(run.glob('outer_*/inner/cnn_gan/*/*/complete.json')) + list(run.glob('outer_*/refit/cnn_gan/*/complete.json'))
    current = read_json(run / 'progress.json') if (run / 'progress.json').exists() else {}
    history = run / current.get('case', '') / 'history.csv'
    epochs = len(pd.read_csv(history)) if history.is_file() else None
    return {'updated_at': now(), 'GAN_trained':len(list(run.glob('outer_*/gan/*/trained.json'))),
            'GAN_QC_passed': sum(read_json(p)['passed'] for p in quality),
            'CNN_fits_complete':len(cnn), 'outer_folds_complete':len(list(run.glob('outer_*/test_predictions.csv'))),
            'current':current, 'current_completed_epochs':epochs,
            'all_scores_complete':(run / 'reports/complete.json').exists(),
            'stopped_quality':(run / 'stopped_quality.json').exists()}


def write_status(run, status, state):
    write_json(run / 'completion_watch/status.json', {**status, 'state':state})
    document = ROOT / 'docs/revisi/STATUS_VALIDASI_GAN_20261023.md'
    pending = 'Belum ada skor CNN+GAN final. Skor utama menunggu seluruh fold dan audit.'
    if state == 'complete_audited': pending = 'Hasil lengkap dan audit tersedia dalam `HASIL_GAN_AGERS_20261023.md`.'
    if state.startswith('stopped'): pending = 'Proses berhenti. Diagnosis tercatat pada laporan; skor CNN+GAN tidak diisi dari hasil parsial.'
    document.write_text(f'''# Status validasi CNN dengan GAN

Diperbarui: {status['updated_at']}. Status: **{state}**.

| Tahap | Selesai | Rencana |
| --- | ---: | ---: |
| Pelatihan GAN | {status['GAN_trained']} | 20 |
| GAN lulus kualitas | {status['GAN_QC_passed']} | 20 |
| Pelatihan CNN | {status['CNN_fits_complete']} | 70 |
| Fold uji luar | {status['outer_folds_complete']} | 5 |

Tahap saat ini: `{status['current'].get('stage','')}`; lingkup `{status['current'].get('case','')}`; epoch lengkap pada lingkup aktif: {status['current_completed_epochs']}.

{pending}

Seluruh 334 pasien masuk evaluasi classifier. Pool GAN sebanyak 295 pasien memiliki tiga kondisi anatomis; 39 RVOT dengan sublokasi kosong dikecualikan hanya dari GAN. Generator baru dipisahkan menurut pasien pelatihan masing-masing split. Eksperimen merupakan evaluasi internal lanjutan setelah baseline diperiksa.

Run: `results/agers_revision/{run.name}/`. Log: `execution.log`. Pemantau hanya membaca kemajuan, menjalankan audit sesudah pelatihan, dan menulis laporan; tidak memilih model atau mengubah protokol. Website dan PDF historis belum diganti.
''')


def training_active(run):
    with (run / '.training.lock').open('a+') as stream:
        try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return True
        fcntl.flock(stream, fcntl.LOCK_UN)
    return False


def result_document(run, state, error=None):
    rows = ['# Hasil validasi lanjutan CNN dengan GAN', '', f'Diperbarui: {now()}. Status: **{state}**.', '']
    if state == 'complete_audited':
        table = pd.read_csv(run / 'reports/metrics.csv')
        group = table[table.subset.eq('all')].set_index('model')
        rows += ['Seluruh 334 pasien memiliki tepat satu prediksi OOF. Semua 20 GAN lulus pemeriksaan kualitas, 70 fit CNN selesai, dan audit independen termasuk perhitungan ulang prediksi di CPU lulus.', '',
                 '| Metrik | CNN tanpa GAN | CNN dengan GAN | Random Forest |', '| --- | ---: | ---: | ---: |']
        for label, key in [('Macro-F1','macro_f1'),('ROC-AUC','auc'),('Accuracy','accuracy'),
                           ('Balanced accuracy','balanced_accuracy'),('Sensitivitas LVOT','sensitivity_LVOT'),('Sensitivitas RVOT','sensitivity_RVOT')]:
            values = [f'{group.loc[m,key]:.4f}' for m in ['cnn','cnn_gan','rf']]
            rows.append('| ' + ' | '.join([label]+values) + ' |')
        intervals = read_json(run / 'reports/paired_intervals.json')['ci95']
        rows += ['', 'Selisih CNN dengan GAN dikurangi pembanding, dengan interval paired patient bootstrap deskriptif 95%:','']
        for family, name in [('cnn','CNN tanpa GAN'),('rf','Random Forest')]:
            diff = group.loc['cnn_gan','macro_f1']-group.loc[family,'macro_f1']
            lo, hi = intervals[f'cnn_gan_minus_{family}']['macro_f1']
            rows.append(f'- Macro-F1 terhadap {name}: {diff:+.4f}; interval [{lo:.4f}, {hi:.4f}].')
        delta = group.loc['cnn_gan','macro_f1']-group.loc['cnn','macro_f1']
        rows += ['', ('Macro-F1 pooled lebih tinggi dengan GAN pada eksperimen ini.' if delta > 0 else
                       'Eksperimen ini tidak menunjukkan kenaikan macro-F1 pooled dengan GAN.'),
                 'Konfigurasi dan durasi pelatihan dipilih ulang melalui inner validation per pipeline. Selisih ini bukan estimasi efek kausal augmentasi saja pada hyperparameter tetap.', '',
                 'Interval conditional pada model terlatih tidak mencakup seluruh ketidakpastian pelatihan dan dependensi CV. Eksperimen dirancang setelah hasil baseline tanpa GAN diperiksa dan tidak menjadi validasi eksternal.']
    elif (run / 'stopped_quality.json').exists():
        marker = read_json(run / 'stopped_quality.json'); quality = read_json(run / marker['case'] / 'quality.json')
        rows += [f'Proses berhenti pada `{marker["case"]}` karena pemeriksaan kualitas yang telah ditetapkan gagal.',
                 'Tidak ada pelonggaran batas kualitas, percobaan seed pengganti, atau fallback yang disamarkan sebagai hasil GAN.', '',
                 'Diagnosis numerik: `' + json.dumps(quality['numerical_screen']['errors']) + '`.',
                 'Kelompok fitur gagal: `' + json.dumps(quality['failed_families']) + '`.', '',
                 'Skor utama CNN+GAN belum tersedia; hasil parsial tidak dijadikan hasil utama. Baseline tanpa GAN tetap tersedia terpisah.']
    else:
        rows += ['Pelatihan atau audit berhenti sebelum hasil final tervalidasi tersedia. Tidak ada penggantian angka hasil secara otomatis.', '', f'Diagnosis: `{error}`.']
    rows += ['', 'Angka historis 0.9034 berasal dari seleksi non-nested pada cohort dan pipeline berbeda. Angka itu tidak diubah menjadi hasil nested baru.', '',
             'Eksperimen menggunakan dataset publik. Model deployment baru, benchmark efisiensi baru, serta akuisisi langsung perangkat ECG belum divalidasi oleh proses ini. Website dan PDF historis belum diganti.', '',
             f'Run lengkap: `results/agers_revision/{run.name}/`.',
             'Protokol: `docs/revisi/PROTOKOL_GAN_AGERS_20261023.md`. Sumber metode revisi: `docs/paper/agers_gan_revision_20261023/methods.tex`.','']
    (ROOT / 'docs/revisi/HASIL_GAN_AGERS_20261023.md').write_text('\n'.join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default=gan.DEFAULT); parser.add_argument('--poll-seconds',type=int,default=20)
    args=parser.parse_args(); run=directory(args.run_id)
    folder = run / 'completion_watch'; folder.mkdir(exist_ok=True)
    with (folder / '.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active_seen = training_active(run)
        while training_active(run):
            active_seen=True
            write_status(run,snapshot(run),'training')
            time.sleep(max(1,args.poll_seconds))
        status=snapshot(run)
        if status['stopped_quality']:
            state='stopped_quality'; result_document(run,state)
        elif status['all_scores_complete']:
            write_status(run,status,'auditing_CPU_replay')
            try:
                with (folder / 'audit.log').open('w') as log:
                    subprocess.run([sys.executable,'-u','-m','research_agers2026.gan_audit','--run-id',args.run_id,'--replay'],
                                   cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                state='complete_audited'; result_document(run,state)
            except Exception as error:
                state='stopped_audit'; result_document(run,state,str(error))
        else:
            state='stopped_training'; result_document(run,state,'Training lock released without complete results; inspect execution.log. active_seen='+str(active_seen))
        write_status(run,snapshot(run),state)
        write_json(folder / 'complete.json',{'state':state,'finished_at':now(),'training_automatically_retried':False})
        print(state,flush=True)
        if state!='complete_audited': sys.exit(2)


if __name__=='__main__': main()
