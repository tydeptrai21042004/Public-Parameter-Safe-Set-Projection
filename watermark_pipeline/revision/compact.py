"""Compact reproducible scalar result archive, with explicit exclusions."""
from pathlib import Path
import csv,json,time,zipfile,io

# Explicit output allowlist, including all measured scalar cases and provenance.
NAMES={'README.md','final_report.md','fast_config.json','dataset_manifest.json','public_profile.json','run_identity.json','pipeline_status.json','runtime_profile.csv','coverage.csv','summary.csv','rank_agreement.csv','ber_host_bootstrap.csv','order_interaction.csv','paired_tests.csv','detection_scope.json','detection_results.csv','outcome_results.csv','wrong_message_scores.csv','baseline_validation.csv','baseline_validation.json','all_cases.csv','negative_scores.csv','journey_stages.csv','failures.csv','matched_calibration.csv','distortion_matched.csv','security_negative_max.csv','security_cases.csv','security_summary.csv','mathematical_validation.csv','math_certificate.json','margin_vulnerability.csv','calibration_candidates.json','ablation_scope.json','family_summary.csv','generalization_summary.csv','git_commit.txt','kaggle_run_status.json'}
EXCLUDE_COLUMNS={'prediction','truth','trace','condition','input_pixel_sha256','output_pixel_sha256','encoded_sha256'}
# condition definitions and stage parameters remain reproducible from case IDs,
# seed, source commit and the frozen profile; retain stage parameters where present.

def package_results(out,deadline=float('inf')):
    out=Path(out); dest=out.with_suffix('.zip'); tmp=dest.with_suffix('.part.zip')
    files=[]
    for p in out.rglob('*'):
        if not p.is_file(): continue
        rel=p.relative_to(out)
        if any(x in rel.parts for x in ('embeddings','negative_cache','checkpoints','__pycache__')): continue
        if p.name=='pipeline_status.json': continue
        if p.name in NAMES or p.name.startswith('progress_') and p.suffix=='.json' or 'figures' in rel.parts and p.suffix=='.pdf': files.append(p)
    files.sort(key=lambda p:(p.suffix=='.csv' and p.name in {'all_cases.csv','negative_scores.csv','journey_stages.csv'},str(p)))
    omitted=[]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in files:
            if time.time()>=deadline-20: omitted.append(str(p.relative_to(out))); continue
            name=str(Path(out.name)/p.relative_to(out))
            if p.suffix=='.csv' and p.name in {'all_cases.csv','negative_scores.csv','journey_stages.csv','failures.csv'}:
                with p.open(newline='',encoding='utf-8') as f:
                    reader=csv.DictReader(f)
                    cols=[x for x in (reader.fieldnames or []) if x not in EXCLUDE_COLUMNS]
                    with z.open(name,'w',force_zip64=True) as raw:
                        with io.TextIOWrapper(raw,encoding='utf-8',newline='') as stream:
                            writer=csv.DictWriter(stream,fieldnames=cols,extrasaction='ignore'); writer.writeheader(); writer.writerows(reader)
            else: z.write(p,name)
        status_path=out/'pipeline_status.json'
        if status_path.exists():
            status=json.loads(status_path.read_text())
            if omitted: status.update(status='incomplete',archive_omissions=omitted)
            z.writestr(out.name+'/pipeline_status.json',json.dumps(status,indent=2))
        z.writestr(out.name+'/archive_status.json',json.dumps({'policy':'publication_scalar_results','omitted_due_to_deadline':omitted,'local_only':['SQLite','prediction/truth bitstrings','image caches','full execution traces','installation logs'],'recompute':'Scalar aggregate tables and paired statistics can be recomputed from retained CSVs. New bit-level scoring requires local database or rerunning the fixed code/profile.'},indent=2))
    tmp.replace(dest); print('ZIP:',dest,flush=True); return dest,omitted
