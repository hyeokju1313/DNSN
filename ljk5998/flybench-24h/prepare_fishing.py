"""Prepare all labelled 2026 fishing vessel-days, independently of any fold.

No minimum observation count and no day cap. Raw geometry remains NaN when
missing; each training fold must fit its own imputation and scaling later.
Shapely 2 vectorized coordinate extraction keeps full-data preparation practical.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,re,time
from pathlib import Path
import numpy as np
import pandas as pd

LABELS=['연안복합','자망','통발','채낚기연승낚시']
GEOMETRY_FEATURES=['path_length_km','net_displacement_km','mean_step_km','max_step_km','std_step_km',
 'net_direction_sin','net_direction_cos','mean_abs_turn_radians','std_turn_radians',
 'net_to_observed_path_ratio','log_point_count','log_segment_count','mean_latitude','mean_longitude',
 'std_latitude','std_longitude','latitude_range','longitude_range','near_zero_step_ratio',
 'intersegment_gap_km','delta_latitude','delta_longitude','mean_heading_sin','mean_heading_cos']
FEATURE_NAMES=GEOMETRY_FEATURES+['geometry_observed','hours_since_geometry','hour_sin','hour_cos','year_day_sin','year_day_cos']
REFERENCE_TESTA_COUNTS=[17,10,9,6,4,7,15,8,5,11,8]
LOCAL_1027_TESTA_COUNTS=[2,1,2,0,4,8,6,10,15,16,36]

def write_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def discover_sources(root):
 files=[p for p in Path(root).rglob('*.csv') if any('vpass_26' in x for x in p.parts) and not any('테스트셋' in x for x in p.parts)]
 if len(files)!=6:raise ValueError(f'Expected six explicitly labelled 2026 files, found {len(files)}')
 return sorted(files,key=lambda p:int(re.search(r'(\d+)월',p.name).group(1)))

def source_signatures(files):
 return [{'path':str(p.resolve()),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in files]

def validated_keys(frame):
 d=frame['part_dt'].fillna('');v=frame['rfid_id'].fillna('');h=frame['rfid_time'].fillna('')
 date_shape=d.str.fullmatch(r'2026\d{4}')
 legal={x for x in d[date_shape].unique() if pd.notna(pd.to_datetime(x,format='%Y%m%d',errors='coerce'))}
 key=date_shape&d.isin(legal)&v.str.fullmatch(r'\d{1,18}')&h.str.fullmatch(r'(?:[01]?\d|2[0-3])')
 label=frame['fishing_code'].isin(LABELS);good=key&label
 out=frame.loc[good,['part_dt','rfid_id','rfid_time','fishing_code']].copy()
 out.columns=['date','vessel','hour','label'];out['date']=out.date.astype(np.int32)
 out['vessel']=out.vessel.astype(np.int64);out['hour']=out.hour.astype(np.int8)
 out['label']=out.label.map(dict(zip(LABELS,range(4)))).astype(np.int8)
 # Encoded composite keys below require these bounded, ordinary V-Pass IDs.
 if len(out) and int(out.vessel.max())>900_000_000:raise ValueError('Vessel ID too large for exact int64 composite encoding')
 return out,key.to_numpy(),label.to_numpy()

def make_folds(vessels,labels,seed=20261116):
 vessels=np.asarray(vessels,dtype=np.int64);labels=np.asarray(labels,dtype=np.int64)
 if len(np.unique(vessels))!=len(vessels):raise ValueError('Duplicate vessel ID')
 folds=np.full(len(vessels),-1,dtype=np.int8);rng=np.random.default_rng(seed)
 for label in range(4):
  ids=np.flatnonzero(labels==label);ids=ids[np.argsort(vessels[ids])];rng.shuffle(ids)
  if len(ids)<5:raise ValueError('Every class needs at least five vessels')
  for fold,part in enumerate(np.array_split(ids,5)):folds[part]=fold
 if np.any(folds<0):raise ValueError('Unexpected labels')
 return folds

def partition_masks(fold_ids,outer):
 if outer not in range(5):raise ValueError('Outer fold must be 0..4')
 f=np.asarray(fold_ids);return {'train':(f!=outer)&(f!=(outer+1)%5),'valid':f==(outer+1)%5,'test':f==outer}

def haversine(a,b):
 a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
 la1,la2=np.radians(a[...,1]),np.radians(b[...,1]);dl=np.radians(b[...,0]-a[...,0]);dp=la2-la1
 q=np.sin(dp/2)**2+np.cos(la1)*np.cos(la2)*np.sin(dl/2)**2
 return 6371.0088*2*np.arcsin(np.sqrt(np.clip(q,0,1)))

def vector_geometry_features(texts):
 """Return the same 24 spatial features as v1, with batched C geometry parsing.

 Line segments are not joined when measuring travelled length or heading turns.
 No speed/acceleration is inferred without within-hour point timestamps.
 """
 import shapely
 texts=np.asarray([x if isinstance(x,str) else None for x in texts],dtype=object);n=len(texts);out=np.full((n,24),np.nan,np.float32)
 if not n:return out
 geometry=shapely.from_wkt(texts,on_invalid='ignore')
 valid=(shapely.get_type_id(geometry)==5)&(shapely.get_coordinate_dimension(geometry)==2)&(~shapely.is_empty(geometry))
 parts,parent=shapely.get_parts(geometry,return_index=True)
 if len(parts)==0:return out
 part_size=shapely.get_num_coordinates(parts)
 badparts=(shapely.get_type_id(parts)!=1)|(part_size<2)
 if badparts.any():valid[np.unique(parent[badparts])]=False
 points,part_id=shapely.get_coordinates(parts,return_index=True)
 if len(points)==0:return out
 row=parent[part_id];bad=~np.isfinite(points).all(1)|(np.abs(points[:,0])>180)|(np.abs(points[:,1])>90)
 if bad.any():valid[np.unique(row[bad])]=False
 # Remove invalid parents before numeric computations, including NaN coordinates.
 keep=valid[parent];kept_parts=np.flatnonzero(keep)
 if not len(kept_parts):return out
 parts=parts[keep];parent=parent[keep]
 points,part_id=shapely.get_coordinates(parts,return_index=True);row=parent[part_id]
 count=np.bincount(row,minlength=n);segments=np.bincount(parent,minlength=n)
 denom=np.maximum(count,1);active=np.flatnonzero(count)
 sumx=np.bincount(row,weights=points[:,0],minlength=n);sumy=np.bincount(row,weights=points[:,1],minlength=n)
 meanx=sumx/denom;meany=sumy/denom
 stdx=np.sqrt(np.bincount(row,weights=(points[:,0]-meanx[row])**2,minlength=n)/denom)
 stdy=np.sqrt(np.bincount(row,weights=(points[:,1]-meany[row])**2,minlength=n)/denom)
 lowx=np.full(n,np.inf);highx=np.full(n,-np.inf);lowy=lowx.copy();highy=highx.copy()
 np.minimum.at(lowx,row,points[:,0]);np.maximum.at(highx,row,points[:,0]);np.minimum.at(lowy,row,points[:,1]);np.maximum.at(highy,row,points[:,1])
 first=np.r_[True,row[1:]!=row[:-1]];last=np.r_[row[1:]!=row[:-1],True]
 firstpoints=np.zeros((n,2));lastpoints=np.zeros((n,2));firstpoints[row[first]]=points[first];lastpoints[row[last]]=points[last]
 net=haversine(firstpoints,lastpoints);delta=lastpoints-firstpoints
 bearing=np.arctan2(delta[:,0]*np.cos(np.radians(meany)),delta[:,1]);bearing[net<1e-8]=0
 edge=part_id[:-1]==part_id[1:];a=points[:-1][edge];b=points[1:][edge];edgepart=part_id[:-1][edge];erow=parent[edgepart]
 dist=haversine(a,b);nedges=np.bincount(erow,minlength=n);ed=np.maximum(nedges,1)
 total=np.bincount(erow,weights=dist,minlength=n);mean=total/ed
 std=np.sqrt(np.bincount(erow,weights=(dist-mean[erow])**2,minlength=n)/ed)
 maximum=np.zeros(n);np.maximum.at(maximum,erow,dist)
 heading=np.arctan2((b[:,0]-a[:,0])*np.cos(np.radians((a[:,1]+b[:,1])/2)),b[:,1]-a[:,1]);moving=dist>1e-8
 nmoving=np.maximum(np.bincount(erow[moving],minlength=n),1)
 hsin=np.bincount(erow[moving],weights=np.sin(heading[moving]),minlength=n)/nmoving
 hcos=np.bincount(erow[moving],weights=np.cos(heading[moving]),minlength=n)/nmoving
 turnok=(edgepart[1:]==edgepart[:-1])&moving[1:]&moving[:-1]
 turns=np.arctan2(np.sin(np.diff(heading)[turnok]),np.cos(np.diff(heading)[turnok]));trow=erow[:-1][turnok]
 nt=np.maximum(np.bincount(trow,minlength=n),1);turnmean=np.bincount(trow,weights=turns,minlength=n)/nt
 absturn=np.bincount(trow,weights=np.abs(turns),minlength=n)/nt
 turnstd=np.sqrt(np.bincount(trow,weights=(turns-turnmean[trow])**2,minlength=n)/nt)
 part_first=np.r_[True,part_id[1:]!=part_id[:-1]];part_last=np.r_[part_id[1:]!=part_id[:-1],True]
 pfirst=points[part_first];plast=points[part_last];nextsame=parent[:-1]==parent[1:]
 gaps=haversine(plast[:-1][nextsame],pfirst[1:][nextsame]);gap=np.bincount(parent[:-1][nextsame],weights=gaps,minlength=n)
 result=np.stack([total,net,mean,maximum,std,np.sin(bearing),np.cos(bearing),absturn,turnstd,np.minimum(net/np.maximum(total,1e-6),100),
  np.log1p(count),np.log1p(segments),meany,meanx,stdy,stdx,highy-lowy,highx-lowx,
  np.bincount(erow,weights=dist<.001,minlength=n)/ed,gap,delta[:,1],delta[:,0],hsin,hcos],axis=1)
 out[active]=result[active].astype(np.float32)
 return out

def finish_time_features(X,dates):
 """Complete mask/age/cycles without dropping a single sparse vessel-day."""
 seen=np.isfinite(X[:,:,:24]).all(2);hours=np.arange(24)
 X[:,:,24]=seen
 last=np.maximum.accumulate(np.where(seen,hours[None,:],-24),axis=1)
 X[:,:,25]=np.minimum(24,hours[None,:]-last)
 X[:,:,26]=np.sin(hours*2*np.pi/24);X[:,:,27]=np.cos(hours*2*np.pi/24)
 unique,inv=np.unique(dates,return_inverse=True);doy=pd.to_datetime(unique.astype(str),format='%Y%m%d').dayofyear.to_numpy()
 X[:,:,28]=np.sin((doy[inv,None]-1)*2*np.pi/365.25);X[:,:,29]=np.cos((doy[inv,None]-1)*2*np.pi/365.25)
 return seen

def prepare_keys(raw,out,seed=20261116):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);files=discover_sources(raw);signatures=source_signatures(files)
 keyfile=out/'fishing_keys.npz';metafile=out/'fishing_keys.json'
 if keyfile.exists() and metafile.exists():
  old=json.loads(metafile.read_text(encoding='utf-8'))
  if old['sources']==signatures and old['seed']==seed:return old
 frames=[];audit={'parsed_rows':0,'invalid_key_rows':0,'valid_key_invalid_label_rows':0,'files':[]};started=time.perf_counter()
 for path in files:
  rows=badkey=badlabel=0
  for frame in pd.read_csv(path,usecols=['part_dt','rfid_id','rfid_time','fishing_code'],dtype=str,encoding='utf-8-sig',chunksize=250000):
   good,key,label=validated_keys(frame);frames.append(good);rows+=len(frame);badkey+=int((~key).sum());badlabel+=int((key&~label).sum())
  audit['parsed_rows']+=rows;audit['invalid_key_rows']+=badkey;audit['valid_key_invalid_label_rows']+=badlabel
  audit['files'].append({'file':path.name,'rows':rows,'invalid_key':badkey,'invalid_label':badlabel});print('KEYS',path.name,rows,flush=True)
 keys=pd.concat(frames,ignore_index=True);del frames
 daykey=keys.vessel.to_numpy()*100_000_000+keys.date.to_numpy();hourkey=daykey*24+keys.hour.to_numpy()
 dup=keys.duplicated(['vessel','date','hour'],keep=False).to_numpy();duplicate_keys=np.unique(hourkey[dup]);audit['duplicate_rows_quarantined']=int(dup.sum())
 keys=keys.loc[~dup];daykey=daykey[~dup]
 vl=keys.groupby('vessel').label.agg(['first','nunique'])
 if (vl['nunique']!=1).any():raise ValueError('Conflicting vessel labels')
 vessels=vl.index.to_numpy();vlabel=vl['first'].to_numpy();vfold=make_folds(vessels,vlabel,seed)
 unique,inv=np.unique(daykey,return_inverse=True);vday=unique//100_000_000;dates=(unique%100_000_000).astype(np.int32);vi=np.searchsorted(vessels,vday)
 nrec=np.bincount(inv,minlength=len(unique)).astype(np.int16);observed=np.zeros((len(unique),24),bool)
 observed[inv,keys.hour.to_numpy()]=True
 hash_by_vessel=np.array([hashlib.sha256(('fishing-vessel:'+str(int(v))).encode()).hexdigest()[:20] for v in vessels])
 group=hash_by_vessel[vi];sample=np.char.add(np.char.add(group,'_'),dates.astype(str))
 np.savez_compressed(keyfile,daykey=unique,dates=dates,vessel=vday,group=group,sample_id=sample,y=vlabel[vi].astype(np.int64),fold=vfold[vi],n_records=nrec,obs_hour_mask=observed,duplicate_hourkeys=duplicate_keys)
 audit.update(valid_rows=len(keys),vessels=len(vessels),vessel_days=len(unique),class_vessel_counts={LABELS[c]:int(np.sum(vlabel==c)) for c in range(4)},sparse_days_at_most_one_record=int(np.sum(nrec==1)))
 metadata={'seed':seed,'sources':signatures,'source_version':'local 1027','audit':audit,'seconds':time.perf_counter()-started,
  'fold_rule':'New stratified vessel 5-fold, seed20261116. For outer f: test=f, valid=(f+1)%5, train=remaining3. Original CatBoost fold IDs are unavailable.',
  'fold_vessel_counts':{str(f):{LABELS[c]:int(np.sum((vfold==f)&(vlabel==c))) for c in range(4)} for f in range(5)}}
 write_json(metafile,metadata);print('KEYS COMPLETE',audit,'seconds',metadata['seconds'],flush=True);return metadata

def prepare_geometry(raw,out,workers=2,chunksize=25000,batchsize=5000):
 import shapely
 out=Path(out);meta=json.loads((out/'fishing_keys.json').read_text(encoding='utf-8'));files=discover_sources(raw)
 code_hash=sha256(__file__)
 if source_signatures(files)!=meta['sources']:raise ValueError('Raw files changed since key preparation')
 with np.load(out/'fishing_keys.npz',allow_pickle=False) as z:k={name:z[name] for name in z.files}
 n=len(k['daykey']);shape=(n,24,30);xfile=out/'fishing_raw_X.npy';progressfile=out/'fishing_geometry_progress.json'
 if progressfile.exists() and xfile.exists():
  progress=json.loads(progressfile.read_text(encoding='utf-8'))
  if progress['sources']!=meta['sources'] or progress.get('preparer_sha256')!=code_hash:raise ValueError('Geometry cache source/code mismatch; use a new output folder')
  X=np.lib.format.open_memmap(xfile,mode='r+');completed=set(progress['completed_files']);invalid=int(progress['invalid_geometry_rows']);processed=int(progress['processed_rows'])
 else:
  X=np.lib.format.open_memmap(xfile,mode='w+',dtype=np.float32,shape=shape);X[:]=np.nan;X.flush();completed=set();invalid=processed=0
 started=time.perf_counter();example_bad=[]
 with ThreadPoolExecutor(max_workers=workers) as executor:
  for path in files:
   if path.name in completed:continue
   file_start=time.perf_counter();file_rows=0
   for frame in pd.read_csv(path,usecols=['part_dt','rfid_id','rfid_time','fishing_code','geom'],dtype=str,encoding='utf-8-sig',chunksize=chunksize):
    good,_,_=validated_keys(frame)
    if good.empty:continue
    dk=good.vessel.to_numpy()*100_000_000+good.date.to_numpy();hk=dk*24+good.hour.to_numpy()
    keep=~np.isin(hk,k['duplicate_hourkeys']) if len(k['duplicate_hourkeys']) else np.ones(len(good),bool)
    good=good.iloc[np.flatnonzero(keep)];dk=dk[keep]
    if good.empty:continue
    positions=np.searchsorted(k['daykey'],dk)
    if not np.array_equal(k['daykey'][positions],dk):raise ValueError('Unexpected day key')
    strings=frame.loc[good.index,'geom'].to_numpy();slices=[slice(a,min(a+batchsize,len(strings))) for a in range(0,len(strings),batchsize)]
    features=list(executor.map(vector_geometry_features,[strings[s] for s in slices]));features=np.concatenate(features)
    valid=np.isfinite(features).all(1);invalid+=int((~valid).sum());processed+=len(good);file_rows+=len(good)
    if (~valid).any() and len(example_bad)<20:
     for idx in np.flatnonzero(~valid)[:20-len(example_bad)]:example_bad.append({'sample_id':str(k['sample_id'][positions[idx]]),'hour':int(good.hour.iloc[idx])})
    X[positions,good.hour.to_numpy(),:24]=features
   X.flush();completed.add(path.name)
   write_json(progressfile,{'sources':meta['sources'],'preparer_sha256':code_hash,'completed_files':sorted(completed),'processed_rows':processed,'invalid_geometry_rows':invalid})
   print('GEOMETRY',path.name,file_rows,'seconds',round(time.perf_counter()-file_start,2),flush=True)
 if processed!=meta['audit']['valid_rows']:raise ValueError('Processed row count mismatch')
 geom_mask=finish_time_features(X,k['dates']);X.flush()
 if np.isinf(X).any():raise FloatingPointError('Infinite raw feature')
 if source_signatures(files)!=meta['sources']:raise ValueError('Raw files changed during preparation')
 print('COMPRESS',shape,'rawGiB',round(X.nbytes/2**30,3),flush=True)
 np.savez_compressed(out/'fishing_raw.npz',X=X,y=k['y'],group=k['group'],groups=k['group'],sample_id=k['sample_id'],date=k['dates'].astype(str),base_date=k['dates'].astype(str),fold=k['fold'],n_records=k['n_records'],n_rec=k['n_records'],obs_hour_mask=k['obs_hour_mask'],geom_hour_mask=geom_mask,source_version=np.array('1027'))
 full={**meta,'shape':list(shape),'feature_names':FEATURE_NAMES,'labels':LABELS,'raw_feature_dtype':'float32','missing_features':'NaN; imputation/scaling must be fitted separately for each training fold',
  'geometry':{'library':'shapely '+shapely.__version__,'method':'Vectorized MultiLineString parts/coordinates; no segment bridges; spatial proxies without within-hour timestamps','processed_rows':processed,'invalid_geometry_rows':invalid,'invalid_examples':example_bad,'seconds_this_invocation':time.perf_counter()-started},
  'mock_reference':{'record_count_bins':[0,1,2,5,10,20,40,80,160,320,640,1000000000],'document_1103v2_counts':REFERENCE_TESTA_COUNTS,'local_1027_counts_independently_checked':LOCAL_1027_TESTA_COUNTS,'warning':'Document weights are an external benchmark reference, not the current local 1027 TestA distribution. Local TestA overlaps training IDs and is not scored.'},
  'testB':{'status':'not_evaluated','reason':'Verified accident-to-vessel weak-label matches and their grading rules were not supplied locally. Accident workbook has no vessel ID.'},
  'raw_sources_with_sha256':[{**s,'sha256':sha256(s['path'])} for s in meta['sources']],
  'dataset_sha256':sha256(out/'fishing_raw.npz'),'mmap_X':'fishing_raw_X.npy','preparer_sha256':code_hash}
 write_json(out/'fishing_metadata.json',full)
 print('FISHING COMPLETE',shape,'vessels',meta['audit']['vessels'],'valid',processed,'invalid_geometry',invalid,flush=True);return full

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',default=r'inputs/fishing');p.add_argument('--out',default='data');p.add_argument('--stage',choices=['keys','geometry','all'],default='all');p.add_argument('--seed',type=int,default=20261116);p.add_argument('--workers',type=int,default=2);p.add_argument('--chunksize',type=int,default=25000);p.add_argument('--batchsize',type=int,default=5000);a=p.parse_args()
 if a.stage in ('keys','all'):prepare_keys(a.raw,a.out,a.seed)
 if a.stage in ('geometry','all'):prepare_geometry(a.raw,a.out,a.workers,a.chunksize,a.batchsize)
if __name__=='__main__':main()
