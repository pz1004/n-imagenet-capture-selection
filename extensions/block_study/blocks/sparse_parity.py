"""Exercise sparse/time-degenerate blocks through full upstream data loaders."""
from block_inference import *
import tempfile
import warnings

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    net,transform,center_events,_=gpu.eventclip()
    from datasets.imagenet import NImageNet
    from datasets.event2img import Event2ImageDataset;out=[]
    for cond in ('square','vertical'):
        audit=csvrows(RESULT/f'audit_{cond}.csv.gz')
        with rawfile(cond).open('rb',buffering=8<<20) as fp, ZipFile(fp) as z:
            labels,entries=recordings(z)
            for b in (11442,20000):
                for a in (['prefix','continuation'] if cond=='vertical' else ['prefix']):
                    stem=f'time{b}_{a}'
                    candidates=sorted((r for r in audit if int(r[stem+'_complete'])),key=lambda r:(int(r[stem+'_span_us'])>0,int(r[stem+'_events']),r['source_id']))
                    found=set()
                    for rec in candidates[:10]:
                        source=rec['source_id'];ev=extract(z.read(entries[source]));i,j,_=window(ev,'time',b,a=='continuation')
                        sub=ev[i:j]
                        EXCEPTIONS.clear();h,d,gs=features(sub,source)
                        flags={x['encoder'] for x in EXCEPTIONS}
                        if not flags-found:continue
                        with tempfile.TemporaryDirectory() as tmp:
                            p=Path(tmp)/f'{source}.npz';p.parent.mkdir(parents=True);np.savez(p,event_data=sub)
                            raw=center_events(NImageNet._load_events(p),(480,640))
                            dataset=Event2ImageDataset.__new__(Event2ImageDataset)
                            dataset.quantize_args=dict(shape=(480,640),N=70000,split_method='event_count',convert_method='event_histogram',grayscale=True,count_non_zero=False,background_mask=True)
                            dataset.transforms=transform;dataset.augment=False;dataset.max_imgs=2
                            with np.errstate(invalid='ignore',divide='ignore'):native,mask=dataset._event2img(raw)
                            test=gpu.normalize(np.stack(gs),device='cpu');torch.testing.assert_close(test,native[mask],rtol=0,atol=1e-6)
                            ours=net({'img':test[None].cuda(),'valid_mask':torch.ones(1,len(gs),dtype=torch.bool,device='cuda')})
                            upstream=net({'img':native[None].cuda(),'valid_mask':mask[None].cuda()})
                            mx=float((ours['probs']-upstream['probs']).abs().max())
                            assert mx<.003 and upstream['probs'].argmax()==ours['probs'].argmax()
                            listing=Path(tmp)/'src.txt';listing.write_text(str(p)+'\n')
                            up=gpu.teacher_source()
                            from base.utils.parse_utils import parse_ini
                            from train_event_teacher.data.imagenet import ImageNetDataset
                            cfg=parse_ini(up/'train_event_teacher/configs/event_convnext_base.ini')._replace(train_file=str(listing),val_file=str(listing),label_map=str(up/'Datasets/mapping.txt'),mode='test',load_model=str(gpu.checkpoint('convnext')),slice_method='idx',slice_start=0,slice_end=len(sub))
                            ds=ImageNetDataset(cfg,mode='test')
                            expected,y=ds[0]
                            np.testing.assert_allclose(expected.numpy(),d,atol=1e-7,rtol=0)
                            assert int(y)==labels[source]
                            out.append(dict(trajectory=cond,budget=b,action=a,source_id=source,events=len(sub),exception=sorted(flags),upstream_frame_difference=float((test-native[mask]).abs().max()),native_probability_difference=mx,native_eventclip_class=int(upstream['probs'].argmax()),native_dist_max_difference=float(np.abs(expected.numpy()-d).max())))
                        found|=flags
                        if int(rec[stem+'_span_us'])>0 and found:break
    assert any('native_eventclip_sparse' in v['exception'] for v in out) and any('native_dist_constant_tick' in v['exception'] for v in out)
    dump(RESULT/'sparse_parity.json',dict(rows=out))
if __name__=='__main__':main()
