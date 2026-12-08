"""Compare long-block fast EventCLIP views with the authors' upstream loader."""
from block_inference import *
import tempfile

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    net,transform,center_events,_=gpu.eventclip()
    from datasets.imagenet import NImageNet
    from datasets.event2img import Event2ImageDataset
    calib={r['source_id'] for r in csvrows(gpu.split_manifest()) if r['split']=='calibration'}
    examples=[]
    with rawfile('vertical').open('rb',buffering=8<<20) as fp, ZipFile(fp) as z:
        _,entries=recordings(z)
        for k in sorted(calib,key=lambda k:hashlib.sha256(k.encode()).digest()):
            src=extract(z.read(entries[k]))
            if len(src)<110000: continue
            for budget in (60000,110000):
                sub=src[:budget];_,_,gs=features(sub,k);x=gpu.normalize(np.stack(gs),device='cpu')
                with tempfile.TemporaryDirectory() as tmp:
                    p=Path(tmp)/'events.npz';np.savez(p,event_data=sub);raw=NImageNet._load_events(p)
                raw=center_events(raw,(480,640));d=Event2ImageDataset.__new__(Event2ImageDataset)
                d.quantize_args=dict(shape=(480,640),N=70000,split_method='event_count',convert_method='event_histogram',grayscale=True,count_non_zero=False,background_mask=True)
                d.transforms=transform;d.augment=False;d.max_imgs=2
                v,ok=d._event2img(raw)
                assert len(gs)==int(ok.sum())==(1 if budget==60000 else 2)
                frame=float((v[ok]-x).abs().max()); assert frame<1e-6
                pred=net({'img':x[None].cuda(),'valid_mask':torch.ones(1,len(gs),device='cuda',dtype=torch.bool)})
                official=net({'img':v[None].cuda(),'valid_mask':ok[None].cuda()})
                delta=float((pred['probs']-official['probs']).abs().max())
                dl=float((pred['logits']-official['logits']).abs().max())
                assert delta<.003 and dl<.06 and pred['probs'].argmax()==official['probs'].argmax()
                examples.append(dict(source_id=k,budget=budget,views=len(gs),max_tensor_diff=frame,max_probability_diff=delta,max_logit_diff=dl,official_class=int(official['probs'].argmax()),fast_class=int(pred['probs'].argmax())))
            if len(examples)>=6: break
    assert len(examples)==6
    dump(RESULT/'native_parity.json',dict(examples=examples,multiview_policy='upstream mean of per-view class probabilities',single_view_policy='float64 softmax of saved logits, identical to previous 30k replay'))
if __name__=='__main__':main()
