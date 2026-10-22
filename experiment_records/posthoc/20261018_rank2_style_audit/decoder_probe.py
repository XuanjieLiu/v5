"""Temporary decoder-only fitting on 8 adapt pages; no checkpoint is modified.

This is an expressivity/control diagnostic, not a registered adaptation arm.
Encoder, VQ, BN statistics and teacher remain fixed. No source replay is used.
"""
import os
import torch
import torch.nn.functional as F

from audit import (RUN_A, PAGES, FrozenV3, load_yaml, balanced_pages, encode,
                   color_report, image_grid, dump)


def main():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    torch.set_num_threads(4)
    config=load_yaml(RUN_A/"config.yaml")
    v3=FrozenV3(config["v3_root"],config["v3_config"],config["v3_checkpoint"],torch.device("cuda"),False,True)
    import sys
    sys.path.insert(0,str(v3.v3_root))
    state=torch.load(RUN_A/"best_1.pt",map_location="cpu")["v3_model"]
    v3.model.load_state_dict(state);v3.model.eval()
    adapt=balanced_pages(config["ood_adapt_dir"])
    ood=balanced_pages(config["ood_val_dir"])
    seen=balanced_pages(config["source_replay_val_dir"])
    ix=torch.arange(8)*PAGES
    train={**adapt,"images":adapt["images"][ix]}
    encoded=encode(v3,train)
    before_ood=encode(v3,ood)
    before_seen=encode(v3,seen)
    for p in v3.model.decoder.parameters():
        p.requires_grad_(True)
    optimizer=torch.optim.Adam(v3.model.decoder.parameters(),lr=1e-4)
    q,s=encoded["content"].cuda(),encoded["style"].cuda()
    images=train["images"].cuda()
    history=[]
    for step in range(201):
        optimizer.zero_grad(set_to_none=True)
        recon=v3.reconstruct(q,s)
        loss=F.mse_loss(recon,images)
        if step%25==0:
            history.append({"step":step,"train_mse":loss.item()})
        if step<200:
            loss.backward()
            optimizer.step()
    after_ood=encode(v3,ood)
    after_seen=encode(v3,seen)
    assert torch.equal(before_ood["indices"],after_ood["indices"])
    assert all(torch.equal(v.cpu(),state[k]) for k,v in v3.model.state_dict().items()
               if not k.startswith("decoder.") or k.endswith(("running_mean","running_var","num_batches_tracked")))
    result={"note":"Unregistered expressivity diagnostic: A_best, decoder-only Adam LR1e-4, 200 updates on 8 adapt pages, no source replay; no checkpoint saved. Held-out balanced val evaluated only before/after.",
            "train_paths":[adapt["paths"][i] for i in ix],"history":history,"states":{}}
    for name,data,before,after in [("seen",seen,before_seen,after_seen),("ood",ood,before_ood,after_ood)]:
        result["states"][name]={
            "before":color_report(data["images"],before["recon"],data["styles"]),
            "after":color_report(data["images"],after["recon"],data["styles"])}
        image_grid(data["images"][ix],{"A_best":before["recon"][ix],"Decoder fit":after["recon"][ix]},
                   data["styles"],f"decoder_probe_{name}")
    dump(result,"decoder_probe.json")
    print({name:{st:{k:v[k] for k in ("mse","foreground_rgb_mae","foreground_chroma_rmse")}
                 for st,v in values.items()} for name,values in result["states"].items()},flush=True)
    v3.model.load_state_dict(state)
    assert all(torch.equal(v.cpu(),state[k]) for k,v in v3.model.state_dict().items())


if __name__=="__main__":
    main()
