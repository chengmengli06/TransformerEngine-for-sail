"""Opt-in resource presets for measured communication/GEMM coexistence."""

def gemm_config(n,k,transpose,preset='default'):
    if preset not in ('default','compact'):raise ValueError('Unknown MegaMoE GEMM occupancy preset')
    config=dict(block_m=256,block_n=256,block_k=64,warp_m=64,warp_n=64,stages=3,epi=1)
    if k<=512 and n%128==0:config.update(block_n=128,stages=2,cont=True,ctas_per_cu=2)
    elif k<=1024:config.update(cont=True)
    else:config.update(overlap=True,fullpro=True)
    if preset=='compact':
        if n%128:raise ValueError('Compact GEMM requires complete 128-column tiles')
        config.update(block_n=128,stages=2,ctas_per_cu=2)
    if n%config['block_n']:config['block_n']=next((s for s in (128,64) if n%s==0),64)
    if (k+63)//64<config['stages']:config['cont']=False
    return config


def wgrad_config(m,n,preset='default'):
    if preset not in ('default','compact'):raise ValueError('Unknown MegaMoE wgrad occupancy preset')
    bm=next((s for s in (256,128,64) if m%s==0),64)
    bn=next((s for s in (256,128,64) if n%s==0),64)
    if preset=='compact':
        if m%128 or n%128:raise ValueError('Compact wgrad requires complete 128-column tiles')
        if m<=n:bm=128
        else:bn=128
    return dict(block_m=bm,block_n=bn)
