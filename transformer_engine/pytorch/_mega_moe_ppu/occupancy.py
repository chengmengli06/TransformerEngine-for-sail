"""Opt-in resource presets for measured communication/GEMM coexistence."""

def gemm_config(n,k,transpose,preset='default'):
    if preset not in ('default','compact'):raise ValueError('Unknown MegaMoE GEMM occupancy preset')
    if preset == "compact" and n % 128:
        raise ValueError("Compact GEMM requires complete 128-column tiles")
    if (k <= 512 or preset == "compact") and n % 128 == 0:
        return dict(block_m=256, block_n=128, stages=2, ctas_per_cu=2)
    width = next((size for size in (256, 128) if n % size == 0), 64)
    config = dict(block_m=256, block_n=width, stages=3)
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
