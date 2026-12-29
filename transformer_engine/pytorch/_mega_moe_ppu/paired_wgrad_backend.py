"""Select only explicitly enabled, qualified FP32 expert-gradient kernels."""
import importlib
import os

def selected():
    dynamic = os.environ.get('MEGA_MOE_PAIR_WGRAD_DYNAMIC', '0') == '1'
    waves=int(os.environ.get('MEGA_MOE_PAIR_WGRAD_GRID_WAVES','1'))
    if int(os.environ.get('MEGA_MOE_PAIR_WGRAD_SMS','0')) and waves!=1:
        raise ValueError('An explicit paired SM limit requires the single-wave scheduler')
    if waves not in (0,1,2,4):raise ValueError('Unsupported paired wgrad grid wave count')
    if dynamic and waves!=1:raise ValueError('Dynamic scheduling and static grid waves are mutually exclusive')
    if (dynamic or waves!=1 or int(os.environ.get('MEGA_MOE_PAIR_WGRAD_SMS','0'))) and os.environ.get('MEGA_MOE_PAIR_WGRAD', '0') != '1':
        raise ValueError('Dynamic paired wgrad requires MEGA_MOE_PAIR_WGRAD=1')
    if waves!=1:return importlib.import_module(f'{__package__}.paired_wgrad_waves')
    return importlib.import_module(f'{__package__}.paired_wgrad_dynamic' if dynamic else f'{__package__}.paired_wgrad')
