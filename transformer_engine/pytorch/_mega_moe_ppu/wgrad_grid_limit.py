"""Opt-in CTA grid cap without modifying DeepGEMM's process-wide SM limit."""
import os


def launch_sms(native_sms):
    native_sms=int(native_sms)
    requested=int(os.environ.get('MEGA_MOE_PAIR_WGRAD_SMS','0'))
    if native_sms<=0 or requested<0 or requested>native_sms:
        raise ValueError('Paired wgrad SM limit must be zero (default) or within native SM count')
    return requested or native_sms
