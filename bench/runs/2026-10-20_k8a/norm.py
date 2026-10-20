import sys
short=lambda k:k.replace('de_dispatch_stall_cycle_dynamic_tokens_part1.','d1.').replace('de_dispatch_stall_cycle_dynamic_tokens_part2.','d2.').replace('ex_no_retire.','nr.').replace('_rsrc_stall','')
for l in sys.stdin:
    p=l.split(); d=dict(x.split('=',1) for x in p[3:] if '=' in x); cyc=float(d.pop('cycles'))
    ns=d.pop('ns')
    print('%-16s %s %-4s ns=%7s '%(p[0],p[1],p[2],ns)+' '.join('%s %.3f'%(short(k),float(v)/cyc) for k,v in d.items()))
