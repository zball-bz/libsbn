set pagination off
set confirm off
set print thread-events off
set disable-randomization off
set startup-with-shell off
set debuginfod enabled off
python
import gdb,os,json
recipe=0
class Roots(gdb.Breakpoint):
 def stop(self):
  global recipe
  recipe=int(gdb.parse_and_eval('$rdx'));self.enabled=False
  return False
Roots('*0x7034f0',internal=True)
end
break *0x730020
run
python
assert recipe
json.dump({'pid':gdb.selected_inferior().pid,'recipe':recipe},open(os.environ['YC_PIDFILE'],'w'))
helper=os.environ['YC_HELPER'];h=gdb.parse_and_eval('(void*)dlopen('+json.dumps(helper)+',2)')
if int(h)==0:raise gdb.GdbError('helper dlopen failed')
gdb.execute('set yc_root_recipe = (unsigned long*)'+hex(recipe))
gdb.execute('disable breakpoints')
gdb.execute('set $rip = (void*)yc_newton_entry')
end
detach
quit
