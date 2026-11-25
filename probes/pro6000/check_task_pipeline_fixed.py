"""010 CPU-only real task/scaffold/render APIs; no backend, GPU or git commit."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import os
import sys
import tomllib

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
out.mkdir(exist_ok=False)
sys.path[:0] = [str(root / 'src'), str(root / 'tests')]
from forgekernel.task import load_task
from forgekernel.runs import new_run
from forgekernel.scaffold import new_operator
from forgekernel import taskcard
from forgekernel.localenv import Machine
from forgekernel.loop import lang_mode
from forgekernel.loop.driver import _bindings, render_prompt, _meta_prompt
from test_loop_driver import _ctx, FakeBackend

# Only synthetic configuration: no local.env, credentials, providers or remote agent.
td = out / 'tasks' / 'sm120_copy'
td.mkdir(parents=True)
(td/'task.toml').write_text('[task]\nlanguage="cuda"\narch="sm120"\n[target]\nms=1.0\ntiming="device"\n')
(td/'description.md').write_text('# Copy\nrun(x) returns a contiguous float32 tensor with the same values.\n')
(td/'shapes.json').write_text('[{"name":"small","axes":{"n":128}}]\n')
task = load_task(td)
assert task.language == 'cuda' and task.loop_language == 'cuda-sol' and task.arch == 'sm120'
run = new_run(task, root=out/'runs', machine=Machine(delivery='local', gpu='0'))
# write_card would git-init/commit: use its original constituent APIs, no monkeypatch.
new_operator(task.name, kernel_file=taskcard.kernel_file(task), base_dir=run.dir, templates_root=root)
card = run.operators_dir/task.name
check = SimpleNamespace(definition={'inputs':{'x':{'shape':['n'],'dtype':'float32'}},'outputs':{'y':{'shape':['n'],'dtype':'float32'}}}, inputs=['x'],outputs=['y'],groups={'small':[]},judge_src='def run(x):\n    return x.clone()\n')
stub = taskcard.render_kernel_stub(task, check)
(card/'kernel.cu').write_text(stub)
problem = taskcard.card_problem(task,check)
(card/'problem-for-check.json').write_text(json.dumps(problem,indent=2))
config_path = taskcard.write_loop_toml(run,task,card,deny=[],ncu=False)
taskcard.write_submit(card,task,Machine(delivery='local',gpu='0'))
config=tomllib.loads(config_path.read_text())['loop']
assert config['language']=='cuda-sol' and config['kb_arch']=='sm120'
assert problem['kernel_file']=='kernel.cu'
# Real loop bindings and CUDA prompt selection, with a fixture backend never invoked.
ctxdir=out/'context';ctxdir.mkdir()
backend=FakeBackend([],[])
ctx=_ctx(ctxdir,backend)
ctx.language=config['language'];ctx.kb_arch=config['kb_arch'];ctx.kernel_file=problem['kernel_file']
ctx.workspace=card;ctx.kb_dir=root/lang_mode.kb_root_name(ctx.language);ctx.meta_dir=root/'meta'
prompt_path=_meta_prompt(ctx,'student_prompt.md')
prompt=render_prompt(prompt_path,_bindings(ctx))
(out/'student-prompt.md').write_text(prompt)
assert prompt_path==root/'meta/cuda/student_prompt.md'
assert str(root/'hw_kb/cuda/sm120') in prompt and 'kernel.cu' in prompt
assert 'CUDA' in prompt and '{KB_ARCH}' not in prompt and '{KB_READ_DIR}' not in prompt
assert not backend.calls
spec=importlib.util.spec_from_file_location('original_card_builder',root/'src/forgekernel/card_template/eval/leaderboard.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
actual=builder.cuda_kernel_flags(stub)
explicit=builder.cuda_kernel_flags(stub.replace('-arch=sm_120', '-gencode=arch=compute_120,code=sm_120'))
assert actual == ['-O3','--use_fast_math','-arch=sm_120'],actual
from forgekernel import leaderboard as export_lb
assert export_lb.cuda_kernel_flags(stub) == actual
assert explicit == ['-O3','--use_fast_math','-gencode=arch=compute_120,code=sm_120']
submit=tomllib.loads((card/'submit.toml').read_text())
result={'kind':'CPU-only task/scaffold configuration; not microbenchmark or model generation','task_language':task.language,'loop_language':config['language'],'kb_arch':config['kb_arch'],'kernel_file':problem['kernel_file'],'prompt_template':str(prompt_path),'prompt_render':'PASS','submit_CUTE_DSL_ARCH':submit['env']['CUTE_DSL_ARCH'],'generated_stub_flags':actual,'explicit_control_flags':explicit,'cuda_arch_propagation':'PASS: task sm120 initial stub explicitly targets sm_120','backend_calls':backend.calls,'git_commit_created':False,'full_write_card_or_forge_run_executed':False}
(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
print('TARGET CONFIGURATION PASS; no LLM, GPU, install or commit')
