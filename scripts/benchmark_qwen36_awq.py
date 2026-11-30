#!/usr/bin/env python3
"""Sweep A100 scheduling for the AWQ checkpoint using synthetic JSON requests.

Fresh engines per variant; separate cold/warm prefix measurements. These are
short-output throughput probes, not profiling quality or full-context results.
"""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import read_json, write_json, loads
from learner_profiling.synthetic import runtime_settings


def variant(args):
    from learner_profiling.backends import VLLMBackend
    from learner_profiling.model_profiles import QWEN_AWQ_PROFILE
    from scripts.smoke_model_profile import PROBE_SCHEMA
    cfg=deepcopy(read_json(args.config))
    if cfg.get('model_profile')!=QWEN_AWQ_PROFILE:raise ValueError('Expected Qwen3.6 AWQ INT4')
    cfg.update(compile_known_fields=False,max_tokens=args.output_tokens)
    if cfg.get('thinking_token_budget') is not None:
        cfg['thinking_token_budget']=min(cfg['thinking_token_budget'],64,args.output_tokens)
    cfg['engine_options'].update(max_num_seqs=args.variant_seqs,
        max_num_batched_tokens=args.variant_tokens,max_cudagraph_capture_size=args.variant_seqs,
        enforce_eager=False,enable_chunked_prefill=True,enable_prefix_caching=True)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'runtime_config.json',cfg)
    report={'passed':False,'scope':'Synthetic fixed-input, short-output JSON throughput only',
        'formal_result':False,'full_128k_capacity_validated':False,
        'runtime_settings':runtime_settings(cfg),'variants':[],
        'max_num_seqs':args.variant_seqs,'max_num_batched_tokens':args.variant_tokens}
    write_json(args.output/'report.json',report)
    started=time.perf_counter()
    try:
        backend=VLLMBackend(cfg,PROBE_SCHEMA)
        text='这是吞吐测试的背景文本，不影响答案。'
        text_ids=backend.tokenizer.encode(text,add_special_tokens=False)
        body=backend.tokenizer.decode((text_ids*(args.input_tokens//len(text_ids)+1))[:args.input_tokens])
        messages=[[{'role':'system','content':'Return exactly {"status":"ready"} in your final answer.'},
            {'role':'user','content':f'Request {i}. Context follows:\n{body}\nReturn the requested JSON.'}]
            for i in range(args.variant_seqs)]
        ids=[backend.tokens(m) for m in messages]
        if max(map(len,ids))+args.output_tokens>cfg['max_model_len']:
            raise ValueError('Requested benchmark exceeds the context cap')
        backend._ensure_engine(cfg)
        report['startup_seconds']=time.perf_counter()-started
        import torch
        report['gpu']=torch.cuda.get_device_name(0)
        report['gpu_total_bytes']=torch.cuda.get_device_properties(0).total_memory
        report['input_tokens']=[len(x) for x in ids]
        for trial in range(args.trials):
            if not backend.engine.reset_prefix_cache():raise ValueError('Cannot reset prefix cache for cold measurement')
            for mode in ('cold_prefix','warm_prefix'):
                started=time.perf_counter()
                outputs=backend.engine.generate([{'prompt_token_ids':x} for x in ids],
                    backend._sampling_params_for(cfg),use_tqdm=False)
                elapsed=time.perf_counter()-started
                good=0;valid_tokens=0;total_tokens=0
                for output in outputs:
                    response=backend._pack_output(output.outputs[0],cfg)
                    n=len(response['token_ids']);total_tokens+=n
                    try:passed=loads(response['text'])=={'status':'ready'}
                    except (ValueError,TypeError):passed=False
                    if passed:good+=1;valid_tokens+=n
                report['variants'].append({'trial':trial+1,'prefix':mode,'seconds':elapsed,
                    'valid_requests':good,'requests':len(ids),'output_tokens':total_tokens,
                    'effective_output_tokens_per_second':valid_tokens/elapsed,
                    'output_tokens_per_second':total_tokens/elapsed})
                write_json(args.output/'report.json',report)
        report['passed']=all(x['valid_requests']==x['requests'] for x in report['variants'])
    except Exception as e:
        report['error']={'type':type(e).__name__,'message':str(e)}
        write_json(args.output/'report.json',report)
        raise
    write_json(args.output/'report.json',report)
    if not report['passed']:raise SystemExit('Some benchmark answers failed JSON validation')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--concurrencies',type=int,nargs='+',default=[8,16,32])
    p.add_argument('--batched-tokens',type=int,nargs='+',default=[8192,16384])
    p.add_argument('--input-tokens',type=int,default=8192)
    p.add_argument('--output-tokens',type=int,default=256)
    p.add_argument('--trials',type=int,default=2)
    p.add_argument('--variant-seqs',type=int)
    p.add_argument('--variant-tokens',type=int)
    args=p.parse_args()
    numbers=args.concurrencies+args.batched_tokens+[args.input_tokens,args.output_tokens,args.trials]
    if any(n<1 for n in numbers):p.error('All probe limits must be positive')
    if args.variant_seqs is not None:
        if args.variant_tokens is None:p.error('--variant-tokens is required for a variant')
        variant(args);return
    if args.output.exists():raise ValueError('Refusing to overwrite benchmark results')
    args.output.mkdir(parents=True)
    rows=[]
    for seqs,tokens in product(args.concurrencies,args.batched_tokens):
        target=args.output/f'seqs{seqs}_tokens{tokens}'
        command=[sys.executable,str(Path(__file__).resolve()),'--config',str(args.config.resolve()),
            '--output',str(target),'--variant-seqs',str(seqs),'--variant-tokens',str(tokens),
            '--input-tokens',str(args.input_tokens),'--output-tokens',str(args.output_tokens),'--trials',str(args.trials)]
        with (args.output/f'{target.name}.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        r=read_json(target/'report.json') if (target/'report.json').exists() else {'passed':False}
        cold=[x['effective_output_tokens_per_second'] for x in r.get('variants',[]) if x['prefix']=='cold_prefix']
        rows.append({'max_num_seqs':seqs,'max_num_batched_tokens':tokens,'passed':r['passed'],
            'exit_code':result.returncode,'mean_cold_effective_tokens_per_second':sum(cold)/len(cold) if cold else 0,
            'report':str(target/'report.json')})
    passed=[x for x in rows if x['passed'] and x['exit_code']==0]
    write_json(args.output/'summary.json',{'scope':'Synthetic short-output probes; retest real profiling workload before adoption',
        'candidates':rows,'best_measured_candidate':max(passed,key=lambda x:x['mean_cold_effective_tokens_per_second']) if passed else None})
    if not passed:raise SystemExit('No scheduling variant passed')

if __name__=='__main__':main()
