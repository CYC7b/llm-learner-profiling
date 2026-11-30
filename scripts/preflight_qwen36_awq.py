#!/usr/bin/env python3
"""Check the replacement checkpoint's native loader without allocating a GPU."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learner_profiling.io import read_json, write_json
from learner_profiling.backends import VLLMBackend
from learner_profiling.model_profiles import QWEN_AWQ_PROFILE


def preflight(config):
    import torch
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.reasoning import ReasoningParserManager
    from vllm.transformers_utils.config import get_config
    if config.get('model_profile') != QWEN_AWQ_PROFILE:
        raise ValueError('Expected the selected Qwen3.6 AWQ INT4 profile')
    backend = VLLMBackend(config)
    native = get_config(config['model'], trust_remote_code=False,
                        revision=config['revision'], config_format='hf')
    context = SimpleNamespace(model_impl='vllm', convert_type='none', runner_type='generate', hf_config=native)
    model_class, arch = ModelRegistry.resolve_model_cls(native.architectures, context)
    quant_class = get_quantization_config(config['quantization'])
    quant = quant_class.from_config(read_json(Path(config['model'])/'config.json')['quantization_config'])
    if quant.get_min_capability() > 80 or torch.bfloat16 not in quant.get_supported_act_dtypes():
        raise ValueError('Quantization excludes A100 SM80/BF16')
    engine_args = EngineArgs(model=config['model'], tokenizer=config['tokenizer'],
        revision=config['revision'], tokenizer_revision=config['tokenizer_revision'],
        quantization=config['quantization'], dtype=config['dtype'],
        max_model_len=config['max_model_len'], tensor_parallel_size=1,
        seed=config['seed'], **config['engine_options'])
    parser_class = ReasoningParserManager.get_reasoning_parser(config['reasoning_parser'])
    parser = parser_class(backend.tokenizer, chat_template_kwargs=config['chat_template_kwargs'])
    tokens = backend.tokens([{'role':'user','content':'Return exactly {"status":"ready"}.'}])
    return {'passed':bool(tokens), 'scope':'Native CPU loader and tokenizer only; no GPU execution',
        'model_profile':QWEN_AWQ_PROFILE, 'architecture':arch, 'model_class':model_class.__name__,
        'native_config_class':type(native).__name__, 'quantization_class':quant_class.__name__,
        'quantization':config['quantization'], 'supports_sm80_bf16':True,
        'reasoning_parser_class':type(parser).__name__, 'prompt_tokens':len(tokens),
        'weight_and_tokenizer_files_present':True, 'engine_args_accepted':True,
        'engine_constructed':backend.engine is not None,
        'kv_cache_dtype':engine_args.kv_cache_dtype, 'gpu_validated':False,
        'full_128k_capacity_validated':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Refusing to overwrite preflight report')
    report=preflight(read_json(args.config))
    write_json(args.output,report)
    if not report['passed']:raise SystemExit('Native preflight failed')
    print('Native AWQ INT4 loader, tokenizer, parser and A100 dtype checks passed',flush=True)

if __name__=='__main__':main()
