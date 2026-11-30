"""Native vLLM 0.28 Harmony constraints, budget boundaries and answer parsing.

The offline LLM API does not perform the chat server's Harmony conversion.
Use the same public parser conversion explicitly; never treat analysis as JSON.
Imports are lazy so importing the runner does not initialize CUDA.
"""
from copy import deepcopy

START = "<|channel|>analysis<|message|>"
# Match the JSON final header produced by HarmonyParser.adjust_request exactly.
END = "<|end|><|start|>assistant<|channel|>final <|constrain|>json<|message|>"
FINAL = "<|channel|>final"


def configure(source):
    config = deepcopy(source)
    config.update(reasoning_parser="openai_gptoss", reasoning_output_mode="harmony",
                  reasoning_delimiter=None, skip_special_tokens=False,
                  reasoning_start_str=START, reasoning_end_str=END)
    return config


def validate(config):
    if (config.get("model_identity", {}).get("model_type") != "gpt_oss"
            or config.get("vllm_version") != "0.28.0+cu129"
            or config.get("reasoning_parser") != "openai_gptoss"
            or config.get("skip_special_tokens") is not False
            or config.get("reasoning_start_str") != START
            or config.get("reasoning_end_str") != END
            or config.get("reasoning_delimiter") is not None):
        raise ValueError("Harmony output requires pinned GPT-OSS/vLLM 0.28 native budget boundaries")


def parser_for(tokenizer):
    from vllm.parser.harmony import HarmonyParser
    from vllm.reasoning.gptoss_reasoning_parser import GptOssReasoningParser
    parser = HarmonyParser(tokenizer)
    parser.reasoning_parser = GptOssReasoningParser(tokenizer)
    return parser


def structured_outputs(tokenizer, schema):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    request = ChatCompletionRequest(model="gpt-oss-20b", messages=[],
                                    structured_outputs={"json": schema})
    adjusted = parser_for(tokenizer).adjust_request(request).extract_structured_outputs()
    if adjusted is None or adjusted.json is not None or not adjusted.structural_tag:
        raise ValueError("vLLM did not convert JSON into a native Harmony structural tag")
    return adjusted


def _contains(ids, sequence):
    return any(ids[i:i + len(sequence)] == sequence
               for i in range(len(ids) - len(sequence) + 1))


def channels(tokenizer, output):
    from openai_harmony import HarmonyError
    ids = list(output.token_ids)
    final_ids = tokenizer.encode(FINAL, add_special_tokens=False)
    # HarmonyParser's recovery can relabel an unfinished header as final. Keep
    # truncated analysis an ordinary empty-answer parse failure instead.
    if not _contains(ids, final_ids):
        return {"text": "", "reasoning": output.text}
    try:
        reasoning, answer, tools = parser_for(tokenizer).parse(
            output.text, None, model_output_token_ids=ids)
        if tools:
            raise ValueError("Unexpected tool call in the profiling JSON response")
        return {"text": answer or "", "reasoning": reasoning}
    except (HarmonyError, ValueError, RuntimeError) as error:
        return {"text": "", "reasoning": output.text,
                "reasoning_parse_error": f"{type(error).__name__}: {error}"}
