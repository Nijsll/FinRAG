import argparse
from tqdm import tqdm
import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer
from utils.evaluate_utils import *
from src.llm_inference import *
from utils.experiment_config import (
    load_local_environment,
    parse_example_ids,
    resolve_google_api_key,
    select_examples,
    write_run_manifest,
)


def load_hf_data(dataset_name, split):
    ds = load_dataset(dataset_name, split=split)
    data = []
    for item in ds:
        item = dict(item)
        item['context'] = json.loads(item['context'])
        item['clauses'] = json.loads(item['clauses'])
        data.append(item)
    return data


def evaluate_seperated_generation(data, response_files, output_path, evaluate_mode, llm_evaluation_model, tokenizer, 
                                extraction_model, extraction_tokenizer, llm_evaluation_model_name, extraction_model_name):
    if evaluate_mode == 'answer':
        for file in response_files:
            print(f"Evaluating {file}")
            with open(file, 'r') as f:
                responses = json.load(f)
            
            ids = [response['id'] for response in responses]
            answers = [response['answer'] for response in responses]
            gt_numerical_values = [item['numerical_values'] for item in data if item['id'] in ids]
            gts, contexts = get_ground_truth(data, ids)
            
            res = evaluate_answers(data, ids, contexts, answers, gts, gt_numerical_values, llm_evaluation_model, llm_evaluation_model_name, tokenizer)
            
            with open(os.path.join(output_path, 'answer_' + file.split('/')[-1]), 'w') as f:
                json.dump(res, f, indent=4)

    elif evaluate_mode == 'attribution':
        for file in response_files:
            print(f"Evaluating {file}")
            with open(file, 'r') as f:
                responses = json.load(f)
            
            ids = [response['id'] for response in responses]
            attributions = [response['attribution'] for response in responses]
            att_gts = get_attributions_ground_truth(data, ids)
            
            res = evaluate_attributions(data, ids, attributions, att_gts, extraction_model, extraction_model_name, extraction_tokenizer)
            
            with open(os.path.join(output_path, 'attribution_' + file.split('/')[-1]), 'w') as f:
                json.dump(res, f, indent=4)

    elif evaluate_mode == 'both':
        for file in response_files:
            print(f"Evaluating {file}")
            with open(file, 'r') as f:
                responses = json.load(f)
            
            # Get all required data
            ids = [response['id'] for response in responses]
            answers = [response['answer'] for response in responses]
            gt_numerical_values = [item['numerical_values'] for item in data if item['id'] in ids]
            attributions = [response['attribution'] for response in responses]
            gts, contexts = get_ground_truth(data, ids)
            att_gts = get_attributions_ground_truth(data, ids)
            
            # Evaluate both answers and attributions
            answer_res = evaluate_answers(data, ids, contexts, answers, gts, gt_numerical_values, llm_evaluation_model, llm_evaluation_model_name, tokenizer)
            attribution_res = evaluate_attributions(data, ids, attributions, att_gts, extraction_model, extraction_model_name, extraction_tokenizer)
            
            # Save results
            with open(os.path.join(output_path, 'answer_' + file.split('/')[-1]), 'w') as f:
                json.dump(answer_res, f, indent=4)
            with open(os.path.join(output_path, 'attribution_' + file.split('/')[-1]), 'w') as f:
                json.dump(attribution_res, f, indent=4)


def evaluate_iterative_generation(data, response_files, output_path, evaluate_mode, llm_evaluation_model, tokenizer, extraction_model, extraction_tokenizer, llm_evaluation_model_name, extraction_model_name, last_iteration):
    if evaluate_mode == 'answer':
        for file in response_files:
            print(f"Evaluating {file}")
            with open(file, 'r') as f:
                responses = json.load(f)
            
            ids = [response[-1]['id'] for response in responses]
            gt_numerical_values = [item['numerical_values'] for item in data if item['id'] in ids]
            gts, contexts = get_ground_truth(data, ids)

            # select the first or last iteration as the final generation
            if last_iteration:
                llm_generations = [response[-1]['model_output'] for response in responses]
            else:
                llm_generations = [response[0]['model_output'] for response in responses]
            extractions = extract_iteration_outputs(llm_generations, extraction_model, extraction_model_name, extraction_tokenizer)
            answers = []
            for e, gt in zip(extractions, gts):
                answer, _, _, _, _ = answer_attribution_extraction(e, gt)
                answers.append(answer)
            
            res = evaluate_answers(data, ids, contexts, answers, gts, gt_numerical_values, llm_evaluation_model, llm_evaluation_model_name, tokenizer)
            
            with open(os.path.join(output_path, 'answer_' + file.split('/')[-1]), 'w') as f:
                json.dump(res, f, indent=4)
    elif evaluate_mode == 'attribution':
        for file in response_files:
            print(f"Evaluating {file}")
            with open(file, 'r') as f:
                responses = json.load(f)
            
            ids = [response[0]['id'] for response in responses]
            att_gts = get_attributions_ground_truth(data, ids)

            # select the first or last iteration as the final generation
            if last_iteration:
                llm_generations = [response[-1]['model_output'] for response in responses]
            else:
                llm_generations = [response[0]['model_output'] for response in responses]
            extractions = extract_iteration_outputs(llm_generations, extraction_model, extraction_model_name, extraction_tokenizer)

            res = evaluate_iterative_attributions(ids, llm_generations, extractions, att_gts)
            
            with open(os.path.join(output_path, 'attribution_' + file.split('/')[-1]), 'w') as f:
                json.dump(res, f, indent=4)
    elif evaluate_mode == 'both':
        for file in response_files:
            print(f"Evaluating {file}")
            with open(file, 'r') as f:
                responses = json.load(f)
            
            ids = [response[0]['id'] for response in responses]
            gt_numerical_values = [item['numerical_values'] for item in data if item['id'] in ids]
            gts, contexts = get_ground_truth(data, ids)
            att_gts = get_attributions_ground_truth(data, ids)

            # select the first or last iteration as the final generation
            if last_iteration:
                llm_generations = [response[-1]['model_output'] for response in responses]
            else:
                llm_generations = [response[0]['model_output'] for response in responses]
            extractions = extract_iteration_outputs(llm_generations, extraction_model, extraction_model_name, extraction_tokenizer)
            answers = []
            for e, gt in zip(extractions, gts):
                answer, _, _, _, _ = answer_attribution_extraction(e, gt)
                answers.append(answer)
            
            answer_res = evaluate_answers(data, ids, contexts, answers, gts, gt_numerical_values, llm_evaluation_model, llm_evaluation_model_name, tokenizer)
            attribution_res = evaluate_iterative_attributions(ids, llm_generations, extractions, att_gts)
            
            if last_iteration:
                with open(os.path.join(output_path, 'answer_last_iteration_' + file.split('/')[-1]), 'w') as f:
                    json.dump(answer_res, f, indent=4)
                with open(os.path.join(output_path, 'attribution_last_iteration_' + file.split('/')[-1]), 'w') as f:
                    json.dump(attribution_res, f, indent=4)
            else:
                with open(os.path.join(output_path, 'answer_first_iteration_' + file.split('/')[-1]), 'w') as f:
                    json.dump(answer_res, f, indent=4)
                with open(os.path.join(output_path, 'attribution_first_iteration_' + file.split('/')[-1]), 'w') as f:
                    json.dump(attribution_res, f, indent=4)


if __name__ == '__main__':
    load_local_environment()
    parser = argparse.ArgumentParser()
    # dataset config
    parser.add_argument('--dataset_name', type=str, default='Dragongon/FinLFQA')
    parser.add_argument('--split', type=str, default='test')
    # llm generation directory
    parser.add_argument('--response_path', type=str, default='outputs/separated')
    parser.add_argument('--output_path', type=str, default='evaluated_outputs/separated')
    parser.add_argument('--sample_limit', type=int, default=None,
                        help='Optional deterministic sample size matching the generation pilot')
    parser.add_argument('--example_ids', type=str, default='',
                        help='Optional comma-separated dataset IDs to evaluate')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--source_document_scope', choices=['context', 'full_reports'], default='context')
    parser.add_argument('--prompt_version', type=str, default='finlfqa-evaluation-v1')

    # model config
    # evaluate mode
    parser.add_argument('--evaluate_mode', type=str, choices=['answer', 'attribution', 'both'], default='both')
    # set this param if requiring to extract content / attribution from the results
    parser.add_argument('--extraction_model_name', type=str, default='gpt-4o-mini')
    # set this param if using LLM-as-a-judge evaluation
    parser.add_argument('--llm_evaluation_model_name', type=str, default='gpt-4o-mini')
    # set this param if using the last iteration of the LLM model as the final generation
    parser.add_argument('--last_iteration', type=bool, default=False)

    # api config
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--api_base", type=str, default="")
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--requests_per_minute", type=int, default=200)

    # if using vllm models as a judge
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_model_len", type=int, default=-1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95)

    args = parser.parse_args()
    requested_example_ids = parse_example_ids(args.example_ids)
    if args.api and any('gemini' in name.lower() for name in
                        [args.llm_evaluation_model_name, args.extraction_model_name]):
        args.api_key = resolve_google_api_key(args.api_key)
        if not args.api_key:
            parser.error('Gemini API selected for evaluation but no key was found; set GOOGLE_API_KEY in .env or the environment, or pass --api_key.')

    try:
        gpu_count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    except KeyError:
        gpu_count = None

    # create output directory if not exists
    os.makedirs(args.output_path, exist_ok=True)

    # load data
    data = load_hf_data(args.dataset_name, args.split)
    data = select_examples(data, args.sample_limit, requested_example_ids, args.seed)
    write_run_manifest(args.output_path, {
        'pipeline': 'finlfqa_evaluation',
        'dataset_name': args.dataset_name,
        'split': args.split,
        'source_document_scope': args.source_document_scope,
        'prompt_version': args.prompt_version,
        'evaluator_model_name': args.llm_evaluation_model_name,
        'extraction_model_name': args.extraction_model_name,
        'seed': args.seed,
        'sample_limit': args.sample_limit,
        'requested_example_ids': sorted(requested_example_ids) if requested_example_ids else None,
        'evaluate_mode': args.evaluate_mode,
        'response_path': args.response_path,
        'last_iteration': args.last_iteration,
        'api': args.api,
        'max_tokens': args.max_tokens,
    }, [item['id'] for item in data])

    # load all files in the response path
    response_files = [
        os.path.join(args.response_path, file)
        for file in os.listdir(args.response_path)
        if file.lower().endswith('.json') and not file.endswith('.run_manifest.json')
    ]

    # load model
    if args.llm_evaluation_model_name:
        if args.api:
            tokenizer = ''
            if 'gpt' in args.llm_evaluation_model_name.lower():
                llm_evaluation_model = GPTInference(args.llm_evaluation_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
            elif 'claude' in args.llm_evaluation_model_name.lower():
                llm_evaluation_model = ClaudeInference(args.llm_evaluation_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
            elif 'gemini' in args.llm_evaluation_model_name.lower():
                llm_evaluation_model = GeminiInference(args.llm_evaluation_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
            else:
                llm_evaluation_model = APIInference(args.llm_evaluation_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
        else:
            llm_evaluation_model = VLLMInference(args.llm_evaluation_model_name, gpu_count, args.gpu_memory_utilization, args.max_tokens, args.max_model_len)
            tokenizer = AutoTokenizer.from_pretrained(args.llm_evaluation_model_name, verbose=False, trust_remote_code=True)
            tokenizer.use_default_system_prompt = True
    
    if args.extraction_model_name:
        if args.llm_evaluation_model_name == args.extraction_model_name:
            extraction_model = llm_evaluation_model
            extraction_tokenizer = tokenizer
        else:
            if args.api:
                tokenizer = ''
                if 'gpt' in args.extraction_model_name.lower():
                    extraction_model = GPTInference(args.extraction_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
                elif 'claude' in args.extraction_model_name.lower():
                    extraction_model = ClaudeInference(args.extraction_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
                elif 'gemini' in args.extraction_model_name.lower():
                    extraction_model = GeminiInference(args.extraction_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
                else:
                    extraction_model = APIInference(args.extraction_model_name, args.api_key, args.requests_per_minute, args.max_tokens)

    if args.response_path.split('/')[-1] == 'separated':
        evaluate_seperated_generation(data, response_files, args.output_path, args.evaluate_mode, llm_evaluation_model, tokenizer, extraction_model, extraction_tokenizer, args.llm_evaluation_model_name, args.extraction_model_name)
    elif args.response_path.split('/')[-1] == 'iterative':
        evaluate_iterative_generation(data, response_files, args.output_path, args.evaluate_mode, llm_evaluation_model, tokenizer, extraction_model, extraction_tokenizer, args.llm_evaluation_model_name, args.extraction_model_name, args.last_iteration)
    else:
        raise ValueError("Invalid generative mode evaluation")
