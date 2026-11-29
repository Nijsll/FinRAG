import argparse
from tqdm import tqdm
import json
import os
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
from datasets import load_dataset
from transformers import AutoTokenizer

from src.generation import SeperatedGeneration, IterativeGeneration
from src.llm_inference import *
from utils.code_execution import get_code_execution_results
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


if __name__ == '__main__':
    load_local_environment()
    parser = argparse.ArgumentParser()
    # dataset config
    parser.add_argument('--dataset_name', type=str, default='Dragongon/FinLFQA')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--output_path', type=str, default='outputs')
    parser.add_argument('--sample_limit', type=int, default=None,
                        help='Optional deterministic sample size for pilot runs')
    parser.add_argument('--example_ids', type=str, default='',
                        help='Optional comma-separated dataset IDs to run')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--source_document_scope', choices=['context', 'full_reports'], default='context',
                        help='Document scope recorded in the run manifest; current code uses benchmark context')
    parser.add_argument('--edit_model_name', type=str, default='gemini-3.5-flash-lite')
    parser.add_argument('--embedding_model_name', type=str, default='')
    parser.add_argument('--retrieval_top_k', type=int, default=5)
    parser.add_argument('--chunk_size', type=int, default=1000)
    parser.add_argument('--prompt_version', type=str, default='finlfqa-default-v1')
    parser.add_argument('--evaluator_model_name', type=str, default='gpt-4o-mini')

    # model config
    parser.add_argument('--model_name', type=str, default='gpt-4o')

    # api config
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--api_base", type=str, default="")
    parser.add_argument("--api_key", type=str, default="")
    parser.add_argument("--requests_per_minute", type=int, default=100)

    # inference config
    parser.add_argument('--generative_mode', type=str, default='separated', choices=['separated', 'iterative'])
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_model_len", type=int, default=-1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95)
    parser.add_argument("--iterative_extraction_model_name", type=str, default='gpt-4o')
    parser.add_argument("--feedback_model_name", type=str, default='gpt-4o')
    parser.add_argument("--iterative_max_iterations", type=int, default=3)

    args = parser.parse_args()
    requested_example_ids = parse_example_ids(args.example_ids)

    api_model_names = [args.model_name, args.iterative_extraction_model_name, args.feedback_model_name]
    if args.api and any('gemini' in name.lower() for name in api_model_names):
        args.api_key = resolve_google_api_key(args.api_key)
        if not args.api_key:
            parser.error('Gemini API selected but no key was found; set GOOGLE_API_KEY in .env or the environment, or pass --api_key.')

    try:
        gpu_count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    except KeyError:
        gpu_count = None

    # create output directory if not exists
    run_output_path = os.path.join(args.output_path, args.generative_mode)
    os.makedirs(run_output_path, exist_ok=True)

    # load data
    data = load_hf_data(args.dataset_name, args.split)
    data = select_examples(data, args.sample_limit, requested_example_ids, args.seed)
    write_run_manifest(run_output_path, {
        'pipeline': 'finlfqa_generation',
        'dataset_name': args.dataset_name,
        'split': args.split,
        'source_document_scope': args.source_document_scope,
        'model_name': args.model_name,
        'edit_model_name': args.edit_model_name,
        'embedding_model_name': args.embedding_model_name,
        'retrieval_top_k': args.retrieval_top_k,
        'chunk_size': args.chunk_size,
        'prompt_version': args.prompt_version,
        'evaluator_model_name': args.evaluator_model_name,
        'seed': args.seed,
        'sample_limit': args.sample_limit,
        'requested_example_ids': sorted(requested_example_ids) if requested_example_ids else None,
        'generative_mode': args.generative_mode,
        'api': args.api,
        'max_tokens': args.max_tokens,
        'max_model_len': args.max_model_len,
        'iterative_extraction_model_name': args.iterative_extraction_model_name,
        'feedback_model_name': args.feedback_model_name,
        'iterative_max_iterations': args.iterative_max_iterations,
    }, [item['id'] for item in data],
       filename=args.model_name.split('/')[-1] + '.run_manifest.json')

    # load model
    if args.api:
        tokenizer = ''
        if 'gpt' in args.model_name.lower():
            model = GPTInference(args.model_name, args.api_key, args.requests_per_minute, args.max_tokens)
        elif 'claude' in args.model_name.lower():
            model = ClaudeInference(args.model_name, args.api_key, args.requests_per_minute, args.max_tokens)
        elif 'gemini' in args.model_name.lower():
            model = GeminiInference(args.model_name, args.api_key, args.requests_per_minute, args.max_tokens)
        else:
            model = APIInference(args.model_name, args.api_key, args.requests_per_minute, args.max_tokens)
    else:
        model = VLLMInference(args.model_name, gpu_count, args.gpu_memory_utilization, args.max_tokens, args.max_model_len)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, verbose=False, trust_remote_code=True)
        tokenizer.use_default_system_prompt = True

    if args.generative_mode == 'separated':
        seperated_generation = SeperatedGeneration(args.model_name, tokenizer)
        # Fisrt step: Answer Generation
        answer_generation_inputs = seperated_generation.answer_generation(data)
        answers = model.generate_response(answer_generation_inputs)

        # Second step: Attribution Generation
        attribution_generation_inputs = seperated_generation.attribution_generation(data, answers)
        attributions = model.generate_response(attribution_generation_inputs)

        # Save the result
        outputs = []
        ids = [item['id'] for item in data]
        for answer_input, answer, attribution_input, attribution, id in zip(answer_generation_inputs, answers, attribution_generation_inputs, attributions, ids):
            outputs.append({
                'id': id,
                'answer_input': answer_input,
                'answer': answer,
                'attribution_input': attribution_input,
                'attribution': attribution
            })
        with open(run_output_path + '/' + args.model_name.split('/')[-1] + '.json', 'w') as f:
            json.dump(outputs, f, indent=4)

    elif args.generative_mode == 'iterative':
        if args.iterative_extraction_model_name == args.model_name:
            extraction_tokenizer = tokenizer
            extraction_model = model
        else:
            if 'gpt' in args.iterative_extraction_model_name:
                extraction_tokenizer = ''
                extraction_model = GPTInference(args.iterative_extraction_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
            else:
                extraction_tokenizer = ''
                extraction_model = APIInference(args.iterative_extraction_model_name, args.api_key, args.requests_per_minute, args.max_tokens)

        if args.feedback_model_name == args.model_name:
            feedback_tokenizer = tokenizer
            feedback_model = model
        else:
            if 'gpt' in args.feedback_model_name:
                feedback_tokenizer = ''
                feedback_model = GPTInference(args.feedback_model_name, args.api_key, args.requests_per_minute, args.max_tokens)
            else:
                feedback_tokenizer = ''
                feedback_model = APIInference(args.feedback_model_name, args.api_key, args.requests_per_minute, args.max_tokens)

        iterative_generation = IterativeGeneration(args.model_name, tokenizer, args.iterative_extraction_model_name, extraction_tokenizer, args.feedback_model_name, feedback_tokenizer)
        is_complete = False
        num_iteration = 0

        current_indices = list(range(len(data)))  # Keep track of original indices
        outputs = [[] for _ in range(len(data))]  # Store outputs in original order
        solved_mask = [False] * len(data)  # Track which items are solved
        ids = [item['id'] for item in data]
        current_feedbacks = []
        current_answers = []
        current_data = data
        while not is_complete and num_iteration < args.iterative_max_iterations:
            print(f"Starting iteration {num_iteration + 1}")
            
            # Generate answer with attributions
            model_inputs = iterative_generation.generate_model_inputs(current_data, current_answers, current_feedbacks)
            model_outputs = model.generate_response(model_inputs)

            # Get execution results of code
            extraction_inputs = iterative_generation.get_code_blocks(model_outputs)
            extraction_outputs = extraction_model.generate_response(extraction_inputs)
            execution_results = get_code_execution_results(extraction_outputs)
            add_code_results_inputs = iterative_generation.add_code_execution_results(model_outputs, execution_results)
            model_outputs = extraction_model.generate_response(add_code_results_inputs)

            # Feedback generation
            feedback_inputs = iterative_generation.generate_feedback_inputs(current_data, model_outputs)
            feedback_outputs = feedback_model.generate_response(feedback_inputs)
            
            # Process all feedback and update solved status
            for i, (orig_idx, feedback) in enumerate(zip(current_indices, feedback_outputs)):
                outputs[orig_idx].append({
                    'id': ids[orig_idx],
                    'iteration': num_iteration,
                    'model_input': model_inputs[i],
                    'model_output': model_outputs[i],
                    'feedback_input': feedback_inputs[i],
                    'feedback_output': feedback
                })
                
                # Check if this item is solved based on feedback
                if iterative_generation.is_solved(feedback):
                    solved_mask[orig_idx] = True

            # Filter out solved items for next iteration
            new_data = []
            new_indices = []
            new_feedbacks = []
            new_answers = []
            for i, (item, idx, solved) in enumerate(zip(current_data, current_indices, solved_mask)):
                if not solved_mask[idx]:  # Check solved status using original index
                    new_data.append(item)
                    new_indices.append(idx)
                    new_feedbacks.append(feedback_outputs[i])
                    new_answers.append(model_outputs[i])
            
            # Update current data and indices
            current_data = new_data
            current_indices = new_indices
            current_feedbacks = new_feedbacks
            current_answers = new_answers
            
            # Check if all items are solved
            is_complete = all(solved_mask)
            num_iteration += 1
            
            print(f"Iteration {num_iteration} complete. {len(new_data)} items remaining.")

        with open(run_output_path + '/' + args.model_name.split('/')[-1] + '.json', 'w') as f:
            json.dump(outputs, f, indent=4)
