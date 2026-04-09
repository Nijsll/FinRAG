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
    parser = argparse.ArgumentParser()
    # dataset config
    parser.add_argument('--dataset_name', type=str, default='Dragongon/FinLFQA')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--output_path', type=str, default='outputs')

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

    try:
        gpu_count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    except KeyError:
        gpu_count = None

    # create output directory if not exists
    os.makedirs(os.path.join(args.output_path, args.generative_mode), exist_ok=True)

    # load data
    data = load_hf_data(args.dataset_name, args.split)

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
        with open(args.output_path + '/' + args.generative_mode + '/' + args.model_name.split('/')[-1] + '.json', 'w') as f:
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

        with open(args.output_path + '/' + args.generative_mode + '/' + args.model_name.split('/')[-1] + '.json', 'w') as f:
            json.dump(outputs, f, indent=4)