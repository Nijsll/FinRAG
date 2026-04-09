from tqdm import tqdm
import json
import ast
import re

from src.prompts import EvaluationPromptTemplates
from src.prompts import ExtractNumericalValues
from utils.message_formatting import apply_chat_template
from utils.code_execution import get_code_execution_results
from utils.message_formatting import format_paragraphs, format_context
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn
import re
from src.llm_inference import *

def process_value(x):
    x = x.strip().replace('(', '').replace(')', '').replace('[', '').replace(']', '')
    if '%' in x:
        return float(x.replace('%', '')) / 100
    return float(x)

def compare_with_tolerance(val1, val2, rel_tolerance=1e-2, abs_tolerance=1e-5, scales=[1, 100, 1000, 1000000, 0.01, 0.001, 0.000001]):
    for scale in scales:
        scaled_val1 = val1 * scale
        if abs(scaled_val1 - val2) <= max(abs_tolerance, rel_tolerance * max(abs(scaled_val1), abs(val2))):
            return True
    return False

def compare_gt_ans_numerical_values(gts, ans):
    precision = []
    recall = []
    f1 = []

    for gt, an in zip(gts, ans):
        tp = sum(1 for pred in an if any(compare_with_tolerance(pred, gt_val) for gt_val in gt))
        fn = sum(1 for gt_val in gt if not any(compare_with_tolerance(pred, gt_val) for pred in an))
        fp = sum(1 for pred in an if not any(compare_with_tolerance(pred, gt_val) for gt_val in gt))

        if tp + fp == 0:
            precision.append(0)
        else:
            precision.append(tp / (tp + fp))

        if tp + fn == 0:
            recall.append(0)
        else:
            recall.append(tp / (tp + fn))

        if precision[-1] + recall[-1] == 0:
            f1.append(0)
        else:
            f1.append(2 * precision[-1] * recall[-1] / (precision[-1] + recall[-1]))

    res = []
    for i in range(len(precision)):
        tmp = {'precision': precision[i], 'recall': recall[i], 'f1': f1[i]}
        res.append(tmp)

    return res

def calculate_average_llm_as_a_judge_scores(evaluations):
    accuracy_scores = []
    numerical_correctness_scores = []
    supporting_evidence_scores = []
    overall_scores = []

    for evaluation in evaluations:
        if evaluation is not None:
            if 'accuracy' in evaluation and 'score' in evaluation['accuracy'] and evaluation['accuracy']['score'] is not None:
                accuracy_scores.append(int(evaluation['accuracy']['score']))
            else:
                accuracy_scores.append(1)
            if 'numerical_correctness' in evaluation and 'score' in evaluation['numerical_correctness'] and evaluation['numerical_correctness']['score'] is not None:
                numerical_correctness_scores.append(int(evaluation['numerical_correctness']['score']))
            else:
                numerical_correctness_scores.append(1)
            if 'supporting_evidence' in evaluation and 'score' in evaluation['supporting_evidence'] and evaluation['supporting_evidence']['score'] is not None:
                supporting_evidence_scores.append(int(evaluation['supporting_evidence']['score']))
            else:
                supporting_evidence_scores.append(1)
            if 'overall_score' in evaluation and evaluation['overall_score'] is not None:
                overall_scores.append(int(evaluation['overall_score']))
            else:
                overall_scores.append(1)

    accuracy_avg = sum(accuracy_scores) / len(accuracy_scores) if accuracy_scores else None
    numerical_correctness_avg = sum(numerical_correctness_scores) / len(numerical_correctness_scores) if numerical_correctness_scores else None
    supporting_evidence_avg = sum(supporting_evidence_scores) / len(supporting_evidence_scores) if supporting_evidence_scores else None
    overall_avg = sum(overall_scores) / len(overall_scores) if overall_scores else None

    return accuracy_avg, numerical_correctness_avg, supporting_evidence_avg, overall_avg

def calculate_average_numerical_scores(evaluations):
    precision_scores = []
    recall_scores = []
    f1_scores = []

    for i in range(len(evaluations)):
        precision_scores.append(evaluations[i]['precision'])
        recall_scores.append(evaluations[i]['recall'])
        f1_scores.append(evaluations[i]['f1'])

    precision_avg = sum(precision_scores) / len(precision_scores) if precision_scores else None
    recall_avg = sum(recall_scores) / len(recall_scores) if recall_scores else None
    f1_avg = sum(f1_scores) / len(f1_scores) if f1_scores else None
    if precision_avg is None:
        precision_avg = 0
    if recall_avg is None:
        recall_avg = 0
    if f1_avg is None:
        f1_avg = 0

    return precision_avg, recall_avg, f1_avg

def get_ground_truth(data, ids):
    tmp = {}
    contexts = []
    for item in data:
        clauses = []
        for c in item['clauses']:
            clauses.append(c['clause'])
        gt = ''
        for idx, clause in enumerate(clauses):
            if idx < len(clauses) - 1:
                gt += f'{idx + 1}. {clause}\n'
            else:
                gt += f'{idx + 1}. {clause}'
        tmp[item['id']] = gt
        
        question = item['question']
        company1 = ''
        company2 = ''
        company1_paragraphs = ''
        company2_paragraphs = ''
        for key, value in item['context'].items():
            if company1 == '':
                company1 = key
                company1_paragraphs = format_paragraphs(value)
            else:
                company2 = key
                company2_paragraphs = format_paragraphs(value)
        contexts.append(format_context(company1, company1_paragraphs, company2, company2_paragraphs, question))
    return [tmp[id] for id in ids], [contexts[id] for id in ids]

def get_attributions_ground_truth(data, ids):
    tmp = {}
    for item in data:
        attributions = {}
        company = {}
        for company_name, _ in item['context'].items():
            company[company_name] = set()
        code_results = []
        professional_knowledge = []

        for c in item['clauses']:
            evidence = c['evidence']
            for key, value in evidence.items():
                if key in company and type(value) == list:
                    company[key].update(value)

            if len(c['code']) > 20 and c['code_execution_result'].lower() != 'n/a':
                code_execution_result = c['code_execution_result']
                code_execution_result = code_execution_result.split(',')
                # convert string to float
                processed_results = []
                for x in code_execution_result:
                    if x.strip():
                        try:
                            processed_results.append(process_value(x))
                        except Exception as e:
                            print(e)
                            pass 
                code_execution_result = processed_results
                code_results.extend(code_execution_result)

            if len(c['professional knowledge']) > 10:
                professional_knowledge.append(str(c['professional knowledge']))

        company = {k: list(v) for k, v in company.items()}
        attributions['evidence'] = company
        attributions['code_execution_result'] = code_results
        attributions['professional_knowledge'] = professional_knowledge
        tmp[item['id']] = attributions

    return [tmp[id] for id in ids]

def prepare_extract_numerical_inputs(answers, incomplete_indices, llm_evaluation_model_name, tokenizer):
    inputs = []
    for i in incomplete_indices:
        tmp = {'system': '', 'user': ''}
        tmp['system'] = ExtractNumericalValues.SEPARATED_SYS_PROMPT
        tmp['user'] = ExtractNumericalValues.SEPARATED_USER_PROMPT.format(text=answers[i])
        inputs.append(apply_chat_template(llm_evaluation_model_name, tokenizer, tmp))
    return inputs

def prepare_llm_evaluation_inputs(contexts, answers, gts, llm_evaluation_model_name, tokenizer):
    inputs = []
    for context, ans, gt in zip(contexts, answers, gts):
        tmp = {'system': '', 'user': ''}
        tmp['system'] = EvaluationPromptTemplates.LLM_EVALUATION_SYS_PROMPT
        tmp['user'] = EvaluationPromptTemplates.LLM_EVALUATION_USER_PROMPT.format(context=context, answer=ans, ground_truth=gt)
        inputs.append(apply_chat_template(llm_evaluation_model_name, tokenizer, tmp))
    return inputs

def prepare_extraction_inputs(attributions, llm_extraction_model_name, tokenizer):
    inputs = []
    for attribution in attributions:
        tmp = {'system': '', 'user': ''}
        tmp['system'] = EvaluationPromptTemplates.EXTRACTION_SYS_PROMPT
        tmp['user'] = EvaluationPromptTemplates.EXTRACTION_USER_PROMPT.format(attribution=attribution)
        inputs.append(apply_chat_template(llm_extraction_model_name, tokenizer, tmp))
    return inputs

def prepare_baselines_extraction_inputs(attributions, llm_extraction_model_name, tokenizer):
    inputs = []
    for attribution in attributions:
        tmp = {'system': '', 'user': ''}
        tmp['system'] = EvaluationPromptTemplates.BASELINES_EXTRACTION_SYS_PROMPT
        tmp['user'] = EvaluationPromptTemplates.BASELINES_EXTRACTION_USER_PROMPT.format(attribution=attribution)
        inputs.append(apply_chat_template(llm_extraction_model_name, tokenizer, tmp))
    return inputs


def parse_llm_evaluation_outputs(outputs):
    evaluations = []
    
    for output in outputs:
        try:
            # Use regex to find the most complete JSON object (handles cases with nested or multiple curly brackets)
            json_match = re.search(r'\{(?:[^{}]|(?:\{[^{}]*\}))*\}', output)

            if json_match:
                # Extract and clean the JSON string
                json_str = json_match.group(0)
                
                # Parse the JSON
                evaluation_dict = json.loads(json_str)

                # Extract individual scores and reasoning
                evaluation_result = {
                    "accuracy": {
                        "score": evaluation_dict.get("accuracy", {}).get("score"),
                        "reasoning": evaluation_dict.get("accuracy", {}).get("reasoning")
                    },
                    "numerical_correctness": {
                        "score": evaluation_dict.get("numerical_correctness", {}).get("score"),
                        "reasoning": evaluation_dict.get("numerical_correctness", {}).get("reasoning")
                    },
                    "supporting_evidence": {
                        "score": evaluation_dict.get("supporting_evidence", {}).get("score"),
                        "reasoning": evaluation_dict.get("supporting_evidence", {}).get("reasoning")
                    },
                    "overall_score": evaluation_dict.get("overall_score")
                }

                evaluations.append(evaluation_result)
            else:
                evaluations.append(None)

        except (json.JSONDecodeError, ValueError) as e:
            evaluations.append(None)

    return evaluations

def parse_extraction_outputs(outputs):
    attributions = []
    for output in outputs:
        try:
            # Find the actual dictionary content
            start_idx = output.find("{")
            if start_idx == -1:
                print("No dictionary found in output")
                attributions.append(None)
                continue
                
            # Use a stack to find the matching closing brace
            stack = []
            end_idx = -1
            
            for i in range(start_idx, len(output)):
                if output[i] == '{':
                    stack.append('{')
                elif output[i] == '}':
                    stack.pop()
                    if not stack:
                        end_idx = i + 1
                        break
            
            if end_idx == -1:
                # No matching closing brace found
                attributions.append(None)
                continue
                
            # Extract the dictionary string
            dict_str = output[start_idx:end_idx]
            
            # Use ast.literal_eval to safely evaluate the string as a Python literal
            parsed = ast.literal_eval(dict_str)
            attributions.append(parsed['response'])
                
        except Exception as e:
            attributions.append(None)
    
    return attributions

def answer_attribution_extraction(att, gt):
    # att
    company = {}
    code = []
    professional_knowledge = []
    answer = ''
    cnt = 1
    for c in att:
        try:
            for company_name, evidence in c['evidence'].items():
                if company_name not in company:
                    company[str(company_name)] = set()
                company[str(company_name)].update(evidence)
        except Exception as e:
            print(e)
            pass
        
        try:
            code.append(str(c['code']))
        except Exception as e:
            print(e)
            pass

        try:
            professional_knowledge.extend(c['professional_knowledge'])
        except Exception as e: 
            print(e)
            pass

        try:
            answer += f'{cnt}. {c["content"]}\n'
            cnt += 1
        except Exception as e:
            print(e)
            pass
    
    company = {k: list(v) for k, v in company.items()}
    code_execution_result = get_code_execution_results([str(code)])
    processed_results = []
    for x in code_execution_result:
        for y in x:
            if y.strip():
                for i in y.split(','):
                    if i.strip():
                        try:
                            processed_results.append(process_value(i))
                        except Exception as e:
                            print(e)
                            pass
    code_execution_result = processed_results

    try:
        professional_knowledge = list(set(professional_knowledge))
    except Exception as e:
        print(e)
        professional_knowledge = []

    return answer, company, code, code_execution_result, professional_knowledge

def evaluate_extraction(att, gt):
    _, company, code, code_execution_result, professional_knowledge = answer_attribution_extraction(att, gt)

    attribution_formatted = {'evidence': company, 'code': code, 'code_execution_result': code_execution_result, 'professional_knowledge': professional_knowledge}

    # calculate metrics
    evidece_att = []
    evidence_gt = []
    for key, value in gt['evidence'].items():
        if key in company:
            evidece_att.append(company[key])
            evidence_gt.append(value)
        else:
            evidece_att.append([])
            evidence_gt.append(value)
    # calculate precision, recall, f1
    precision = []
    recall = []
    f1 = []
    for att_e, gt_e in zip(evidece_att, evidence_gt):
        tp = len(set(att_e).intersection(set(gt_e)))
        fp = len(set(att_e) - set(gt_e))
        fn = len(set(gt_e) - set(att_e))
        if tp + fp == 0:
            precision.append(0)
        else:
            precision.append(tp / (tp + fp))
        if tp + fn == 0:
            recall.append(0)
        else:
            recall.append(tp / (tp + fn))
        if tp == 0:
            f1.append(0)
        else:
            f1.append(2 * precision[-1] * recall[-1] / (precision[-1] + recall[-1]))
    precision = sum(precision) / len(precision)
    recall = sum(recall) / len(recall)
    f1 = sum(f1) / len(f1)
    # calculate code metrics
    if len(code) == 0:
        code_success_rate = None
        code_recall = None
    else:
        code_success_rate = min(1, len(code_execution_result) / len(code))
        code_execution_result = [float(i) for i in code_execution_result]
        tp = sum(1 for pred in code_execution_result 
             if any(compare_with_tolerance(pred, gt_val) for gt_val in gt['code_execution_result']))
        fn = sum(1 for gt_val in gt['code_execution_result'] 
             if not any(compare_with_tolerance(gt_val, pred) for pred in code_execution_result))
        code_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    # calculate professional knowledge metrics
    if len(professional_knowledge) == 0:
        professional_knowledge_recall = None
    else:
        tp = len(set(professional_knowledge).intersection(set(gt['professional_knowledge'])))
        fn = len(set(gt['professional_knowledge']) - set(professional_knowledge))
        if tp + fn == 0:
            professional_knowledge_recall = 0
        else:
            professional_knowledge_recall = tp / (tp + fn)

    return (f1, precision, recall, code_success_rate, code_recall, professional_knowledge_recall), attribution_formatted

def safe_avg(key, data):
    values = [d[key] for d in data if d[key] is not None]
    return sum(values) / len(values) if values else None

            
def evaluate_answers(data, ids, contexts, answers, gts, gt_numerical_values, llm_evaluation_model, llm_evaluation_model_name, tokenizer):
    """Evaluate answers using ROUGE, BERT score, and LLM-as-judge"""
    # Token level evaluation
    rouge_scorer_instance = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores = [rouge_scorer_instance.score(gt, ans) for gt, ans in zip(gts, answers)]
    rouge_scores = [score['rougeL'].fmeasure for score in rouge_scores]

    # Semantic level evaluation
    P, R, F1 = bert_score_fn(answers, gts, lang="en")
    bert_scores = F1.tolist() 

    # LLM-as-a-judge evaluation
    if llm_evaluation_model_name:
        completed_mask = [False] * len(answers)
        current_indices = list(range(len(answers)))
        current_evaluations = [None] * len(answers)
        current_answers = answers
        current_contexts = contexts
        current_gts = gts

        for i in range(5):
            incomplete_indices = [idx for idx in current_indices if not completed_mask[idx]]
            if not incomplete_indices:
                break
                
            incomplete_answers = [current_answers[idx] for idx in incomplete_indices]
            incomplete_gts = [current_gts[idx] for idx in incomplete_indices]
            incomplete_contexts = [current_contexts[idx] for idx in incomplete_indices]
            
            evaluation_inputs = prepare_llm_evaluation_inputs(incomplete_contexts, incomplete_answers, incomplete_gts, llm_evaluation_model_name, tokenizer)
            evaluation_outputs = llm_evaluation_model.generate_response(evaluation_inputs)
            
            evaluations = parse_llm_evaluation_outputs(evaluation_outputs)
            
            for local_idx, evaluation in enumerate(evaluations):
                global_idx = incomplete_indices[local_idx]
                if evaluation is not None:
                    completed_mask[global_idx] = True
                    current_evaluations[global_idx] = evaluation

        # Fill remaining incomplete items
        remaining_indices = [idx for idx in range(len(answers)) if not completed_mask[idx]]
        for idx in remaining_indices:
            current_evaluations[idx] = None
    else:
        current_evaluations = [None] * len(answers)

    # numerical values evaluation
    if llm_evaluation_model_name:
        complete_mask = [False] * len(answers)
        current_indices = list(range(len(answers)))
        current_values = [None] * len(answers)

        for _ in range(5):
            incomplete_indices = [i for i in current_indices if not complete_mask[i]]
            if not incomplete_indices:
                break

            incomplete_inputs = prepare_extract_numerical_inputs(answers, incomplete_indices, llm_evaluation_model_name, tokenizer)
            numerical_outputs = llm_evaluation_model.generate_response(incomplete_inputs)

            for local_idx, response in enumerate(numerical_outputs):
                global_idx = incomplete_indices[local_idx]

                try:
                    numerical_value_list = re.findall(r"[-+]?\d*\.\d+|\d+", response)
                    if type(numerical_value_list) == list:
                        values = [float(x) for x in numerical_value_list]
                        current_values[global_idx] = values
                        complete_mask[global_idx] = True
                except:
                    pass
        
        remaining_indices = [i for i in current_indices if not complete_mask[i]]
        for i in remaining_indices:
            current_values[i] = []

        numerical_res = compare_gt_ans_numerical_values(gt_numerical_values, current_values)


    # Prepare results
    res = [{'id': id, 'answer': ans, 'gt': gt, 'rouge': rouge, 'bert_score': bert, 
            'llm_as_a_judge': llm_as_a_judge, 'numerical_values': numerical_value, 'numerical_values_eval': eval_res} 
           for id, ans, gt, rouge, bert, llm_as_a_judge, numerical_value, eval_res
           in zip(ids, answers, gts, rouge_scores, bert_scores, current_evaluations, current_values, numerical_res)]
    
    # Calculate average
    avg_accuracy, avg_numerical_correctness, avg_supporting_evidence, avg_overall_score = calculate_average_llm_as_a_judge_scores(current_evaluations)
    avg_precision, avg_recall, avg_f1 = calculate_average_numerical_scores(numerical_res)
    avg = {'id': 'average', 'answer': '', 'gt': '', 
           'rouge': sum([d['rouge'] for d in res]) / len(res), 
           'bert_score': sum([d['bert_score'] for d in res]) / len(res), 
           'llm_as_a_judge': {'accuracy': {'score': avg_accuracy, 'reasoning': ''}, 
                              'numerical_correctness': {'score': avg_numerical_correctness, 'reasoning': ''},
                              'supporting_evidence': {'score': avg_supporting_evidence, 'reasoning': ''},
                              'overall_score': {'score': avg_overall_score, 'reasoning': ''}},
            'numerical_values': None,
            'numerical_values_eval': {'precision': avg_precision, 'recall': avg_recall, 'f1': avg_f1}
        }
    res.append(avg)
    
    return res

def evaluate_attributions(data, ids, attributions, att_gts, extraction_model, extraction_model_name, extraction_tokenizer):
    """Evaluate attributions using evidence and code metrics"""
    if extraction_model_name:
        completed_mask = [False] * len(attributions)
        current_indices = list(range(len(attributions)))
        current_attribution_extractions = [None] * len(attributions)
        current_attributions = attributions

        for i in range(5):
            incomplete_indices = [idx for idx in current_indices if not completed_mask[idx]]
            if not incomplete_indices:
                break

            incomplete_attributions = [current_attributions[idx] for idx in incomplete_indices]
            
            extraction_inputs = prepare_extraction_inputs(incomplete_attributions, extraction_model_name, extraction_tokenizer)
            extraction_outputs = extraction_model.generate_response(extraction_inputs)
            
            att_model_outputs = parse_extraction_outputs(extraction_outputs)
            
            for local_idx, att_model_output in enumerate(att_model_outputs):
                global_idx = incomplete_indices[local_idx]
                if att_model_output is not None:
                    completed_mask[global_idx] = True
                    current_attribution_extractions[global_idx] = att_model_output
        
        # Fill remaining incomplete items
        remaining_indices = [idx for idx in range(len(attributions)) if not completed_mask[idx]]
        for idx in remaining_indices:
            current_attribution_extractions[idx] = []

        evidence_f1_scores = []
        evidence_precision_scores = []
        evidence_recall_scores = []
        code_execution_success_rates = []
        code_recall_scores = []
        professional_knowledge_recall_scores = []
        attribution_formats = []

        for att, att_gt in zip(current_attribution_extractions, att_gts):
            if att is not None:
                metrics, att_formatted = evaluate_extraction(att, att_gt)
                evidence_f1, evidence_precision, evidence_recall, code_execution_success_rate, code_recall, professional_knowledge_recall = metrics
                attribution_formats.append(att_formatted)
                evidence_f1_scores.append(evidence_f1)
                evidence_precision_scores.append(evidence_precision)
                evidence_recall_scores.append(evidence_recall)
                code_execution_success_rates.append(code_execution_success_rate)
                code_recall_scores.append(code_recall)
                professional_knowledge_recall_scores.append(professional_knowledge_recall)
            else:
                attribution_formats.append({})
                evidence_f1_scores.append(0)
                evidence_precision_scores.append(0)
                evidence_recall_scores.append(0)
                code_execution_success_rates.append(None)
                code_recall_scores.append(None)
                professional_knowledge_recall_scores.append(None)
    else:
        evidence_f1_scores = [0] * len(attributions)
        evidence_precision_scores = [0] * len(attributions)
        evidence_recall_scores = [0] * len(attributions)
        code_execution_success_rates = [None] * len(attributions)
        code_recall_scores = [None] * len(attributions)
        professional_knowledge_recall_scores = [None] * len(attributions)

    # Prepare results
    res = [{'id': id, 'attribution': att, 'attribution_formatted': att_formatted, 'gt': att_gt, 
            'evidence_f1': f1, 'evidence_precision': precision, 'evidence_recall': recall,
            'code_execution_success_rate': code_success, 'code_recall': code_recall,
            'professional_knowledge_recall': professional_knowledge_recall} 
           for id, att, att_formatted, att_gt, f1, precision, recall, code_success, code_recall, professional_knowledge_recall 
           in zip(ids, attributions, attribution_formats, att_gts, evidence_f1_scores, evidence_precision_scores, evidence_recall_scores,
                 code_execution_success_rates, code_recall_scores, professional_knowledge_recall_scores)]
    
    # Calculate average
    avg = {
        'id': 'average',
        'attribution': '',
        'gt': '',
        'evidence_f1': safe_avg('evidence_f1', res),
        'evidence_precision': safe_avg('evidence_precision', res),
        'evidence_recall': safe_avg('evidence_recall', res),
        'code_execution_success_rate': safe_avg('code_execution_success_rate', res),
        'code_recall': safe_avg('code_recall', res),
        'professional_knowledge_recall': safe_avg('professional_knowledge_recall', res)
    }
    res.append(avg)
    
    return res
        

def extract_iteration_outputs(llm_generations, extraction_model, extraction_model_name, extraction_tokenizer):
    if extraction_model_name:
        completed_mask = [False] * len(llm_generations)
        current_indices = list(range(len(llm_generations)))
        current_response_extractions = [None] * len(llm_generations)
        current_responses = llm_generations

        for i in range(5):
            incomplete_indices = [idx for idx in current_indices if not completed_mask[idx]]
            if not incomplete_indices:
                break

            incomplete_responses = [current_responses[idx] for idx in incomplete_indices]
            
            extraction_inputs = prepare_extraction_inputs(incomplete_responses, extraction_model_name, extraction_tokenizer)
            extraction_outputs = extraction_model.generate_response(extraction_inputs)
            
            response_model_outputs = parse_extraction_outputs(extraction_outputs)
            
            for local_idx, response_model_output in enumerate(response_model_outputs):
                global_idx = incomplete_indices[local_idx]
                if response_model_output is not None:
                    completed_mask[global_idx] = True
                    current_response_extractions[global_idx] = response_model_output

        # Fill remaining incomplete items
        remaining_indices = [idx for idx in range(len(llm_generations)) if not completed_mask[idx]]
        for idx in remaining_indices:
            current_response_extractions[idx] = []
        return current_response_extractions
    else:
        return [[] for _ in range(len(llm_generations))]

def evaluate_iterative_attributions(ids, attributions, extractions, att_gts):
    evidence_f1_scores = []
    evidence_precision_scores = []
    evidence_recall_scores = []
    code_execution_success_rates = []
    code_recall_scores = []
    professional_knowledge_recall_scores = []
    attribution_formats = []

    for att, att_gt in zip(extractions, att_gts):
        if att is not None:
            metrics, att_formatted = evaluate_extraction(att, att_gt)
            evidence_f1, evidence_precision, evidence_recall, code_execution_success_rate, code_recall, professional_knowledge_recall = metrics
            attribution_formats.append(att_formatted)
            evidence_f1_scores.append(evidence_f1)
            evidence_precision_scores.append(evidence_precision)
            evidence_recall_scores.append(evidence_recall)
            code_execution_success_rates.append(code_execution_success_rate)
            code_recall_scores.append(code_recall)
            professional_knowledge_recall_scores.append(professional_knowledge_recall)
        else:
            attribution_formats.append({})
            evidence_f1_scores.append(0)
            evidence_precision_scores.append(0)
            evidence_recall_scores.append(0)
            code_execution_success_rates.append(0)
            code_recall_scores.append(0)
            professional_knowledge_recall_scores.append(0)

    # Prepare results
    res = [{'id': id, 'attribution': att, 'attribution_formatted': att_formatted, 'gt': att_gt, 
            'evidence_f1': f1, 'evidence_precision': precision, 'evidence_recall': recall,
            'code_execution_success_rate': code_success, 'code_recall': code_recall,
            'professional_knowledge_recall': professional_knowledge_recall} 
           for id, att, att_formatted, att_gt, f1, precision, recall, code_success, code_recall, professional_knowledge_recall 
           in zip(ids, attributions, attribution_formats, att_gts, evidence_f1_scores, evidence_precision_scores, evidence_recall_scores,
                 code_execution_success_rates, code_recall_scores, professional_knowledge_recall_scores)]

    # Calculate average
    avg = {
        'id': 'average',
        'attribution': '',
        'gt': '',
        'evidence_f1': safe_avg('evidence_f1', res),
        'evidence_precision': safe_avg('evidence_precision', res),
        'evidence_recall': safe_avg('evidence_recall', res),
        'code_execution_success_rate': safe_avg('code_execution_success_rate', res),
        'code_recall': safe_avg('code_recall', res),
        'professional_knowledge_recall': safe_avg('professional_knowledge_recall', res)
    }
    res.append(avg)

    return res