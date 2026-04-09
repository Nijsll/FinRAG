from dataclasses import dataclass
from tqdm import tqdm

from src.prompts import SeperatedGenerationPromptTemplates
from src.prompts import IterativeGenerationPromptTemplates
from utils.message_formatting import format_paragraphs
from utils.message_formatting import apply_chat_template


@dataclass
class SeperatedGeneration:
    model_name: str
    tokenizer: str

    def answer_generation(self, data):
        answer_generation_inputs = []
        for d in tqdm(data):
            tmp = {'system': '', 'user': ''}

            tmp['system'] = SeperatedGenerationPromptTemplates.ANSWER_SYS_PROMPT
            
            question = d['question']
            company1 = ''
            company2 = ''
            company1_paragraphs = ''
            company2_paragraphs = ''
            for key, value in d['context'].items():
                if company1 == '':
                    company1 = key
                    company1_paragraphs = format_paragraphs(value)
                else:
                    company2 = key
                    company2_paragraphs = format_paragraphs(value)
            tmp['user'] = SeperatedGenerationPromptTemplates.ANSWER_USER_PROMPT.format(company1=company1, company2=company2, company1_paragraphs=company1_paragraphs, company2_paragraphs=company2_paragraphs, question=question)
            answer_generation_inputs.append(apply_chat_template(self.model_name, self.tokenizer, tmp))
        return answer_generation_inputs

    def attribution_generation(self, data, answers):
        attribution_generation_inputs = []
        for d, a in tqdm(zip(data, answers)):
            tmp = {'system': '', 'user': ''}

            tmp['system'] = SeperatedGenerationPromptTemplates.ATTRIBUTE_SYS_PROMPT
            
            question = d['question']
            company1 = ''
            company2 = ''
            company1_paragraphs = ''
            company2_paragraphs = ''
            for key, value in d['context'].items():
                if company1 == '':
                    company1 = key
                    company1_paragraphs = format_paragraphs(value)
                else:
                    company2 = key
                    company2_paragraphs = format_paragraphs(value)
            
            knowledge_list = str(d['professional knowledge list'])

            tmp['user'] = SeperatedGenerationPromptTemplates.ATTRIBUTE_USER_PROMPT.format(company1=company1, company2=company2, company1_paragraphs=company1_paragraphs, company2_paragraphs=company2_paragraphs, question=question, knowledge_list=knowledge_list, answer=a)

            attribution_generation_inputs.append(apply_chat_template(self.model_name, self.tokenizer, tmp))
        return attribution_generation_inputs


@dataclass
class IterativeGeneration:
    model_name: str
    tokenizer: str
    extraction_model: str
    extraction_tokenizer: str
    feedback_model: str
    feedback_tokenizer: str

    def generate_model_inputs(self, data, answers, feedbacks):
        model_inputs = []
        for idx, d in tqdm(enumerate(data)):
            tmp = {'system': '', 'user': ''}
            
            if len(feedbacks) == 0:
                tmp['system'] = IterativeGenerationPromptTemplates.MODEL_SYS_PROMPT
            else:
                tmp['system'] = IterativeGenerationPromptTemplates.MODEL_SYS_FEEDBACK_PROMPT
            
            question = d['question']
            company1 = ''
            company2 = ''
            company1_paragraphs = ''
            company2_paragraphs = ''
            for key, value in d['context'].items():
                if company1 == '':
                    company1 = key
                    company1_paragraphs = format_paragraphs(value)
                else:
                    company2 = key
                    company2_paragraphs = format_paragraphs(value)
            
            knowledge_list = str(d['professional knowledge list'])

            if len(feedbacks) == 0:
                tmp['user'] = IterativeGenerationPromptTemplates.MODEL_USER_PROMPT.format(company1=company1, company2=company2, company1_paragraphs=company1_paragraphs, company2_paragraphs=company2_paragraphs, question=question, knowledge_list=knowledge_list)
            else:
                tmp['user'] = IterativeGenerationPromptTemplates.MODEL_USER_FEEDBACK_PROMPT.format(company1=company1, company2=company2, company1_paragraphs=company1_paragraphs, company2_paragraphs=company2_paragraphs, question=question, knowledge_list=knowledge_list, feedback=feedbacks[idx], answer=answers[idx])
            model_inputs.append(apply_chat_template(self.model_name, self.tokenizer, tmp))

        return model_inputs

    def get_code_blocks(self, model_outputs):
        extraction_inputs = []
        for m in tqdm(model_outputs):
            tmp = {'system': IterativeGenerationPromptTemplates.EXECUTION_SYS_PROMPT, 'user': m}
            extraction_inputs.append(apply_chat_template(self.extraction_model, self.extraction_tokenizer, tmp))
        return extraction_inputs

    def add_code_execution_results(self, model_outputs, execution_results):
        add_code_execution_results_inputs = []
        for m, e in tqdm(zip(model_outputs, execution_results)):
            tmp = {'system': IterativeGenerationPromptTemplates.ADD_CODE_SYS_PROMPT, 'user': 'Content: ' + m + '\n\n' + 'Execution Results: ' + str(e)}
            add_code_execution_results_inputs.append(apply_chat_template(self.extraction_model, self.extraction_tokenizer, tmp))
        return add_code_execution_results_inputs

    def generate_feedback_inputs(self, data, answers):
        feedback_inputs = []
        for idx, d in tqdm(enumerate(data)):
            tmp = {'system': '', 'user': ''}
            
            tmp['system'] = IterativeGenerationPromptTemplates.MODEL_SYS_PROVIDE_FEEDBACK_PROMPT
            
            question = d['question']
            company1 = ''
            company2 = ''
            company1_paragraphs = ''
            company2_paragraphs = ''
            for key, value in d['context'].items():
                if company1 == '':
                    company1 = key
                    company1_paragraphs = format_paragraphs(value)
                else:
                    company2 = key
                    company2_paragraphs = format_paragraphs(value)
            
            knowledge_list = str(d['professional knowledge list'])

            tmp['user'] = IterativeGenerationPromptTemplates.MODEL_USER_PROVIDE_FEEDBACK_PROMPT.format(company1=company1, company2=company2, company1_paragraphs=company1_paragraphs, company2_paragraphs=company2_paragraphs, question=question, knowledge_list=knowledge_list, answer=answers[idx])
            feedback_inputs.append(apply_chat_template(self.feedback_model, self.feedback_tokenizer, tmp))

        return feedback_inputs


    def is_solved(self, feedback):
        if 'done' in feedback.lower() and len(feedback.strip().split()) < 10:
            return True
        else:
            return False