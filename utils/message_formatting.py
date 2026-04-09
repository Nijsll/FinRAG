def format_paragraphs(paragraphs):
    formatted_paragraphs = ""
    for i, paragraph in enumerate(paragraphs):
        formatted_paragraphs += f"Paragraph {i}. {paragraph}\n"
    return formatted_paragraphs


def format_context(company1, company1_paragraphs, company2, company2_paragraphs, question):
    return f"""The following are the financial reports of two companies.

Financial Report for Company {company1}:
{company1_paragraphs}

Financial Report for Company {company2}:
{company2_paragraphs}

Here is the question:
Question: {question}"""


def apply_chat_template(model_name, tokenizer, prompt):
    if 'gpt' in model_name.lower():
        return [{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}]
    elif type(tokenizer) == str:
        return [{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}]
    elif 'claude' in model_name.lower():
        return [{'role': 'user', 'content': prompt['system'] + '\n\n' + prompt['user']}]
    elif 'gemini' in model_name.lower():
        return prompt['system'] + '\n\n' + prompt['user']
    elif 'deepseek-r1' in model_name.lower():
        return [{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}]
    elif 'qwen' in model_name.lower():
        return tokenizer.apply_chat_template([{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}], tokenize=False, add_generation_prompt=True)
    elif 'llama' in model_name.lower():
        return tokenizer.apply_chat_template([{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}], tokenize=False, add_generation_prompt=True)
    elif 'mistral-small' in model_name.lower():
        return [{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}]
    elif 'mistral' in model_name.lower():
        return tokenizer.apply_chat_template([{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}], tokenize=False, add_generation_prompt=True)
    elif 'phi' in model_name.lower():
        return tokenizer.apply_chat_template([{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}], tokenize=False, add_generation_prompt=True)
    else:
        return tokenizer.apply_chat_template([{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': prompt['user']}], tokenize=False, add_generation_prompt=True)