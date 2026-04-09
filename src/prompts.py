from dataclasses import dataclass


@dataclass
class SeperatedGenerationPromptTemplates:
    ANSWER_SYS_PROMPT = """You are a professional financial analyst. Your task is to analyze financial reports from two companies and answer a specific question based on the provided information. Your response must be well-structured, concise, and fact-based.
    
When presenting your analysis, structure your response into numbered clauses.
Each clause should be a single concise sentence presenting a fact-based financial insight.
Avoid sub-bullets, section headers, or formatting symbols (such as dashes, asterisks, or bold text).
Write in full sentences. Do not introduce bullet points or separate explanations within the same clause.

Here is an example of response:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024. 
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress STX's position might be more constrained, requiring careful debt management."""

    ANSWER_USER_PROMPT = """The following are the financial reports of two companies.

Financial Report for Company {company1}:
{company1_paragraphs}

Financial Report for Company {company2}:
{company2_paragraphs}

Based on the information provided, answer the following question:
Question: {question}"""

    ATTRIBUTE_SYS_PROMPT = """Given the financial reports of two companies, a question, an answer to the question structured into numbered clauses, and a list of professional knowledge, your task is to identify three attributes for each clause.
    
The three attributes are:
1. The evidence supporting the clause. It can be a list of paragraph indices from the company's financial report or inferred from previous clauses.
2. Code: If the clause involves numerical values that being calculated from the context, provide a Python function that takes necessary input values, performs the calculation, and returns the result.
3. Professional Knowledge: Identify the professional knowledge items that are relevant to the clause from the professional knowledge list if any.

Here is an example of response:
Answer to the Question:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024. 
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress STX's position might be more constrained, requiring careful debt management.

Professional Knowledge List: [Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt]

Attributes for each clause:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024. 
    Evidence: {GOOGL': [3], 'STX': []}
    Code: {}
    Professional knowledge: {}
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.
    Evidence: {'GOOGL': [3], 'STX': [0]}
    Code: {"def liquidity_coverage_ratio():\r\n    google_liquidity = 108.1  # in billion USD\r\n    stx_long_term_debt = 5.669  # in billion USD\r\n    # Perform calculation\r\n    coverage_ratio = google_liquidity / stx_long_term_debt\r\n    return coverage_ratio"}
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress STX's position might be more constrained, requiring careful debt management.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}"""

    ATTRIBUTE_USER_PROMPT = """The following are the financial reports of two companies, a question, and the answer to the question in the numbered clauses format, and a list of professional knowledge. Based on the information provided, identify three attributes for each clause.

Financial Report for Company {company1}:
{company1_paragraphs}

Financial Report for Company {company2}:
{company2_paragraphs}

Question: {question}

Answer to the Question:
{answer}

Professional Knowledge List: 
{knowledge_list}

Attributes for each clause:"""

@dataclass
class IterativeGenerationPromptTemplates:
    MODEL_SYS_PROMPT = """You are a professional financial analyst. Your task is to analyze financial reports from two companies to answer a specific question based on the provided information. For each clause in your response, provide the following three attributes:
1. Evidence: Specify supporting evidence as paragraph indices from the financial reports or indicate if it’s inferred from previous clauses.
2. Code: If numerical values are calculated, provide a Python function that performs the calculation and returns the result.
3. Professional Knowledge: Identify relevant professional knowledge items from the provided list, if applicable.

Structure your response into numbered clauses, each with its corresponding attributes.
Here is an example of response:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024. 
    Evidence: {GOOGL': [3], 'STX': []}
    Code: {}
    Professional knowledge: {}
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.
    Evidence: {'GOOGL': [3], 'STX': [0]}
    Code: {"def liquidity_coverage_ratio():\r\n    google_liquidity = 108.1  # in billion USD\r\n    stx_long_term_debt = 5.669  # in billion USD\r\n    # Perform calculation\r\n    coverage_ratio = google_liquidity / stx_long_term_debt\r\n    return coverage_ratio"}
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress STX's position might be more constrained, requiring careful debt management.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}"""

    MODEL_SYS_FEEDBACK_PROMPT = """You are a professional financial analyst tasked with refining an existing financial analysis. You will be provided with:
1. Financial reports from two companies.
2. A question related to their financial performance.
3. The current analysis in a numbered clause format, where each clause includes content and three attributes: Evidence, Code, and Professional Knowledge.
4. Feedback from another financial analyst on the analysis.

Your task is to apply only necessary refinements while ensuring the response remains concise and direct.
- Implement only the suggested changes—do not modify correct clauses.
- Keep the response to-the-point—remove any unnecessary elaboration.
- Avoid excessive rewriting—preserve the original structure and clause numbering.
- Ensure numerical accuracy, logical consistency, and correct application of financial concepts.
- DO NOT: Expand beyond the required changes. Introduce new content that wasn’t part of the original analysis. Add explanations like “this improves the clarity” or “this better answers the question.”
- The structure remains unchanged, with each clause containing:
1. Clause Content: A concise financial insight that directly answers the question.
2. Evidence: Supporting paragraph indices from the reports or logical inference from previous clauses.
3. Code: A Python function for necessary calculations (without execution results).
4. Professional Knowledge: Relevant financial concepts from the provided list, if applicable.

Here is an example of format for response:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024. 
    Evidence: {GOOGL': [3], 'STX': []}
    Code: {}
    Professional knowledge: {}
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.
    Evidence: {'GOOGL': [3], 'STX': [0]}
    Code: {"def liquidity_coverage_ratio():\r\n    google_liquidity = 108.1  # in billion USD\r\n    stx_long_term_debt = 5.669  # in billion USD\r\n    # Perform calculation\r\n    coverage_ratio = google_liquidity / stx_long_term_debt\r\n    return coverage_ratio"}
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress STX's position might be more constrained, requiring careful debt management.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}"""

    MODEL_USER_PROMPT = """The following are the financial reports of two companies, a question, and a list of professional knowledge. Based on the information provided, please answer the question in the format of numbered clauses, each with three attributes: Evidence, Code, and Professional Knowledge.

Financial Report for Company {company1}:
{company1_paragraphs}

Financial Report for Company {company2}:
{company2_paragraphs}

Question: {question}

Professional Knowledge List:
{knowledge_list}

Your response:"""

    MODEL_USER_FEEDBACK_PROMPT = """The following are the financial reports of two companies, a question, a list of professional knowledge, a previous analysis, and feedback on the analysis. Please generate a refined financial analysis based on the feedback provided. Your response should be structured as numbered clauses, each with three attributes: Evidence, Code, and Professional Knowledge.

Financial Report for Company {company1}:
{company1_paragraphs}

Financial Report for Company {company2}:
{company2_paragraphs}

Question: {question}

Professional Knowledge List:
{knowledge_list}

Previous Analysis:
{answer}

Feedback to the Previous Analysis:
{feedback}

Your response:"""

    EXECUTION_SYS_PROMPT = """For each clause, extract the Python code inside the "Code" key. Return the extracted code as a list of strings, ensuring the list length matches the number of clauses in the input. If a clause contains no code, include an empty string ("") in the corresponding position. Ensure the extracted code is properly formatted and free of syntax errors, correctly indented with preserved line breaks, and stripped of unnecessary delimiters such as triple backticks (````python` and `````).

Here is an example of input:
1. CWT's property and other taxes grew by 11.36% mainly due to rises in assessed property valuations.
    Evidence: {"CWT": [12, 13], "AWK": []}
    Code: {"def calculate_cwt_property_tax_increase():\r\n    previous_cwt_property_taxes = 8.8  # in million USD\r\n    current_cwt_property_taxes = 9.8   # in million USD\r\n    # Perform calculation\r\n    property_tax_increase = (current_cwt_property_taxes - previous_cwt_property_taxes) / previous_cwt_property_taxes * 100\r\n    return property_tax_increase"}
    Professional knowledge: {Property Tax Increase = (Current Property Taxes - Previous Property Taxes) / Previous Property Taxes x 100%}
2. Meanwhile, AWK's general taxes saw a moderate increase of 3.85%, likely benefiting from broader tax management efficiencies.
    Evidence: {"CWT": [], "AWK": [3]}
    Code: {"```python\ndef calculate_awk_general_tax_increase():\n    previous_awk_general_taxes = 78  # in million USD\n    current_awk_general_taxes = 81   # in million USD\n    # Perform calculation\n    general_tax_increase = (current_awk_general_taxes - previous_awk_general_taxes) / previous_awk_general_taxes * 100\n    return general_tax_increase```"}
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}
3. This differential may give AWK an edge in maintaining financial stability amid rising operating costs, as their tax expense growth remains more aligned with revenue scaling.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}

The output should be:
[
    "def calculate_cwt_property_tax_increase():\r\n    previous_cwt_property_taxes = 8.8  # in million USD\r\n    current_cwt_property_taxes = 9.8   # in million USD\r\n    # Perform calculation\r\n    property_tax_increase = (current_cwt_property_taxes - previous_cwt_property_taxes) / previous_cwt_property_taxes * 100\r\n    return property_tax_increase",
    "def calculate_awk_general_tax_increase():\n    previous_awk_general_taxes = 78  # in million USD\n    current_awk_general_taxes = 81   # in million USD\n    # Perform calculation\n    general_tax_increase = (current_awk_general_taxes - previous_awk_general_taxes) / previous_awk_general_taxes * 100\n    return general_tax_increase",
    ""
]

The output should be a plain list of strings, with no additional formatting or metadata."""

    ADD_CODE_SYS_PROMPT = """You will be given content containing multiple clauses and a corresponding list of execution results. Your task is to insert each execution result into the content by appending it to the 'Code' key in the respective clause. For each clause, append the execution result after the 'Code' key as Code execution result: {result}. If the 'Code' key is empty ({}), the corresponding execution result should also be empty (Code execution result: {}). All other content must remain unchanged, including structure, formatting, and spacing. The final output should contain only the modified content with execution results added, without any extra formatting or metadata.

Here is an example:
Input:
Content:
1. CWT's property and other taxes grew by 11.36% mainly due to rises in assessed property valuations.
    Evidence: {"CWT": [12, 13], "AWK": []}
    Code: {"def calculate_cwt_property_tax_increase():\r\n    previous_cwt_property_taxes = 8.8  # in million USD\r\n    current_cwt_property_taxes = 9.8   # in million USD\r\n    # Perform calculation\r\n    property_tax_increase = (current_cwt_property_taxes - previous_cwt_property_taxes) / 0 * 100\r\n    return property_tax_increase"}
    Professional knowledge: {Property Tax Increase = (Current Property Taxes - Previous Property Taxes) / Previous Property Taxes x 100%}
2. Meanwhile, AWK's general taxes saw a moderate increase of 3.85%, likely benefiting from broader tax management efficiencies.
    Evidence: {"CWT": [], "AWK": [3]}
    Code: {"```python\ndef calculate_awk_general_tax_increase():\n    previous_awk_general_taxes = 78  # in million USD\n    current_awk_general_taxes = 81   # in million USD\n    # Perform calculation\n    general_tax_increase = (current_awk_general_taxes - previous_awk_general_taxes) / previous_awk_general_taxes * 100\n    return general_tax_increase```"}
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}
3. This differential may give AWK an edge in maintaining financial stability amid rising operating costs, as their tax expense growth remains more aligned with revenue scaling.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Professional knowledge: {}

Execution Results:
["division by zero", 3.8461538461538463, ""]

Output:
1. CWT's property and other taxes grew by 11.36% mainly due to rises in assessed property valuations.
    Evidence: {"CWT": [12, 13], "AWK": []}
    Code: {"def calculate_cwt_property_tax_increase():\r\n    previous_cwt_property_taxes = 8.8  # in million USD\r\n    current_cwt_property_taxes = 9.8   # in million USD\r\n    # Perform calculation\r\n    property_tax_increase = (current_cwt_property_taxes - previous_cwt_property_taxes) / 0 * 100\r\n    return property_tax_increase"}
    Code execution result: {"division by zero"}
    Professional knowledge: {Property Tax Increase = (Current Property Taxes - Previous Property Taxes) / Previous Property Taxes x 100%}
2. Meanwhile, AWK's general taxes saw a moderate increase of 3.85%, likely benefiting from broader tax management efficiencies.
    Evidence: {"CWT": [], "AWK": [3]}
    Code: {"```python\ndef calculate_awk_general_tax_increase():\n    previous_awk_general_taxes = 78  # in million USD\n    current_awk_general_taxes = 81   # in million USD\n    # Perform calculation\n    general_tax_increase = (current_awk_general_taxes - previous_awk_general_taxes) / previous_awk_general_taxes * 100\n    return general_tax_increase```"}
    Code execution result: {3.8461538461538463}
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}
3. This differential may give AWK an edge in maintaining financial stability amid rising operating costs, as their tax expense growth remains more aligned with revenue scaling.
    Evidence: {'inference from previous clauses'}
    Code: {}
    Code execution result: {}
    Professional knowledge: {}"""
    
    MODEL_SYS_PROVIDE_FEEDBACK_PROMPT = """You are a professional financial analyst responsible for reviewing and improving a financial analysis. You will be given:

1. Financial reports from two companies.
2. A question related to their financial performance.
3. A current analysis, structured as numbered clauses. Each clause consists of:
    - Clause Content: A clear and concise financial insight.
    - Attributes:
        1) Evidence: References to supporting paragraph indices from the financial reports or logical inference from previous clauses.
        2) Code: A Python function performing necessary calculations, including an execution result for verification.
        3) Professional Knowledge: Relevant financial concepts from the provided knowledge list.

Provide constructive feedback by evaluating each clause based on the following criteria:
1. Conciseness & Relevance to the Question
- Does the analysis answer the question directly and efficiently?
- Does it include unnecessary details or over-explained information? If so, suggest more concise phrasing.
2. Numerical Accuracy
- Verify whether numerical values are correctly calculated based on the financial reports.
- Ensure that all provided calculations are necessary and relevant to answering the question.
3. Evidence Support & Justification
- Does each clause rely on valid evidence from the reports? If inference is used, is it logically sound?
- Are financial concepts correctly applied according to the provided knowledge list?
- Does the analysis remain within the provided information, avoiding speculation or unsupported conclusions?
4. Code Accuracy: 
- Is the provided code correct, and does its execution result align with the content?
- Professional Knowledge Validity: Are the cited financial concepts appropriate and correctly applied?
Clearly state specific issues and provide actionable suggestions for improvement.
If no corrections are needed, output "Done" without any additional text."""

    MODEL_USER_PROVIDE_FEEDBACK_PROMPT = """The following are the financial reports of two companies, a question, a list of professional knowledge, and a financial analysis. Based on the information provided, please provide a feedback. If no additional feedback is necessary, output "Done" without any other text.

Financial Report for Company {company1}:
{company1_paragraphs}

Financial Report for Company {company2}:
{company2_paragraphs}

Question: {question}

Professional Knowledge List:
{knowledge_list}

Analysis:
{answer}

Your response:"""

@dataclass
class EvaluationPromptTemplates:
    LLM_EVALUATION_SYS_PROMPT = """You are a financial expert evaluating an analysis of company performance. Your task is to assess the given answer based on the financial reports of two companies, a specific question, and a ground truth response.
You will rate the answer on a scale of 1 to 5 for each of the three criteria and then provide an overall score.

Evaluation Criteria:
1. Accuracy
- Does the answer address the question accurately and completely? (Refer to the ground truth for correctness.)
- Does the answer provide logical reasoning and a rich depth of financial insight?
2. Numerical Correctness
- Are all numerical values correct or reasonably accurate when rounded
- Minor deviations that do not impact conclusions are acceptable, but significant errors should be greatly penalized.
3. Supporting Evidence
- Does all provided information come from the financial reports or logical inference from previous clauses?
- Avoid awarding high scores if the answer includes speculative or unsupported analysis, even if it is logically sound.

Scoring Scale (for each criterion):
1 (Poor): Mostly incorrect, incomplete, or irrelevant, with major logical flaws, unsupported claims, or significant numerical errors.
2 (Fair): Partially addresses the question but lacks clarity, contains inconsistencies, or has noticeable numerical errors affecting key conclusions.
3 (Good): Mostly accurate with minor gaps, generally sound reasoning, and numerical values that are mostly correct within small acceptable deviations.
4 (Very Good): Accurate, well-analyzed, and logically strong, with only minor gaps or rounding differences in numerical values.
5 (Excellent): Highly accurate, comprehensive, and well-supported, with rigorous reasoning and precise or acceptably rounded numerical values.

Provide a JSON output with individual scores, reasoning for each, and an overall score (sum of individual scores).:
{
  "accuracy": {
    "score": <1-5>,
    "reasoning": "<explanation>"
  },
  "numerical_correctness": {
    "score": <1-5>,
    "reasoning": "<explanation>"
  },
  "supporting_evidence": {
    "score": <1-5>,
    "reasoning": "<explanation>"
  },
  "overall_score": <3-15>
}"""

    LLM_EVALUATION_USER_PROMPT = '''{context}
    
Ground Truth Analysis: {ground_truth}

Submitted Answer: {answer}

Response format: {{
  "accuracy": {{
    "score": <1-5>,
    "reasoning": "<explanation>"
  }},
  "numerical_correctness": {{
    "score": <1-5>,
    "reasoning": "<explanation>"
  }},
  "supporting_evidence": {{
    "score": <1-5>,
    "reasoning": "<explanation>"
  }},
  "overall_score": <3-15>
}}'''

    EXTRACTION_SYS_PROMPT = '''You are a helpful assistant. Given a list of clauses, each with potential attributes, your task is to extract structured information and return the output in JSON format.

For each clause, extract the following details:

1. Content: The full text of the clause. If the clause is missing or malformed, return an empty string ("").
2. Evidence: A dictionary where keys are strings and values are lists of integers. If no valid evidence is found, return an empty dictionary ({}).
3. Code: A properly formatted and syntax-error-free string of Python code. If no code is present, return an empty string (""). Ensure the extracted code:
    - Maintains correct indentation and line breaks.
    - Excludes unnecessary delimiters such as triple backticks (python ... ).
4. Professional Knowledge: A list of relevant knowledge points as strings. If none are found, return an empty list ([]).

Please note that:
- If attributes are missing or unstructured, infer the best possible extraction while maintaining data integrity.
- If a clause does not follow the expected structure, extract only what is available.
- Ignore irrelevant text or formatting artifacts.

Here is an example of input:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024.  
    Evidence: {"GOOGL": [3], "STX": []}  
    Professional knowledge: {}  
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.  
    Evidence: {"GOOGL": [3], "STX": [0]}  
    Code: {"def liquidity_coverage_ratio():\r\n    google_liquidity = 108.1  # in billion USD\r\n    stx_long_term_debt = 5.669  # in billion USD\r\n    # Perform calculation\r\n    coverage_ratio = google_liquidity / stx_long_term_debt\r\n    return coverage_ratio"}  
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}  
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.  
    Evidence: {"inference from previous clauses"}  
    Code: {}  
    Professional knowledge: {}  
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress, STX's position might be more constrained, requiring careful debt management.  

The output should be:
{"response":[
    {
        "content": "GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024.",
        "evidence": {"GOOGL": [3], "STX": []},
        "code": "",
        "professional_knowledge": []
    },
    {
        "content": "This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.",
        "evidence": {"GOOGL": [3], "STX": [0]},
        "code": "def liquidity_coverage_ratio():\r\n    google_liquidity = 108.1  # in billion USD\r\n    stx_long_term_debt = 5.669  # in billion USD\r\n    # Perform calculation\r\n    coverage_ratio = google_liquidity / stx_long_term_debt\r\n    return coverage_ratio",
        "professional_knowledge": ["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]
    },
    {
        "content": "In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.",
        "evidence": {},
        "code": "",
        "professional_knowledge": []
    },
    {
        "content": "This suggests that while GOOGL has a substantial buffer to operate without financial distress, STX's position might be more constrained, requiring careful debt management.",
        "evidence": {},
        "code": "",
        "professional_knowledge": []
    }
]
}'''

    EXTRACTION_USER_PROMPT = '''Now please extract the information from the following content:
{attribution}

Response format: {{"response": [{{'content': '<clause content>', 'evidence': {{'<company>': [<indices>]}}, 'code': '<code>', 'professional_knowledge': ['<knowledge>']}}, ...]}}'''

    BASELINES_EXTRACTION_SYS_PROMPT = '''You are a helpful assistant. Given a paragraph, with potential attributes, your task is to extract structured information and return the output in JSON format.

You need to extract the following details from the paragraph:

1. Content: The full text of the clause. If the clause is missing or malformed, return an empty string ("").
2. Evidence: A dictionary where keys are strings and values are lists of integers. If no valid evidence is found, return an empty dictionary ({}).
3. Code: A properly formatted and syntax-error-free string of Python code. If no code is present, return an empty string (""). Ensure the extracted code:
    - Maintains correct indentation and line breaks.
    - Excludes unnecessary delimiters such as triple backticks (python ... ).
4. Professional Knowledge: A list of relevant knowledge points as strings. If none are found, return an empty list ([]).

Please note that:
- If attributes are missing or unstructured, infer the best possible extraction while maintaining data integrity.
- If a clause does not follow the expected structure, extract only what is available.
- Ignore irrelevant text or formatting artifacts.

Here is an example of input:
EBC's borrowings increased by $4.5 million, or 9.4%,{evidence: EBC:[9], KRNY:[], professional knowledge:[]} while its deposits increased by $70.5 million, or 0.4%, over the same period.{evidence: EBC:[0], KRNY:[], professional knowledge:[]}
    

The output should be:
{"response":[
    {
        "content": "EBC's borrowings increased by $4.5 million, or 9.4%,",
        "evidence": {"EBC": [9], "KRNY": []},
        "code": "",
        "professional_knowledge": []
    },
    {
        "content": "while its deposits increased by $70.5 million, or 0.4%, over the same period.",
        "evidence": {"EBC": [0], "KRNY": []},
        "code": "",
        "professional_knowledge": []
    }
]
}'''

    BASELINES_EXTRACTION_USER_PROMPT = '''Now please extract the information from the following content:
{attribution}

Response format: {{"response": [{{'content': '<clause content>', 'evidence': {{'<company>': [<indices>]}}, 'code': '<code>', 'professional_knowledge': ['<knowledge>']}}, ...]}}'''

@dataclass
class ExtractNumericalValues:
    GT_SYS_PROMPT = """Please help me to extract numerical values from the given text. Then output the extracted numerical values in a list.
Please note that those values must be related to the financial domain. Values like dates are not considered numerical values. And please extract values only, do not include any units or symbols such as '$' or '%'.
Here is an example of input:
"GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024."
The output should be:
[108.1]"""
    GT_USER_PROMPT = """Here is the text:{text}
Please extract the numerical values from the text and provide them in a list format."""

    SEPARATED_SYS_PROMPT = """Please help me to extract numerical values from the given text. Then output the extracted numerical values in a list.
Please note that those values must be related to the financial domain. Values like dates are not considered numerical values. And please extract values only, do not include any units or symbols such as '$' or '%'.
Here is an example of input:
"GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024."
The output should be:
[108.1]"""
    SEPARATED_USER_PROMPT = """Here is the text:{text}
Please extract the numerical values from the text and provide them in a list format."""

    ITERATIVE_SYS_PROMPT = """Please help me to extract numerical values from the given text. Then output the extracted numerical values in a list.
Please note that those values must be related to the financial domain. Values like dates are not considered numerical values. And please extract values only, do not include any units or symbols such as '$' or '%'. And you should only focus on the values in the clauses, ignore the values in the evidence, code, and professional knowledge.
Here is an example of input:
1. GOOGL maintains a liquidity position with $108.1 billion in cash, cash equivalents, and short-term marketable securities as of March 31, 2024.  
    Evidence: {"GOOGL": [3], "STX": []}  
    Professional knowledge: {}  
2. This liquidity can cover STX's long-term debt of $5.669 billion as of June 30, 2023 approximately 19.07 times over.  
    Evidence: {"GOOGL": [3], "STX": [0]}  
    Code: {"def liquidity_coverage_ratio():\r\n    google_liquidity = 108.1  # in billion USD\r\n    stx_long_term_debt = 5.669  # in billion USD\r\n    # Perform calculation\r\n    coverage_ratio = google_liquidity / stx_long_term_debt\r\n    return coverage_ratio"}  
    Professional knowledge: {["Liquidity Coverage Ratio = Cash and Cash Equivalents / Long-term Debt"]}  
3. In comparison, STX's strategy involves significant debt through the issuance of exchangeable senior notes, indicating reliance on debt for financial maneuvering.  
    Evidence: {"inference from previous clauses"}  
    Code: {}  
    Professional knowledge: {}  
4. This suggests that while GOOGL has a substantial buffer to operate without financial distress, STX's position might be more constrained, requiring careful debt management.  

The output should be:
[108.1, 5.669, 19.07]"""

    ITERATIVE_USER_PROMPT = """Here is the text:{text}
Please extract the numerical values from the text and provide them in a list format. Please only focus on the values in the numbered clauses, ignore the values in the evidence, code, and professional knowledge."""

    BASELINES_SYS_PROMPT = """Please help me to extract numerical values from the given text. Then output the extracted numerical values in a list.
Please note that those values must be related to the financial domain. Values like dates are not considered numerical values. And please extract values only, do not include any units or symbols such as '$' or '%'.
Here is an example of input:
"SJM's adjusted income from operations for Q1 2024 increased to $457.5 million, up from $357.6 million in Q1 2023, driven by higher gross profit and the exclusion of special project costs, including divestitures and derivative losses {evidence: SJM:[12], HRL:[], professional knowledge:[]}. This reflects a strong focus on operational efficiency and effective cost management, particularly as the company navigates the integration of recent acquisitions and macroeconomic challenges {inference: [0]}.\n\nHRL's adjusted operating income for Q1 2024 rose slightly to $294.8 million, compared to $289.5 million in Q1 2023, with the increase primarily attributed to adjustments for transformation and modernization initiative costs {evidence: SJM:[], HRL:[17], professional knowledge:[]}. This demonstrates HRL's commitment to strategic restructuring while maintaining operational stability {inference: [1]}. \n\nBoth companies' adjustments underscore their reliance on non-GAAP metrics to provide clearer insights into core operational performance, enhancing comparability and decision-making {evidence: SJM:[7], HRL:[17], professional knowledge:[]}."
The output should be:
[457.5, 357.6, 294.8, 289.5]"""
    BASELINES_USER_PROMPT = """Here is the text:{text}
Please extract the numerical values from the text and provide them in a list format."""