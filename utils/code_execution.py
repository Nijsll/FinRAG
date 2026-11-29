import ast
import json
import re
import textwrap

_SAFE_BUILTINS = {"abs": abs, "max": max, "min": min, "round": round, "sum": sum}
_ALLOWED_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp, ast.UnaryOp,
    ast.Call, ast.keyword, ast.Tuple, ast.List, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub,
)


def _validate_generated_code(tree):
    nodes = list(ast.walk(tree))
    if len(nodes) > 1000:
        raise ValueError("Generated code is too large to execute")
    function_names = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    for node in nodes:
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise TypeError(f"Unsupported code construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Names beginning with double underscores are not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise TypeError("Only direct function calls are allowed")
            if node.func.id not in _SAFE_BUILTINS and node.func.id not in function_names:
                raise ValueError(f"Function is not allowed: {node.func.id}")
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
                and (not isinstance(node.right, ast.Constant)
                     or not isinstance(node.right.value, (int, float))
                     or abs(node.right.value) > 100)):
            raise ValueError("Exponentiation requires a numeric exponent between -100 and 100")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and abs(node.value) > 1e12:
            raise ValueError("Numeric constants larger than 1e12 are not allowed")


def parse_code_list(list_str: str) -> list:
    list_str = list_str.strip()
    if not list_str:
        return []
    try:
        code_list = ast.literal_eval(list_str)
        # If ast.literal_eval returns an empty list but the original string isn’t empty,
        # fall back to another method.
        if not isinstance(code_list, list):
            raise TypeError("Expected a list of code snippets")
        if not code_list and list_str != "[]":
            raise ValueError("Empty list returned; falling back.")
        return code_list
    except (SyntaxError, TypeError, ValueError):
        # Fallback: Try to use json.loads after replacing single quotes with double quotes.
        try:
            # Replace any single quotes with double quotes, and remove any trailing commas.
            fixed = list_str.replace("'", "\"")
            code_list = json.loads(fixed)
            if isinstance(code_list, list):
                return code_list
        except json.JSONDecodeError:
            # Use the regex fallback for loosely formatted model output.
            pass
        # As a last resort, use a regex to extract strings between quotes.
        pattern = r'"(.*?)"'
        code_list = re.findall(pattern, list_str, flags=re.DOTALL)
        return code_list

def execute_code_snippet(code_str: str) -> str:
    code_str = str(code_str)
    if code_str.strip() == "":
        return ""
    try:
        # Remove common leading whitespace.
        code_str = textwrap.dedent(code_str)
        # Parse the code into an AST.
        orig_tree = ast.parse(code_str, mode='exec')
        tree = orig_tree  # work on a copy for modifications

        # If the last statement is an expression, replace it with an assignment.
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            assign = ast.Assign(
                targets=[ast.Name(id='_result', ctx=ast.Store())],
                value=last_expr.value
            )
            # Copy location info to avoid missing lineno/col_offset issues.
            ast.copy_location(assign, last_expr)
            tree.body.append(assign)
            tree = ast.fix_missing_locations(tree)
            code_obj = compile(tree, filename="<ast>", mode="exec")
        else:
            code_obj = compile(tree, filename="<string>", mode="exec")

        # Restrict generated snippets to basic arithmetic and simple functions.
        _validate_generated_code(orig_tree)
        safe_namespace = {"__builtins__": _SAFE_BUILTINS}
        exec(code_obj, safe_namespace, safe_namespace)  # noqa: S102 - AST validation and restricted builtins above

        # If the transformed code captured a result, return it.
        if '_result' in safe_namespace:
            return str(safe_namespace['_result'])
        else:
            # No trailing expression; so if there are any top-level function definitions,
            # call them (each with no arguments) and join their results.
            func_names = [node.name for node in orig_tree.body if isinstance(node, ast.FunctionDef)]
            results = []
            for fn in func_names:
                if fn in safe_namespace and callable(safe_namespace[fn]):
                    try:
                        res = safe_namespace[fn]()
                        results.append(str(res))
                    except (ArithmeticError, NameError, RecursionError, TypeError, ValueError) as e:
                        results.append(str(e))
            if results:
                return ", ".join(results)
            else:
                return ""
    except (ArithmeticError, NameError, RecursionError, SyntaxError, TypeError, ValueError) as e:
        return str(e)

def get_code_execution_results(list_of_str: list) -> list:
    overall_results = []
    for list_str in list_of_str:
        code_list = parse_code_list(list_str)
        inner_results = []
        for code in code_list:
            inner_results.append(execute_code_snippet(code))
        overall_results.append(inner_results)
    return overall_results

# --- Example Usage ---

if __name__ == "__main__":
    sample_input = [
        '[\n    "",\n    "",\n    "def cash_flow_difference():\\n    awk_cash_flow = 382  # In millions\\n    cwt_cash_flow = 26.5  # In millions\\n    return awk_cash_flow - cwt_cash_flow",\n    "",\n    "",\n    ""\n]',
        '[\n    "def cwt_debt_to_equity():\\n    total_debt = 1051952 + 413610  # Long-term debt + current liabilities\\n    total_assets = 4357905\\n    total_liabilities = 3129132\\n    equity = total_assets - total_liabilities\\n    debt_to_equity = total_debt / equity\\n    return debt_to_equity\\n\\ncwt_debt_to_equity()",\n    "",\n    "",\n    "",\n    ""\n]',
        '[\n    "",\n    "",\n    "",\n    "",\n    "",\n    "",\n    "",\n    "",\n    ""\n]',
        '[\n    "",\n    "",\n    ""\n]',
        '[\n    "def calculate_cash_flow_increase(q1_2023, q1_2024):\\n    return q1_2024 - q1_2023\\n\\n# Usage:\\nincrease = calculate_cash_flow_increase(21.0, 26.5)  # values in million USD\\nincrease",\n    "",\n    "",\n    ""\n]',
        '[\n    "def revenue_growth_rate_cwt():\n    current_revenue_cwt = 154900  # Revenue from Q1 2024 in thousands\n    previous_revenue_cwt = 145225  # Revenue from Q1 2023 in thousands\n    # Calculate revenue growth rate\n    growth_rate_cwt = (current_revenue_cwt - previous_revenue_cwt) / previous_revenue_cwt * 100\n    return growth_rate_cwt",\n    "",\n    "def revenue_decline_rate_so():\n    current_revenue_so = 473  # Revenue from Q1 2024 in millions\n    previous_revenue_so = 508  # Revenue from Q1 2023 in millions\n    # Calculate revenue decline rate\n    decline_rate_so = (previous_revenue_so - current_revenue_so) / previous_revenue_so * 100\n    return decline_rate_so",\n    "",\n    ""\n]',
        '[\n    "",\n    "def calculate_percentage_decrease(old_value, new_value):\\n    # Perform the percentage decrease calculation\\n    decrease = ((old_value - new_value) / old_value) * 100\\n    return round(decrease, 2)\\n\\n# Example usage\\nold_value = 104  # million USD\\nnew_value = 71   # million USD\\ncalculate_percentage_decrease(old_value, new_value)",\n    "",\n    ""\n]', '[\n    "def eog_percentage_change():\\n    eog_q1_2024 = 2903  # in millions\\n    eog_q1_2023 = 3255  # in millions\\n    # Calculate percentage change\\n    change = ((eog_q1_2024 - eog_q1_2023) / eog_q1_2023) * 100\\n    return round(change, 2)",\n    "def pxd_percentage_change():\\n    pxd_q1_2024 = 1946  # in millions\\n    pxd_q1_2023 = 2314  # in millions\\n    # Calculate percentage change\\n    change = ((pxd_q1_2024 - pxd_q1_2023) / pxd_q1_2023) * 100\\n    return round(change, 2)",\n    "def net_cash_surplus():\\n    eog_q1_2024 = 2903  # in millions\\n    pxd_q1_2024 = 1946  # in millions\\n    # Calculate the surplus\\n    surplus = eog_q1_2024 - pxd_q1_2024\\n    return surplus",\n    "",\n    ""\n]', '[\n    "def eog_free_cash_flow():\n       net_cash_operating = 2903  # in million USD\n       additions_oil_gas = 1485  # in million USD\n       additions_other_pp_e = 350  # in million USD\n       capital_expenditures = additions_oil_gas + additions_other_pp_e\n       free_cash_flow = net_cash_operating - capital_expenditures\n       return free_cash_flow",\n    "",\n    "def pxd_free_cash_flow():\n       net_cash_operating = 1946  # in million USD\n       investing_activities = 964  # in million USD (capital expenditures here)\n       free_cash_flow = net_cash_operating - investing_activities\n       return free_cash_flow",\n    "",\n    "def net_cash_surplus():\n       eog_fcf = 1068  # in million USD\n       pxd_fcf = 982  # in million USD\n       net_surplus = eog_fcf - pxd_fcf\n       return net_surplus",\n    ""\n]',
        '[\n    "def zs_revenue_growth(net_retention_rate):\\n    return net_retention_rate - 100  # Revenue Growth formula\\n\\nzs_growth = zs_revenue_growth(117)  # ZS\'s net retention rate\\nzs_growth",\n    "def csco_revenue_growth(current_period_revenue, prior_period_revenue):\\n    return (current_period_revenue - prior_period_revenue) / prior_period_revenue * 100\\n\\ncsco_growth = csco_revenue_growth(12791, 13592)  # Revenue for current and prior periods\\ncsco_growth",\n    ""\n]', '[\n    "def zs_interest_rate_sensitivity():\\n    basis_point_change = 100  # in basis points\\n    fair_value_change = 10.7  # in million USD\\n    return fair_value_change",\n    "def csco_financing_receivables_sensitivity():\\n    basis_point_change = 50  # in basis points\\n    fair_value_change = 0.1  # in billion USD\\n    return fair_value_change",\n    "def compare_sensitivity():\\n    zs_change_100bps = 10.7  # in million USD\\n    csco_change_50bps = 100  # in million USD\\n    # Normalize CSCO\'s sensitivity to a 100 bps basis\\n    csco_change_100bps = csco_change_50bps * 2\\n    return zs_change_100bps, csco_change_100bps",\n    ""\n]', '[\n    "",\n    "def csco_interest_rate_sensitivity(principal, rate_change, fair_value_change):\\n    sensitivity = rate_change / fair_value_change\\n    return sensitivity\\n# Example inputs from CSCO report:\\ncsco_principal = 7.8  # in billion USD\\nrate_change = 0.005  # 50 bps in decimal\\nfair_value_change = 0.2  # fair value change in billion USD\\nsensitivity = csco_interest_rate_sensitivity(csco_principal, rate_change, fair_value_change)\\nsensitivity",\n    "",\n    "",\n    ""\n]',
        '["", "def calculate():\n    return 1", "", ""]'
    ]
    
    output = get_code_execution_results(sample_input)
    for idx, res in enumerate(output, 1):
        print(f"Example {idx}: {res}")
