
import ast
import operator


# Supported mathematical operators
ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str):
    """
    Safely evaluate a mathematical expression.

    Supported:
    Addition, subtraction, multiplication,
    division, exponentiation and negative numbers.
    """

    try:
        tree = ast.parse(expression, mode="eval")

        def evaluate(node):

            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            if isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)):
                    return node.value

                raise ValueError("Only numeric values are allowed.")

            if isinstance(node, ast.BinOp):
                operator_type = type(node.op)

                if operator_type not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator.")

                left = evaluate(node.left)
                right = evaluate(node.right)

                return ALLOWED_OPERATORS[operator_type](
                    left, right
                )

            if isinstance(node, ast.UnaryOp):
                operator_type = type(node.op)

                if operator_type not in ALLOWED_OPERATORS:
                    raise ValueError("Unsupported operator.")

                return ALLOWED_OPERATORS[operator_type](
                    evaluate(node.operand)
                )

            raise ValueError("Invalid mathematical expression.")

        return evaluate(tree)

    except (SyntaxError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(f"Calculation failed: {error}") from error
