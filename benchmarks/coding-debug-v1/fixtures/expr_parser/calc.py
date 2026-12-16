from __future__ import annotations


class CalcError(ValueError):
    pass


def evaluate(expr: str) -> float:
    """Evaluate basic arithmetic (+, -, *, /, unary -, parentheses)."""
    tokens = _tokenize(expr)
    pos = [0]

    def peek() -> str | None:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def consume() -> str:
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def parse_expr() -> float:
        val = parse_term()
        while peek() in ("+", "-"):
            op = consume()
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> float:
        val = parse_factor()
        while peek() in ("*", "/"):
            op = consume()
            rhs = parse_factor()
            if op == "*":
                val *= rhs
            else:
                if rhs == 0:
                    raise CalcError("division by zero")
                val /= rhs
        return val

    def parse_factor() -> float:
        tok = peek()
        if tok is None:
            raise CalcError("unexpected end of expression")
        if tok == "(":
            consume()
            val = parse_expr()
            if consume() != ")":
                raise CalcError("unmatched paren")
            return val
        # BUG 1: ignores unary '-' / '+' and leaves multi-digit/float bugs in tokenizer
        consume()
        return float(tok)

    result = parse_expr()
    if pos[0] != len(tokens):
        raise CalcError(f"unexpected token: {tokens[pos[0]]}")
    return result


def _tokenize(expr: str) -> list[str]:
    # BUG 2: splits on spaces only — breaks on "1+2", "-(3+4)", "3.5*2", and raises IndexError on empty expr
    return [t for t in expr.split(" ") if t]
